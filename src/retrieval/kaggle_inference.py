# Kaggle 隐藏测试集推理入口：复用现有模块，不依赖本地候选缓存
import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.data.text_builder import build_topic_texts, build_content_texts
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.embedding import load_embedding_model, embed_topic_texts, embed_content_texts
from src.retrieval.similarity import compute_topk_similarities
from src.retrieval.submission import build_submission_dataframe, save_submission


def main(data_dir, model_dir, metadata_path, output_path, device="cpu"):
    root = Path(__file__).resolve().parents[2]
    config = load_embedding_config(root / "configs" / "embedding.toml")
    with Path(metadata_path).open(encoding="utf-8") as file:
        metadata = json.load(file)
    if (metadata["model_name"], metadata["model_revision"]) != (
        config.model.name, config.model.revision
    ):
        raise ValueError("阈值元数据与模型配置不一致。")
    if not Path(model_dir).is_dir():
        raise FileNotFoundError("必须提供离线模型目录。")

    # 读取当次 Kaggle 输入，不能使用公开样例的缓存候选
    data_dir = Path(data_dir)
    topics = pd.read_csv(data_dir / "topics.csv", dtype={"id": str})
    contents = pd.read_csv(data_dir / "content.csv", dtype={"id": str})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype=str, keep_default_na=False)
    if sample["topic_id"].duplicated().any() or not set(sample["topic_id"]).issubset(set(topics["id"])):
        raise ValueError("提交模板 Topic ID 非法。")

    # 先保留完整层级上下文，再仅编码实际需要预测的 Topic
    topic_texts = build_topic_texts(topics)
    topic_texts = {tid: topic_texts[tid] for tid in sample["topic_id"]}
    content_texts = build_content_texts(contents)
    del topics, contents

    # 离线模型目录须为与校准时相同 revision 的完整模型快照
    config = replace(config, model=replace(config.model, name=str(Path(model_dir).resolve()), device=device))
    model = load_embedding_model(config)
    topic_ids, topic_vectors = embed_topic_texts(topic_texts, model, config)
    del topic_texts
    content_ids, content_vectors = embed_content_texts(content_texts, model, config)
    del content_texts, model
    if not config.encoding.normalize_embeddings:
        raise ValueError("余弦相似度要求归一化向量。")
    top_k = min(int(metadata["candidate_top_k"]), len(content_ids))
    indices, scores = compute_topk_similarities(topic_vectors, content_vectors, top_k=top_k)
    candidates = {
        "topic_ids": topic_ids, "content_ids": content_ids,
        "topk_indices": indices, "topk_scores": scores
    }
    submission = build_submission_dataframe(
        sample, candidates, metadata["score_threshold"],
        min_candidates=int(metadata["min_candidates"]),
        max_candidates=min(int(metadata["max_candidates"]), top_k)
    )
    save_submission(submission, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线 Kaggle 推理")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", default="/kaggle/working/submission.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    main(args.data_dir, args.model_dir, args.metadata, args.output, args.device)
