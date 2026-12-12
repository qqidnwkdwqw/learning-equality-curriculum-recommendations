# Kaggle 隐藏测试集推理入口：仅使用当次输入和本地校准元数据。
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.retrieval.submission import (
    build_ranked_submission_dataframe,
    save_submission
)
from src.retrieval.title_bm25 import title_bm25


def _validate_table_ids(values, name):
    if any(pd.isna(value) or not str(value).strip() for value in values):
        raise ValueError(f"{name} 存在缺失或空 ID。")
    ids = [str(value).strip() for value in values]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} 存在重复 ID。")
    return ids


def main(data_dir, metadata_path, output_path):
    data_dir = Path(data_dir)
    with Path(metadata_path).open(encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("retrieval_method") != "same_language_title_bm25":
        raise ValueError("提交元数据的检索方法不是同语言标题 BM25。")

    selection = metadata.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("提交元数据缺少 selection 配置。")

    candidate_top_k = metadata.get("candidate_top_k")
    min_candidates = metadata.get("min_candidates")
    max_candidates = metadata.get("max_candidates")
    if (
        type(candidate_top_k) is not int
        or candidate_top_k <= 0
        or type(min_candidates) is not int
        or min_candidates != 1
        or type(max_candidates) is not int
        or not 1 <= max_candidates <= candidate_top_k
    ):
        raise ValueError("提交元数据中的候选数量配置非法，且每条 Topic 必须至少预测一个 Content。")

    topics = pd.read_csv(data_dir / "topics.csv", dtype={"id": str})
    contents = pd.read_csv(data_dir / "content.csv", dtype={"id": str})
    sample = pd.read_csv(
        data_dir / "sample_submission.csv",
        dtype=str,
        keep_default_na=False
    )

    for name, frame, required in (
        ("topics.csv", topics, {"id", "title", "language"}),
        ("content.csv", contents, {"id", "title", "language"}),
        ("sample_submission.csv", sample, {"topic_id", "content_ids"})
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} 缺少字段：{sorted(missing)}")

    topic_ids = _validate_table_ids(topics["id"].tolist(), "Topic")
    content_ids = _validate_table_ids(contents["id"].tolist(), "Content")
    sample_topic_ids = _validate_table_ids(sample["topic_id"].tolist(), "提交 Topic")

    topic_row_by_id = {topic_id: row for row, topic_id in enumerate(topic_ids)}
    missing_topics = set(sample_topic_ids) - set(topic_row_by_id)
    if missing_topics:
        raise ValueError(f"提交模板包含未知 Topic：{sorted(missing_topics)[:5]}")

    topic_rows = [topic_row_by_id[topic_id] for topic_id in sample_topic_ids]
    topic_info = topics.iloc[topic_rows]

    topic_languages = (
        topic_info["language"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    )
    if np.any(topic_languages == ""):
        raise ValueError("提交 Topic 的 language 存在空值。")

    topic_titles = topic_info["title"].fillna("").astype(str).tolist()
    content_titles = contents["title"].fillna("").astype(str).tolist()
    content_languages = (
        contents["language"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    )

    print("正在根据当次 Kaggle 数据构建同语言标题 BM25 候选...")
    ranking = title_bm25(
        topic_titles,
        content_titles,
        topic_languages,
        content_languages,
        depth=candidate_top_k
    )

    submission = build_ranked_submission_dataframe(
        sample_submission=sample,
        topic_ids=sample_topic_ids,
        content_ids=content_ids,
        ranking=ranking,
        selection_method=selection.get("method"),
        selection_parameter=selection.get("parameter"),
        max_candidates=max_candidates
    )
    save_submission(submission, output_path)

    counts = submission["content_ids"].map(
        lambda value: len(value.split()) if value else 0
    )
    print(f"提交 Topic：{len(submission)}")
    print(f"平均预测数量：{counts.mean():.2f}")
    print(f"零预测 Topic：{int((counts == 0).sum())}")
    print(f"回退候选 Topic：{int(np.count_nonzero(ranking.scores[:, 0] == 0.0))}")
    print(f"提交文件：{output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线 Kaggle BM25 推理")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", default="/kaggle/working/submission.csv")
    args = parser.parse_args()
    main(args.data_dir, args.metadata, args.output)
