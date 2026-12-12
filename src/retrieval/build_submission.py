# Kaggle 提交文件生成入口
# 复用现有数据加载、Embedding 配置和候选结果存储模块

import json
from pathlib import Path

import pandas as pd

from src.data.data_loader import load_competition_data
from src.retrieval.embedding_config import load_embedding_config
from src.retrieval.candidate_store import load_candidates

from src.retrieval.submission import (
    calibrate_similarity_threshold,
    evaluate_similarity_threshold,
    build_submission_dataframe,
    save_submission
)


# 数据划分配置，必须与验证集评估保持一致
VALIDATION_RATIO = 0.2
RANDOM_SEED = 42

# 阈值搜索配置
THRESHOLD_GRID_SIZE = 101

# 每条 Topic 最少预测数量
MIN_CANDIDATES = 1


def main():

    # 获取项目根目录
    root_dir = Path(__file__).resolve().parents[2]

    # 数据路径
    data_dir = root_dir / "data" / "raw"

    sample_submission_path = (
        data_dir / "sample_submission.csv"
    )

    config_path = (
        root_dir / "configs" / "embedding.toml"
    )

    # 检查提交模板
    if not sample_submission_path.is_file():
        raise FileNotFoundError(
            f"找不到提交模板：{sample_submission_path}"
        )

    # 读取 Kaggle 提交模板
    sample_submission = pd.read_csv(
        sample_submission_path,
        dtype=str,
        keep_default_na=False
    )

    # 加载比赛数据和固定的数据划分
    print("正在加载比赛数据...")

    data = load_competition_data(
        data_dir,
        validation_ratio=VALIDATION_RATIO,
        random_seed=RANDOM_SEED
    )

    # 加载 Embedding 配置
    print("正在加载 Embedding 配置...")

    config = load_embedding_config(config_path)

    # 根据模型名称和版本定位候选结果目录
    model_name = config.model.name.replace("/", "--")
    model_revision = config.model.revision.replace("/", "--")

    model_dir = (
        f"{model_name}--{model_revision}"
    )

    output_root = Path(config.storage.output_dir)

    if not output_root.is_absolute():
        output_root = root_dir / output_root

    candidate_dir = (
        output_root
        / "candidates"
        / model_dir
    )

    # 读取已经生成的候选结果
    print("正在加载 Top-K 候选...")

    candidates = load_candidates(candidate_dir)

    candidate_top_k = candidates["topk_indices"].shape[1]

    print(f"Development Topic：{len(data.development_topic_ids)}")
    print(f"Validation Topic：{len(data.validation_topic_ids)}")
    print(f"Submission Topic：{len(sample_submission)}")
    print(f"候选 Top-K：{candidate_top_k}")

    # 仅使用 Development 标签搜索阈值
    print("\n正在搜索相似度阈值...")

    threshold_result = calibrate_similarity_threshold(
        candidates=candidates,
        topic_to_content_ids=data.topic_to_content_ids,
        development_topic_ids=data.development_topic_ids,
        threshold_grid_size=THRESHOLD_GRID_SIZE,
        min_candidates=MIN_CANDIDATES,
        max_candidates=candidate_top_k
    )

    best_threshold = threshold_result["threshold"]

    print("\n阈值搜索完成！")
    print(f"最佳阈值：{best_threshold:.6f}")
    print(
        "Development Mean F2："
        f"{threshold_result['development_f2']:.6f}"
    )

    # 固定阈值，在 Validation 集上独立评估
    print("\n正在评估 Validation 集...")

    validation_result = evaluate_similarity_threshold(
        candidates=candidates,
        topic_to_content_ids=data.topic_to_content_ids,
        target_topic_ids=data.validation_topic_ids,
        threshold=best_threshold,
        min_candidates=MIN_CANDIDATES,
        max_candidates=candidate_top_k
    )

    print(
        "Validation Mean F2："
        f"{validation_result['mean_f2']:.6f}"
    )

    # 按官方提交模板的 Topic 顺序构建预测
    print("\n正在生成提交文件...")

    submission = build_submission_dataframe(
        sample_submission=sample_submission,
        candidates=candidates,
        score_threshold=best_threshold,
        min_candidates=MIN_CANDIDATES,
        max_candidates=candidate_top_k
    )

    # 提交文件保存目录
    submission_dir = (
        output_root
        / "submission"
        / model_dir
    )

    submission_path = (
        submission_dir / "submission.csv"
    )

    # 保存 CSV
    save_submission(
        submission,
        submission_path
    )

    # 保存本次阈值和评估信息
    metadata = {
        "model_name": config.model.name,
        "model_revision": config.model.revision,
        "validation_ratio": VALIDATION_RATIO,
        "random_seed": RANDOM_SEED,
        "threshold_method": "quantile_grid",
        "threshold_grid_size": THRESHOLD_GRID_SIZE,
        "score_threshold": best_threshold,
        "min_candidates": MIN_CANDIDATES,
        "max_candidates": candidate_top_k,
        "development_f2": threshold_result["development_f2"],
        "validation_f2": validation_result["mean_f2"],
        "development_topic_count": len(data.development_topic_ids),
        "validation_topic_count": len(data.validation_topic_ids),
        "submission_topic_count": len(submission)
    }

    metadata_path = (
        submission_dir / "submission_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 输出结果
    print("\n提交文件生成完成！")
    print(f"预测 Topic 数量：{len(submission)}")
    print(f"CSV 保存位置：{submission_path}")
    print(f"元数据保存位置：{metadata_path}")


if __name__ == "__main__":
    main()
