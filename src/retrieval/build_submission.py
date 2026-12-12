# Kaggle 提交文件生成入口
# 支持手动设置相似度阈值，也支持根据 Development 集自动搜索阈值

import argparse
import json
import math
import sys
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="根据相似度阈值筛选候选 Content 并生成 Kaggle 提交文件。"
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="手动指定相似度阈值，例如 0.70。"
    )
    group.add_argument(
        "--auto-threshold",
        action="store_true",
        help="根据 Development 集 Mean F2 自动搜索阈值。"
    )

    parser.add_argument(
        "--threshold-grid-size",
        type=int,
        default=101,
        help="自动搜索阈值时使用的分位数网格数量。"
    )
    parser.add_argument(
        "--min-candidates",
        type=int,
        default=0,
        help="每条 Topic 最少保留的候选数量，默认允许零预测。"
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="每条 Topic 最多保留的候选数量，默认不超过已保存的 Top-K。"
    )

    return parser.parse_args(argv)


def select_threshold_mode(
    args: argparse.Namespace
) -> tuple[str, float | None]:

    if args.auto_threshold:
        return "auto", None

    if args.threshold is not None:
        if not math.isfinite(args.threshold):
            raise ValueError("相似度阈值必须是有限数值。")
        return "manual", float(args.threshold)

    # 未传参数时允许在终端交互输入
    if not sys.stdin.isatty():
        raise ValueError(
            "非交互环境必须指定 --threshold 或 --auto-threshold。"
        )

    while True:
        raw = input(
            "请输入相似度阈值（例如 0.70），输入 auto 自动搜索："
        ).strip()

        if raw.lower() in {"auto", "a"}:
            return "auto", None

        try:
            threshold = float(raw)
        except ValueError:
            print("输入无效，请输入数值或 auto。")
            continue

        if not math.isfinite(threshold):
            print("阈值必须是有限数值，请重新输入。")
            continue

        return "manual", threshold


def main(argv: list[str] | None = None):

    args = parse_args(argv)
    threshold_mode, manual_threshold = select_threshold_mode(args)

    if args.threshold_grid_size < 2:
        raise ValueError("threshold_grid_size 必须大于等于 2。")
    if args.min_candidates < 0:
        raise ValueError("min_candidates 不能小于 0。")
    if args.max_candidates is not None and args.max_candidates <= 0:
        raise ValueError("max_candidates 必须是正整数。")

    # 获取项目根目录
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "raw"
    sample_path = data_dir / "sample_submission.csv"
    config_path = root_dir / "configs" / "embedding.toml"

    if not sample_path.is_file():
        raise FileNotFoundError(f"找不到提交模板：{sample_path}")

    sample_submission = pd.read_csv(
        sample_path,
        dtype=str,
        keep_default_na=False
    )

    # 沿用现有数据加载和固定划分
    print("正在加载比赛数据...")
    data = load_competition_data(
        data_dir,
        validation_ratio=VALIDATION_RATIO,
        random_seed=RANDOM_SEED
    )

    print("正在加载 Embedding 配置...")
    config = load_embedding_config(config_path)

    # 沿用现有模型目录命名规则
    model_name = config.model.name.replace("/", "--")
    model_revision = config.model.revision.replace("/", "--")
    model_dir = f"{model_name}--{model_revision}"

    output_root = Path(config.storage.output_dir)
    if not output_root.is_absolute():
        output_root = root_dir / output_root

    candidate_dir = output_root / "candidates" / model_dir

    # 只读取已保存候选，不重新计算 Embedding 和相似度
    print("正在加载 Top-K 候选...")
    candidates = load_candidates(candidate_dir)
    candidate_top_k = candidates["topk_indices"].shape[1]

    max_candidates = (
        args.max_candidates
        if args.max_candidates is not None
        else candidate_top_k
    )

    print(f"Development Topic：{len(data.development_topic_ids)}")
    print(f"Validation Topic：{len(data.validation_topic_ids)}")
    print(f"Submission Topic：{len(sample_submission)}")
    print(f"候选 Top-K：{candidate_top_k}")

    # 自动阈值只使用 Development 标签搜索
    if threshold_mode == "auto":
        print("\n正在根据 Development 集搜索相似度阈值...")
        threshold_result = calibrate_similarity_threshold(
            candidates=candidates,
            topic_to_content_ids=data.topic_to_content_ids,
            development_topic_ids=data.development_topic_ids,
            threshold_grid_size=args.threshold_grid_size,
            min_candidates=args.min_candidates,
            max_candidates=max_candidates
        )
        score_threshold = threshold_result["threshold"]
        print(f"自动搜索阈值：{score_threshold:.6f}")
        print(
            "自动搜索 Development Mean F2："
            f"{threshold_result['development_f2']:.6f}"
        )
    else:
        score_threshold = manual_threshold
        print(f"\n使用手动阈值：{score_threshold:.6f}")

    # 固定阈值后分别检查 Development 和 Validation
    development_result = evaluate_similarity_threshold(
        candidates=candidates,
        topic_to_content_ids=data.topic_to_content_ids,
        target_topic_ids=data.development_topic_ids,
        threshold=score_threshold,
        min_candidates=args.min_candidates,
        max_candidates=max_candidates
    )
    validation_result = evaluate_similarity_threshold(
        candidates=candidates,
        topic_to_content_ids=data.topic_to_content_ids,
        target_topic_ids=data.validation_topic_ids,
        threshold=score_threshold,
        min_candidates=args.min_candidates,
        max_candidates=max_candidates
    )

    print("\n阈值评估结果：")
    print(f"相似度阈值：{score_threshold:.6f}")
    print(f"Development Mean F2：{development_result['mean_f2']:.6f}")
    print(f"Validation Mean F2：{validation_result['mean_f2']:.6f}")
    print(
        "Development 平均预测数量："
        f"{development_result['mean_predicted_count']:.2f}"
    )
    print(
        "Validation 平均预测数量："
        f"{validation_result['mean_predicted_count']:.2f}"
    )
    print(
        "Validation 零预测 Topic 数量："
        f"{validation_result['zero_prediction_topic_count']}"
    )
    print(
        "注意：阈值选择以 Development 集为依据；"
        "Validation 集用于独立检查，不建议反复用它调参。"
    )

    # 按 sample_submission 原始 Topic 顺序生成预测
    print("\n正在生成提交文件...")
    submission = build_submission_dataframe(
        sample_submission=sample_submission,
        candidates=candidates,
        score_threshold=score_threshold,
        min_candidates=args.min_candidates,
        max_candidates=max_candidates
    )

    prediction_counts = submission["content_ids"].map(
        lambda value: len(value.split()) if value else 0
    )

    submission_dir = output_root / "submission" / model_dir
    submission_path = submission_dir / "submission.csv"
    save_submission(submission, submission_path)

    # 保存阈值和预测统计，便于复现实验
    metadata = {
        "model_name": config.model.name,
        "model_revision": config.model.revision,
        "validation_ratio": VALIDATION_RATIO,
        "random_seed": RANDOM_SEED,
        "threshold_method": threshold_mode,
        "threshold_grid_size": (
            args.threshold_grid_size if threshold_mode == "auto" else None
        ),
        "score_threshold": score_threshold,
        "min_candidates": args.min_candidates,
        "max_candidates": max_candidates,
        "candidate_top_k": candidate_top_k,
        "development_f2": development_result["mean_f2"],
        "validation_f2": validation_result["mean_f2"],
        "development_mean_predicted_count": (
            development_result["mean_predicted_count"]
        ),
        "validation_mean_predicted_count": (
            validation_result["mean_predicted_count"]
        ),
        "validation_zero_prediction_topic_count": (
            validation_result["zero_prediction_topic_count"]
        ),
        "submission_topic_count": len(submission),
        "submission_mean_predicted_count": float(prediction_counts.mean()),
        "submission_zero_prediction_topic_count": int(
            (prediction_counts == 0).sum()
        )
    }

    metadata_path = submission_dir / "submission_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("\n提交文件生成完成！")
    print(f"预测 Topic 数量：{len(submission)}")
    print(f"提交集平均预测数量：{prediction_counts.mean():.2f}")
    print(f"提交集零预测 Topic 数量：{int((prediction_counts == 0).sum())}")
    print(f"CSV 保存位置：{submission_path}")
    print(f"元数据保存位置：{metadata_path}")


if __name__ == "__main__":
    main()
