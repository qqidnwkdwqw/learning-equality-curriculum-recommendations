# 使用同语言标题 BM25 校准并生成 Kaggle 提交文件。
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.data_loader import load_competition_data
from src.retrieval.retrieval_experiments import evaluate_ranking, relevant_indices
from src.retrieval.submission import build_ranked_submission_dataframe, save_submission
from src.retrieval.title_bm25 import Ranking, title_bm25


VALIDATION_RATIO = 0.2
RANDOM_SEED = 42
CANDIDATE_TOP_K = 120


def _take_rows(ranking, source_topic_ids, selected_topic_ids):
    row_by_id = {topic_id: row for row, topic_id in enumerate(source_topic_ids)}
    missing = set(selected_topic_ids) - set(row_by_id)
    if missing:
        raise ValueError(f"排序结果缺少 Topic：{sorted(missing)[:5]}")
    rows = np.asarray([row_by_id[topic_id] for topic_id in selected_topic_ids])
    return Ranking(ranking.indices[rows], ranking.scores[rows])


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    started = perf_counter()
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "raw"
    sample_path = data_dir / "sample_submission.csv"

    if not sample_path.is_file():
        raise FileNotFoundError(f"找不到提交模板：{sample_path}")

    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    data = load_competition_data(
        data_dir,
        validation_ratio=VALIDATION_RATIO,
        random_seed=RANDOM_SEED
    )

    all_topic_ids = data.topics["id"].tolist()
    content_ids = data.contents["id"].tolist()
    topic_info = data.topics_by_id.loc[all_topic_ids]
    content_info = data.contents_by_id.loc[content_ids]

    topic_titles = topic_info["title"].fillna("").astype(str).tolist()
    content_titles = content_info["title"].fillna("").astype(str).tolist()
    topic_languages = topic_info["language"].astype(str).str.strip().to_numpy(dtype=str)
    content_languages = (
        content_info["language"].fillna("").astype(str).str.strip().to_numpy(dtype=str)
    )

    if np.any(topic_languages == ""):
        raise ValueError("Topic language 存在空值，无法执行同语言召回。")

    print("正在构建同语言标题 BM25 候选...")
    ranking_all = title_bm25(
        topic_titles,
        content_titles,
        topic_languages,
        content_languages,
        depth=CANDIDATE_TOP_K
    )

    # 只用 Development 标签选截断；Validation 仅报告，不参与选参。
    calibration_topic_ids = (
        data.development_topic_ids + data.validation_topic_ids
    )
    calibration_ranking = _take_rows(
        ranking_all, all_topic_ids, calibration_topic_ids
    )
    relevant = relevant_indices(
        data.topic_to_content_ids, calibration_topic_ids, content_ids
    )
    dev_count = len(data.development_topic_ids)
    experiment = evaluate_ranking(calibration_ranking, relevant, dev_count)
    selection = experiment["selection"]
    method = selection["method"]
    parameter = selection["parameter"]

    print(f"Development 选择：{method} / {parameter}")
    print(f"Development Mean F2：{experiment['development']['mean_f2']:.6f}")
    print(f"Validation Mean F2：{experiment['validation']['mean_f2']:.6f}")
    print(f"Validation Precision：{experiment['validation']['precision']:.6f}")
    print(f"Validation Recall：{experiment['validation']['recall']:.6f}")
    print(f"Validation 候选池 Recall：{experiment['validation_pool_recall']:.6f}")

    sample_topic_ids = sample["topic_id"].tolist()
    submission_ranking = _take_rows(
        ranking_all, all_topic_ids, sample_topic_ids
    )
    submission = build_ranked_submission_dataframe(
        sample_submission=sample,
        topic_ids=sample_topic_ids,
        content_ids=content_ids,
        ranking=submission_ranking,
        selection_method=method,
        selection_parameter=parameter,
        max_candidates=CANDIDATE_TOP_K
    )

    prediction_counts = submission["content_ids"].map(
        lambda value: len(value.split()) if value else 0
    )

    # BM25 提交产物统一保存在项目的 processed 目录。
    output_root = root_dir / "data" / "processed"

    submission_dir = output_root / "submission" / "title_bm25_top120"
    submission_path = submission_dir / "submission.csv"
    metadata_path = submission_dir / "submission_metadata.json"
    save_submission(submission, submission_path)

    input_files = [
        data_dir / name
        for name in (
            "topics.csv",
            "content.csv",
            "correlations.csv",
            "sample_submission.csv"
        )
    ]
    metadata = {
        "retrieval_method": "same_language_title_bm25",
        "bm25_parameters": {
            "k1": 1.2,
            "b": 0.75,
            "query_term_frequency": "binary",
            "tokenization": "NFKC + casefold + CJK unigram/bigram"
        },
        "candidate_top_k": CANDIDATE_TOP_K,
        "selection": {
            "method": method,
            "parameter": float(parameter) if method == "relative" else int(parameter)
        },
        "min_candidates": 1,
        "max_candidates": CANDIDATE_TOP_K,
        "fallback_policy": (
            "same_language_first_content_if_no_title_match; "
            "otherwise_global_first_content_if_language_missing"
        ),
        "fallback_topic_count": int(np.count_nonzero(
            (ranking_all.indices[:, 0] >= 0) & (ranking_all.scores[:, 0] == 0.0)
        )),
        "validation_ratio": VALIDATION_RATIO,
        "random_seed": RANDOM_SEED,
        "development_topic_count": len(data.development_topic_ids),
        "validation_topic_count": len(data.validation_topic_ids),
        "development_metrics": experiment["development"],
        "validation_metrics": experiment["validation"],
        "development_pool_recall": experiment["development_pool_recall"],
        "validation_pool_recall": experiment["validation_pool_recall"],
        "submission_topic_count": len(submission),
        "submission_mean_predicted_count": float(prediction_counts.mean()),
        "submission_zero_prediction_topic_count": int((prediction_counts == 0).sum()),
        "input_sha256": {path.name: _sha256(path) for path in input_files},
        "code_commit": _git_commit(root_dir),
        "elapsed_seconds": perf_counter() - started
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print("\nBM25 提交文件生成完成。")
    print(f"Submission Topic：{len(submission)}")
    print(f"平均预测数量：{prediction_counts.mean():.2f}")
    print(f"零预测 Topic：{int((prediction_counts == 0).sum())}")
    print(f"CSV：{submission_path}")
    print(f"Metadata：{metadata_path}")


if __name__ == "__main__":
    main()
