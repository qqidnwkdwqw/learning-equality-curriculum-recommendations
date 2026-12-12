# 提交预测核心模块
# 负责阈值搜索、候选筛选、ID 映射和提交文件保存

from pathlib import Path
from numbers import Real

import numpy as np
import pandas as pd


# 检查 ID 列表
def _validate_ids(
    ids: list[str],
    name: str
) -> list[str]:

    ids = list(ids)

    if not ids:
        raise ValueError(f"{name} ID 不能为空。")

    if any(
        not isinstance(sample_id, str) or not sample_id.strip()
        for sample_id in ids
    ):
        raise ValueError(f"{name} 存在非法 ID。")

    ids = [sample_id.strip() for sample_id in ids]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} 存在重复 ID。")

    return ids


# 检查相似度阈值
def _validate_threshold(threshold: float) -> float:

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
    ):
        raise ValueError("相似度阈值必须是有限数值。")

    return float(threshold)


# 检查候选结果
def _validate_candidates(
    candidates: dict
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:

    required = [
        "topic_ids",
        "content_ids",
        "topk_indices",
        "topk_scores"
    ]

    missing = [
        key for key in required
        if key not in candidates
    ]

    if missing:
        raise ValueError(f"候选数据缺少字段：{missing}")

    topic_ids = _validate_ids(
        candidates["topic_ids"], "Topic"
    )

    content_ids = _validate_ids(
        candidates["content_ids"], "Content"
    )

    indices = np.asarray(candidates["topk_indices"])
    scores = np.asarray(
        candidates["topk_scores"],
        dtype=np.float32
    )

    # 检查矩阵维度和形状
    if indices.ndim != 2 or scores.ndim != 2:
        raise ValueError("候选矩阵必须是二维数组。")

    if indices.shape != scores.shape:
        raise ValueError("候选索引和分数矩阵形状不一致。")

    if indices.shape[0] != len(topic_ids):
        raise ValueError("Topic 数量与候选矩阵行数不一致。")

    if indices.shape[1] == 0:
        raise ValueError("候选矩阵不能为空。")

    # 检查索引类型和范围
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("候选索引必须是整数。")

    if np.any(indices < 0) or np.any(indices >= len(content_ids)):
        raise ValueError("候选索引超出 Content 范围。")

    # 检查同一 Topic 是否存在重复候选
    if any(
        len(set(row.tolist())) != len(row)
        for row in indices
    ):
        raise ValueError("候选索引存在重复值。")

    # 检查分数及其排序
    if not np.isfinite(scores).all():
        raise ValueError("相似度分数存在非法数值。")

    if not np.all(scores[:, :-1] >= scores[:, 1:]):
        raise ValueError("候选分数必须按照降序排列。")

    return topic_ids, content_ids, indices, scores


# 检查每条 Topic 的预测数量范围
def _validate_limits(
    min_candidates: int,
    max_candidates: int | None,
    top_k: int
) -> int:

    if type(min_candidates) is not int or min_candidates < 0:
        raise ValueError("min_candidates 必须是非负整数。")

    if max_candidates is None:
        max_candidates = top_k

    if type(max_candidates) is not int or max_candidates <= 0:
        raise ValueError("max_candidates 必须是正整数。")

    if not min_candidates <= max_candidates <= top_k:
        raise ValueError("预测数量范围不合法。")

    return max_candidates


# 准备带有真实标签的候选数据
def _prepare_labeled_candidates(
    candidates: dict,
    topic_to_content_ids: dict[str, list[str]],
    target_topic_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    topic_ids, content_ids, indices, scores = (
        _validate_candidates(candidates)
    )

    target_topic_ids = _validate_ids(
        target_topic_ids, "评估 Topic"
    )

    if not isinstance(topic_to_content_ids, dict):
        raise ValueError("真实关联标签必须是字典。")

    # 建立 Topic ID 到候选矩阵行号的映射
    topic_index = {
        topic_id: index
        for index, topic_id in enumerate(topic_ids)
    }

    missing = set(target_topic_ids) - set(topic_index)

    if missing:
        raise ValueError(
            f"候选结果缺少 Topic：{sorted(missing)[:5]}"
        )

    # 按目标 Topic 顺序提取候选
    row_indices = [
        topic_index[topic_id]
        for topic_id in target_topic_ids
    ]

    score_matrix = scores[row_indices]
    candidate_indices = indices[row_indices]

    # 使用整数索引匹配真实关联，避免构造大型字符串矩阵
    content_index = {
        content_id: index for index, content_id in enumerate(content_ids)
    }
    hit_matrix = np.zeros(candidate_indices.shape, dtype=bool)

    relevant_counts = np.empty(
        len(target_topic_ids),
        dtype=np.int32
    )

    content_id_set = set(content_ids)

    for row, topic_id in enumerate(target_topic_ids):

        if topic_id not in topic_to_content_ids:
            raise ValueError(
                f"Topic {topic_id} 缺少真实关联标签。"
            )

        relevant_ids = topic_to_content_ids[topic_id]

        if not isinstance(relevant_ids, (list, tuple, set)):
            raise ValueError(
                f"Topic {topic_id} 的真实标签格式错误。"
            )

        relevant_ids = _validate_ids(
            list(relevant_ids),
            f"Topic {topic_id} 的真实 Content"
        )

        unknown_ids = set(relevant_ids) - content_id_set

        if unknown_ids:
            raise ValueError(
                f"Topic {topic_id} 存在未知 Content ID："
                f"{sorted(unknown_ids)[:5]}"
            )

        relevant_set = {content_index[content_id] for content_id in relevant_ids}

        hit_matrix[row] = np.fromiter(
            (index in relevant_set for index in candidate_indices[row]),
            dtype=bool,
            count=candidate_indices.shape[1]
        )

        relevant_counts[row] = len(relevant_set)

    return score_matrix, hit_matrix, relevant_counts


# 根据阈值计算逐 Topic Mean F2
def _mean_f2_from_threshold(
    score_matrix: np.ndarray,
    hit_matrix: np.ndarray,
    relevant_counts: np.ndarray,
    threshold: float,
    min_candidates: int,
    max_candidates: int,
    prefix_hits: np.ndarray | None = None
) -> float:

    # 统计每条 Topic 超过阈值的候选数量
    predicted_counts = np.sum(
        score_matrix >= threshold,
        axis=1
    )

    # 限制每条 Topic 的预测数量
    predicted_counts = np.clip(
        predicted_counts,
        min_candidates,
        max_candidates
    )

    # 在累计命中数前补一列 0，支持某条 Topic 一个候选也不预测
    if prefix_hits is None:
        prefix_hits = np.concatenate(
            [
                np.zeros((len(hit_matrix), 1), dtype=np.int32),
                np.cumsum(hit_matrix, axis=1, dtype=np.int32)
            ],
            axis=1
        )

    rows = np.arange(len(predicted_counts))
    tp = prefix_hits[rows, predicted_counts]

    fp = predicted_counts - tp
    fn = relevant_counts - tp

    # 逐 Topic 计算 F2，再对 Topic 求平均
    f2 = (
        5.0 * tp
        / (5.0 * tp + 4.0 * fn + fp)
    )

    return float(np.mean(f2))


# 在 Development 集上搜索最佳相似度阈值
def calibrate_similarity_threshold(
    candidates: dict,
    topic_to_content_ids: dict[str, list[str]],
    development_topic_ids: list[str],
    threshold_grid_size: int = 101,
    min_candidates: int = 0,
    max_candidates: int | None = None
) -> dict:

    if (
        type(threshold_grid_size) is not int
        or threshold_grid_size < 2
    ):
        raise ValueError(
            "threshold_grid_size 必须是大于等于 2 的整数。"
        )

    # 准备 Development 集候选数据
    scores, hits, relevant_counts = (
        _prepare_labeled_candidates(
            candidates,
            topic_to_content_ids,
            development_topic_ids
        )
    )

    max_candidates = _validate_limits(
        min_candidates,
        max_candidates,
        scores.shape[1]
    )

    # 根据候选分数的分位数构造阈值搜索空间
    quantiles = np.linspace(
        0.0,
        1.0,
        threshold_grid_size
    )

    thresholds = np.unique(
        np.concatenate(
            [
                np.quantile(
                    scores.reshape(-1),
                    quantiles
                ),
                # 正样本分数分位数补充搜索空间，避免大量负样本掩盖有效区间
                np.quantile(scores[hits], quantiles) if hits.any() else [],
                # 增加高于最大分数的阈值，允许搜索到零预测方案
                [np.nextafter(scores.max(), np.float32(np.inf))]
            ]
        )
    )

    best_threshold = float(thresholds[0])
    best_f2 = -1.0

    # 每个阈值复用同一累计命中矩阵
    prefix_hits = np.zeros((len(hits), hits.shape[1] + 1), dtype=np.int32)
    np.cumsum(hits, axis=1, dtype=np.int32, out=prefix_hits[:, 1:])

    for threshold in thresholds:

        mean_f2 = _mean_f2_from_threshold(
            scores,
            hits,
            relevant_counts,
            float(threshold),
            min_candidates,
            max_candidates,
            prefix_hits
        )

        # F2 相同时优先选择较高阈值
        if (
            mean_f2 > best_f2 + 1e-12
            or (
                abs(mean_f2 - best_f2) <= 1e-12
                and threshold > best_threshold
            )
        ):
            best_f2 = mean_f2
            best_threshold = float(threshold)

    return {
        "threshold": best_threshold,
        "development_f2": best_f2,
        "topic_count": len(development_topic_ids),
        "threshold_candidates": len(thresholds)
    }


# 使用固定阈值评估指定数据集
def evaluate_similarity_threshold(
    candidates: dict,
    topic_to_content_ids: dict[str, list[str]],
    target_topic_ids: list[str],
    threshold: float,
    min_candidates: int = 0,
    max_candidates: int | None = None
) -> dict:

    threshold = _validate_threshold(threshold)

    scores, hits, relevant_counts = (
        _prepare_labeled_candidates(
            candidates,
            topic_to_content_ids,
            target_topic_ids
        )
    )

    max_candidates = _validate_limits(
        min_candidates,
        max_candidates,
        scores.shape[1]
    )

    mean_f2 = _mean_f2_from_threshold(
        scores,
        hits,
        relevant_counts,
        threshold,
        min_candidates,
        max_candidates
    )

    predicted_counts = np.clip(
        np.sum(scores >= threshold, axis=1),
        min_candidates,
        max_candidates
    )

    # Precision 和 Recall 同样采用逐 Topic 平均
    tp = np.sum(
        hits & (np.arange(scores.shape[1])[None, :] < predicted_counts[:, None]),
        axis=1
    )
    precision = np.divide(
        tp, predicted_counts,
        out=np.zeros(len(tp), dtype=float),
        where=predicted_counts > 0
    )

    return {
        "topic_count": len(target_topic_ids),
        "mean_f2": mean_f2,
        "precision": float(precision.mean()),
        "recall": float(np.mean(tp / relevant_counts)),
        "mean_predicted_count": float(np.mean(predicted_counts)),
        "zero_prediction_topic_count": int(
            np.count_nonzero(predicted_counts == 0)
        ),
        "min_predicted_count": int(np.min(predicted_counts)),
        "max_predicted_count": int(np.max(predicted_counts))
    }


# 根据候选结果构建 Kaggle 提交 DataFrame
def build_submission_dataframe(
    sample_submission: pd.DataFrame,
    candidates: dict,
    score_threshold: float,
    min_candidates: int = 0,
    max_candidates: int | None = None
) -> pd.DataFrame:

    if not isinstance(sample_submission, pd.DataFrame):
        raise ValueError("sample_submission 必须是 DataFrame。")

    required_columns = ["topic_id", "content_ids"]

    missing = set(required_columns) - set(sample_submission.columns)

    if missing:
        raise ValueError(
            f"sample_submission 缺少字段：{sorted(missing)}"
        )

    if sample_submission.empty:
        raise ValueError("sample_submission 不能为空。")

    score_threshold = _validate_threshold(score_threshold)

    # 校验候选数据
    topic_ids, content_ids, indices, scores = (
        _validate_candidates(candidates)
    )

    # 严格校验提交模板中的 Topic ID
    sample_topic_ids = _validate_ids(
        sample_submission["topic_id"].tolist(),
        "提交 Topic"
    )

    # 建立 Topic ID 到候选矩阵行号的映射
    topic_index = {
        topic_id: index
        for index, topic_id in enumerate(topic_ids)
    }

    # 检查提交 Topic 是否全部存在于候选结果
    missing_topics = set(sample_topic_ids) - set(topic_index)

    if missing_topics:
        raise ValueError(
            f"候选结果缺少提交 Topic："
            f"{sorted(missing_topics)[:5]}"
        )

    max_candidates = _validate_limits(
        min_candidates,
        max_candidates,
        indices.shape[1]
    )

    content_id_array = np.asarray(
        content_ids,
        dtype=np.str_
    )

    predictions = []

    # 按照 sample_submission 原始顺序生成预测
    for topic_id in sample_topic_ids:

        row = topic_index[topic_id]

        candidate_indices = indices[row]
        candidate_scores = scores[row]

        # 超过阈值的候选数量
        selected_count = int(
            np.count_nonzero(
                candidate_scores >= score_threshold
            )
        )

        # 限制最终预测数量
        selected_count = min(
            max_candidates,
            max(min_candidates, selected_count)
        )

        # 候选已按相似度降序排列，直接截取前 N 个
        selected_ids = content_id_array[
            candidate_indices[:selected_count]
        ]

        predictions.append(
            " ".join(selected_ids.tolist())
        )

    return pd.DataFrame({
        "topic_id": sample_topic_ids,
        "content_ids": predictions
    })


# 根据带填充位的排序结果生成提交文件
def build_ranked_submission_dataframe(
    sample_submission: pd.DataFrame,
    topic_ids: list[str],
    content_ids: list[str],
    ranking,
    selection_method: str,
    selection_parameter: float,
    max_candidates: int | None = None
) -> pd.DataFrame:
    if not isinstance(sample_submission, pd.DataFrame):
        raise ValueError("sample_submission 必须是 DataFrame。")

    required_columns = ["topic_id", "content_ids"]
    missing_columns = set(required_columns) - set(sample_submission.columns)
    if missing_columns:
        raise ValueError(f"sample_submission 缺少字段：{sorted(missing_columns)}")
    if sample_submission.empty:
        raise ValueError("sample_submission 不能为空。")

    topic_ids = _validate_ids(topic_ids, "候选 Topic")
    content_ids = _validate_ids(content_ids, "候选 Content")
    indices = np.asarray(ranking.indices)
    scores = np.asarray(ranking.scores, dtype=np.float32)

    if indices.ndim != 2 or scores.ndim != 2 or indices.shape != scores.shape:
        raise ValueError("排序索引和分数必须是形状一致的二维矩阵。")
    if indices.shape[0] != len(topic_ids) or indices.shape[1] == 0:
        raise ValueError("排序矩阵与 Topic 数量不一致或候选深度为空。")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("排序索引必须是整数。")
    if np.any(indices < -1) or np.any(indices >= len(content_ids)):
        raise ValueError("排序索引超出 Content 范围。")

    valid = indices >= 0
    if np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("无效候选只能出现在每行末尾。")
    if not np.isfinite(scores[valid]).all():
        raise ValueError("有效候选分数存在非法数值。")
    if not np.isneginf(scores[~valid]).all():
        raise ValueError("填充候选的分数必须为负无穷。")

    for row_indices, row_scores, row_valid in zip(indices, scores, valid):
        actual_indices = row_indices[row_valid]
        actual_scores = row_scores[row_valid]
        if len(set(actual_indices.tolist())) != len(actual_indices):
            raise ValueError("同一 Topic 存在重复候选。")
        if len(actual_scores) > 1 and np.any(actual_scores[:-1] < actual_scores[1:]):
            raise ValueError("有效候选分数必须按照降序排列。")

    if selection_method not in {"relative", "fixed"}:
        raise ValueError("selection_method 仅支持 relative 或 fixed。")
    if (
        isinstance(selection_parameter, bool)
        or not isinstance(selection_parameter, Real)
        or not np.isfinite(selection_parameter)
    ):
        raise ValueError("selection_parameter 必须是有限数值。")

    if selection_method == "relative":
        if selection_parameter < 0:
            raise ValueError("relative 分差不能小于 0。")
        parameter = float(selection_parameter)
    else:
        if selection_parameter <= 0 or int(selection_parameter) != selection_parameter:
            raise ValueError("fixed 候选数量必须是正整数。")
        parameter = int(selection_parameter)

    if max_candidates is None:
        max_candidates = indices.shape[1]
    if type(max_candidates) is not int or not 1 <= max_candidates <= indices.shape[1]:
        raise ValueError("max_candidates 必须在 1 到候选深度之间。")

    sample_topic_ids = _validate_ids(
        sample_submission["topic_id"].tolist(), "提交 Topic"
    )
    topic_index = {topic_id: row for row, topic_id in enumerate(topic_ids)}
    missing_topics = set(sample_topic_ids) - set(topic_index)
    if missing_topics:
        raise ValueError(f"排序结果缺少提交 Topic：{sorted(missing_topics)[:5]}")

    sample_rows = np.asarray([topic_index[topic_id] for topic_id in sample_topic_ids])
    if np.any(valid[sample_rows].sum(axis=1) == 0):
        raise ValueError("每条提交 Topic 至少需要一个有效 Content 候选。")

    content_id_array = np.asarray(content_ids, dtype=np.str_)
    predictions = []

    # 相对分差与实验评估保持一致；无匹配标题的 Topic 允许空预测。
    for topic_id in sample_topic_ids:
        row = topic_index[topic_id]
        available = int(valid[row].sum())

        if available == 0:
            selected_count = 0
        elif selection_method == "relative":
            threshold = float(scores[row, 0]) - parameter
            selected_count = int(np.count_nonzero(scores[row, :available] >= threshold))
        else:
            selected_count = min(parameter, available)

        selected_count = min(selected_count, max_candidates, available)
        selected_ids = content_id_array[indices[row, :selected_count]]
        predictions.append(" ".join(selected_ids.tolist()))

    return pd.DataFrame({
        "topic_id": sample_topic_ids,
        "content_ids": predictions
    })


# 保存提交文件
def save_submission(
    submission: pd.DataFrame,
    output_path: str | Path
) -> Path:

    if not isinstance(submission, pd.DataFrame):
        raise ValueError("submission 必须是 DataFrame。")

    if list(submission.columns) != [
        "topic_id",
        "content_ids"
    ]:
        raise ValueError(
            "提交文件字段必须依次为 topic_id 和 content_ids。"
        )

    if submission.empty:
        raise ValueError("提交数据不能为空。")

    if submission.isna().any().any():
        raise ValueError("提交数据存在缺失值。")

    _validate_ids(
        submission["topic_id"].tolist(),
        "提交 Topic"
    )

    # content_ids 允许为空：所有候选低于阈值时不强制预测
    if not submission["content_ids"].map(
        lambda value: isinstance(value, str)
    ).all():
        raise ValueError("content_ids 必须全部为字符串。")

    output_path = Path(output_path)

    # 创建输出目录
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存 CSV
    submission.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    return output_path
