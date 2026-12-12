import numpy as np
import pandas as pd
import pytest

from src.retrieval.submission import (
    calibrate_similarity_threshold,
    evaluate_similarity_threshold,
    build_submission_dataframe,
    save_submission
)


# 构造模拟候选数据
@pytest.fixture
def candidates():

    return {
        "topic_ids": ["t1", "t2", "t3"],

        "content_ids": ["c1", "c2", "c3", "c4"],

        "topk_indices": np.array([
            [0, 1, 2],
            [1, 2, 3],
            [2, 0, 1]
        ], dtype=np.int32),

        "topk_scores": np.array([
            [0.95, 0.80, 0.40],
            [0.90, 0.70, 0.20],
            [0.85, 0.60, 0.30]
        ], dtype=np.float32)
    }


# 构造真实关联标签
@pytest.fixture
def labels():

    return {
        "t1": ["c1", "c2"],
        "t2": ["c2", "c4"],
        "t3": ["c4"]
    }


# 测试提交顺序和 Topic ID 映射
def test_build_submission_order(candidates):

    sample = pd.DataFrame({
        "topic_id": ["t2", "t1"],
        "content_ids": ["", ""]
    })

    result = build_submission_dataframe(
        sample,
        candidates,
        score_threshold=0.75
    )

    assert result["topic_id"].tolist() == ["t2", "t1"]

    assert result["content_ids"].tolist() == [
        "c2",
        "c1 c2"
    ]


# 测试超过阈值的候选全部被过滤时保留一个结果
def test_minimum_candidate(candidates):

    sample = pd.DataFrame({
        "topic_id": ["t2"],
        "content_ids": [""]
    })

    result = build_submission_dataframe(
        sample,
        candidates,
        score_threshold=2.0,
        min_candidates=1
    )

    assert result.loc[0, "content_ids"] == "c2"


# 测试开发集阈值搜索
def test_calibrate_threshold(candidates, labels):

    result = calibrate_similarity_threshold(
        candidates,
        labels,
        development_topic_ids=["t1", "t2"],
        threshold_grid_size=101
    )

    assert np.isfinite(result["threshold"])
    assert 0.0 <= result["development_f2"] <= 1.0
    assert result["topic_count"] == 2


# 测试固定阈值评估
def test_evaluate_threshold(candidates, labels):

    result = evaluate_similarity_threshold(
        candidates,
        labels,
        target_topic_ids=["t1", "t2"],
        threshold=0.75
    )

    assert result["topic_count"] == 2
    assert 0.0 <= result["mean_f2"] <= 1.0


# 测试提交 Topic 不存在于候选结果
def test_missing_topic(candidates):

    sample = pd.DataFrame({
        "topic_id": ["unknown"],
        "content_ids": [""]
    })

    with pytest.raises(ValueError, match="缺少提交 Topic"):

        build_submission_dataframe(
            sample,
            candidates,
            score_threshold=0.5
        )


# 测试提交模板存在重复 Topic
def test_duplicate_submission_topic(candidates):

    sample = pd.DataFrame({
        "topic_id": ["t1", "t1"],
        "content_ids": ["", ""]
    })

    with pytest.raises(ValueError, match="重复 ID"):

        build_submission_dataframe(
            sample,
            candidates,
            score_threshold=0.5
        )


# 测试候选分数没有降序排列
def test_unsorted_candidate_scores(candidates):

    candidates["topk_scores"][0] = [
        0.4, 0.8, 0.95
    ]

    sample = pd.DataFrame({
        "topic_id": ["t1"],
        "content_ids": [""]
    })

    with pytest.raises(ValueError, match="降序排列"):

        build_submission_dataframe(
            sample,
            candidates,
            score_threshold=0.5
        )


# 测试非法预测数量范围
def test_invalid_candidate_limits(candidates):

    sample = pd.DataFrame({
        "topic_id": ["t1"],
        "content_ids": [""]
    })

    with pytest.raises(ValueError, match="预测数量范围"):

        build_submission_dataframe(
            sample,
            candidates,
            score_threshold=0.5,
            min_candidates=4
        )


# 测试 CSV 保存格式
def test_save_submission(tmp_path):

    submission = pd.DataFrame({
        "topic_id": ["t1", "t2"],
        "content_ids": ["c1 c2", "c3"]
    })

    output_path = tmp_path / "submission.csv"

    result_path = save_submission(
        submission,
        output_path
    )

    assert result_path.is_file()

    loaded = pd.read_csv(
        result_path,
        dtype=str
    )

    assert loaded.columns.tolist() == [
        "topic_id",
        "content_ids"
    ]

    assert loaded["topic_id"].tolist() == [
        "t1", "t2"
    ]

    assert loaded["content_ids"].tolist() == [
        "c1 c2", "c3"
    ]




# 测试高阈值下允许零预测
def test_threshold_can_produce_empty_predictions(candidates):

    sample = pd.DataFrame({
        "topic_id": ["t1", "t2"],
        "content_ids": ["", ""]
    })

    result = build_submission_dataframe(
        sample,
        candidates,
        score_threshold=1.0
    )

    assert result["content_ids"].tolist() == ["", ""]


# 测试零预测时 F2 和预测数量统计
def test_zero_prediction_evaluation(candidates, labels):

    result = evaluate_similarity_threshold(
        candidates,
        labels,
        target_topic_ids=["t1", "t2"],
        threshold=1.0
    )

    assert result["mean_f2"] == 0.0
    assert result["mean_predicted_count"] == 0.0
    assert result["zero_prediction_topic_count"] == 2


# 测试提交文件允许空 content_ids
def test_save_submission_allows_empty_content_ids(tmp_path):

    submission = pd.DataFrame({
        "topic_id": ["t1", "t2"],
        "content_ids": ["c1 c2", ""]
    })

    output_path = save_submission(
        submission,
        tmp_path / "submission.csv"
    )

    loaded = pd.read_csv(
        output_path,
        dtype=str,
        keep_default_na=False
    )

    assert loaded["content_ids"].tolist() == ["c1 c2", ""]


# 自动确定阈值后，预测数量随各 Topic 的分数分布变化
def test_calibrated_threshold_variable_counts():
    candidates = {
        "topic_ids": ["a", "b", "test_a", "test_b"],
        "content_ids": ["x", "y", "z"],
        "topk_indices": np.tile([0, 1, 2], (4, 1)),
        "topk_scores": np.array([
            [0.95, 0.2, 0.1],
            [0.95, 0.9, 0.85],
            [0.95, 0.2, 0.1],
            [0.95, 0.9, 0.85]
        ], dtype=np.float32)
    }
    labels = {"a": ["x"], "b": ["x", "y", "z"]}
    result = calibrate_similarity_threshold(candidates, labels, ["a", "b"])
    assert result["development_f2"] == pytest.approx(1.0)
    sample = pd.DataFrame({"topic_id": ["test_b", "test_a"], "content_ids": ["", ""]})
    predictions = build_submission_dataframe(sample, candidates, result["threshold"])
    assert predictions["content_ids"].tolist() == ["x y z", "x"]


# 测试 BM25 排序结果的相对分差筛选、填充位和模板顺序
def test_build_ranked_submission_relative_gap_and_padding():
    from src.retrieval.title_bm25 import Ranking
    from src.retrieval.submission import build_ranked_submission_dataframe

    ranking = Ranking(
        indices=np.array([
            [0, 1, -1],
            [2, -1, -1],
            [-1, -1, -1]
        ], dtype=np.int32),
        scores=np.array([
            [4.5, 1.0, -np.inf],
            [0.5, -np.inf, -np.inf],
            [-np.inf, -np.inf, -np.inf]
        ], dtype=np.float32)
    )
    sample = pd.DataFrame({
        "topic_id": ["t2", "t1"],
        "content_ids": ["", ""]
    })

    result = build_ranked_submission_dataframe(
        sample,
        ["t1", "t2", "t3"],
        ["c1", "c2", "c3"],
        ranking,
        selection_method="relative",
        selection_parameter=1.0,
        max_candidates=2
    )

    assert result["topic_id"].tolist() == ["t2", "t1"]
    assert result["content_ids"].tolist() == ["c3", "c1"]


# 测试固定数量截断与候选不足时的安全处理
def test_build_ranked_submission_fixed_count():
    from src.retrieval.title_bm25 import Ranking
    from src.retrieval.submission import build_ranked_submission_dataframe

    ranking = Ranking(
        indices=np.array([[1, 0, -1]], dtype=np.int32),
        scores=np.array([[2.0, 1.0, -np.inf]], dtype=np.float32)
    )
    sample = pd.DataFrame({"topic_id": ["t1"], "content_ids": [""]})

    result = build_ranked_submission_dataframe(
        sample,
        ["t1"],
        ["c1", "c2"],
        ranking,
        selection_method="fixed",
        selection_parameter=1,
        max_candidates=2
    )

    assert result.loc[0, "content_ids"] == "c2"


# 测试填充位不能出现在有效候选之前
def test_build_ranked_submission_rejects_non_trailing_padding():
    from src.retrieval.title_bm25 import Ranking
    from src.retrieval.submission import build_ranked_submission_dataframe

    ranking = Ranking(
        indices=np.array([[-1, 0]], dtype=np.int32),
        scores=np.array([[-np.inf, 1.0]], dtype=np.float32)
    )
    sample = pd.DataFrame({"topic_id": ["t1"], "content_ids": [""]})

    with pytest.raises(ValueError, match="末尾"):
        build_ranked_submission_dataframe(
            sample,
            ["t1"],
            ["c1"],
            ranking,
            selection_method="relative",
            selection_parameter=0.5
        )



# Kaggle 提交要求每条 Topic 至少有一个候选。
def test_build_ranked_submission_rejects_topic_without_candidates():
    from src.retrieval.title_bm25 import Ranking
    from src.retrieval.submission import build_ranked_submission_dataframe

    ranking = Ranking(
        indices=np.array([[-1, -1]], dtype=np.int32),
        scores=np.array([[-np.inf, -np.inf]], dtype=np.float32)
    )
    sample = pd.DataFrame({"topic_id": ["t1"], "content_ids": [""]})

    with pytest.raises(ValueError, match="至少需要一个"):
        build_ranked_submission_dataframe(
            sample,
            ["t1"],
            ["c1"],
            ranking,
            selection_method="relative",
            selection_parameter=1.0
        )
