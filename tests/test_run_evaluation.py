
import numpy as np
import pytest

from src.retrieval.run_evaluation import evaluate_validation_set


# 构造测试数据
@pytest.fixture
def evaluation_data():
    candidates={
        "topic_ids":["t2","t1"],
        "content_ids":["c1","c2","c3"],
        "topk_indices":np.array([
            [1,2,0],
            [2,0,1]
        ],dtype=np.int32)
    }

    topic_to_content_ids={
        "t1":["c1"],
        "t2":["c2"]
    }

    # 只评估 t1，不评估训练集中的 t2
    validation_topic_ids=["t1"]

    return (
        candidates,
        topic_to_content_ids,
        validation_topic_ids
    )


# 测试只评估测试集 Topic，并正确计算指标
def test_evaluate_validation_set(evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data

    results=evaluate_validation_set(
        candidates,
        topic_to_content_ids,
        validation_topic_ids,
        k_values=(1,2)
    )

    # 只评估一条测试集 Topic
    assert results["topic_count"]==1

    metrics=results["metrics"]

    # t1 的候选顺序为 c3、c1、c2
    assert metrics["f2@1"]==pytest.approx(0.0)
    assert metrics["f2@2"]==pytest.approx(5/6)

    assert metrics["precision@2"]==pytest.approx(0.5)
    assert metrics["recall@2"]==pytest.approx(1.0)
    assert metrics["mrr@2"]==pytest.approx(0.5)
    assert metrics["ndcg@2"]==pytest.approx(1/np.log2(3))


# 测试缺少测试集真实关联标签
def test_missing_validation_labels(evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data

    topic_to_content_ids.pop("t1")

    with pytest.raises(ValueError,match="缺少真实关联标签"):
        evaluate_validation_set(
            candidates,
            topic_to_content_ids,
            validation_topic_ids,
            k_values=(1,2)
        )


# 测试测试集 Topic 不存在于候选结果中
def test_missing_validation_candidate(evaluation_data):
    candidates,topic_to_content_ids,validation_topic_ids=evaluation_data

    validation_topic_ids=["t3"]

    with pytest.raises(ValueError,match="测试集 Topic 不存在"):
        evaluate_validation_set(
            candidates,
            topic_to_content_ids,
            validation_topic_ids,
            k_values=(1,2)
        )
