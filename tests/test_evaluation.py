
import numpy as np
import pytest

from src.retrieval.evaluation import evaluate_retrieval


# 构造测试数据
@pytest.fixture
def evaluation_data():
    topic_ids=["t1","t2"]
    content_ids=["c1","c2","c3","c4"]

    # 每行表示一条 Topic 对应的候选 Content 索引
    topk_indices=np.array([
        [0,2,1,3],
        [1,3,0,2]
    ],dtype=np.int32)

    # 真实关联关系
    topic_to_content_ids={
        "t1":["c2","c4"],
        "t2":["c2"]
    }

    test_topic_ids=["t1","t2"]

    return (
        topic_ids,
        content_ids,
        topk_indices,
        topic_to_content_ids,
        test_topic_ids
    )


# 测试各项评估指标的计算结果
def test_evaluate_retrieval(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    results=evaluate_retrieval(
        topic_ids,
        content_ids,
        indices,
        relations,
        test_ids,
        k_values=(1,3,4)
    )

    metrics=results["metrics"]

    # 检查测试集数量
    assert results["topic_count"]==2

    # 检查 Mean F2
    assert metrics["f2@1"]==pytest.approx(0.5)
    assert metrics["f2@3"]==pytest.approx(45/77)
    assert metrics["f2@4"]==pytest.approx(35/48)

    # 检查 Precision
    assert metrics["precision@1"]==pytest.approx(0.5)
    assert metrics["precision@3"]==pytest.approx(1/3)
    assert metrics["precision@4"]==pytest.approx(0.375)

    # 检查 Recall
    assert metrics["recall@1"]==pytest.approx(0.5)
    assert metrics["recall@3"]==pytest.approx(0.75)
    assert metrics["recall@4"]==pytest.approx(1.0)

    # 检查 MRR
    assert metrics["mrr@1"]==pytest.approx(0.5)
    assert metrics["mrr@3"]==pytest.approx(2/3)
    assert metrics["mrr@4"]==pytest.approx(2/3)

    # 检查 nDCG
    ideal_dcg=1+1/np.log2(3)

    ndcg_3=(
        1/np.log2(4)/ideal_dcg+1
    )/2

    ndcg_4=(
        (1/np.log2(4)+1/np.log2(5))/ideal_dcg+1
    )/2

    assert metrics["ndcg@1"]==pytest.approx(0.5)
    assert metrics["ndcg@3"]==pytest.approx(ndcg_3)
    assert metrics["ndcg@4"]==pytest.approx(ndcg_4)


# 测试测试集 Topic 不存在于候选结果中
def test_unknown_test_topic(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    test_ids=["t999"]

    with pytest.raises(ValueError,match="不存在于候选结果"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试测试集 Topic 缺少真实关联标签
def test_missing_ground_truth(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    del relations["t1"]

    with pytest.raises(ValueError,match="缺少真实关联标签"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试真实关联 Content 为空
def test_empty_ground_truth(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    relations["t1"]=[]

    with pytest.raises(ValueError,match="没有真实关联 Content"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试真实关联中存在不存在的 Content ID
def test_unknown_ground_truth_content(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    relations["t1"]=["c999"]

    with pytest.raises(ValueError,match="不存在的 Content"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试候选索引矩阵不是二维数组
def test_invalid_candidate_dimensions(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    indices=indices.flatten()

    with pytest.raises(ValueError,match="二维数组"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试候选索引数量与 Topic 数量不一致
def test_different_topic_counts(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    indices=indices[:1]

    with pytest.raises(ValueError,match="行数不一致"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试候选索引不是整数
def test_invalid_candidate_indices(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    indices=indices.astype(np.float32)

    with pytest.raises(ValueError,match="必须是整数"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试候选索引超出 Content 范围
def test_candidate_index_out_of_range(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    indices[0,0]=len(content_ids)

    with pytest.raises(ValueError,match="超出 Content ID 范围"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试同一条 Topic 的候选索引存在重复
def test_duplicate_candidate_indices(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    indices[0,1]=indices[0,0]

    with pytest.raises(ValueError,match="候选索引存在重复"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试非法 K 值
@pytest.mark.parametrize(
    "k_values",
    [
        (0,),
        (-1,),
        (5,),
        (1,1)
    ]
)
def test_invalid_k_values(evaluation_data,k_values):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    with pytest.raises(ValueError):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=k_values
        )


# 测试测试集 Topic ID 重复
def test_duplicate_test_topic_ids(evaluation_data):
    topic_ids,content_ids,indices,relations,test_ids=evaluation_data

    test_ids=["t1","t1"]

    with pytest.raises(ValueError,match="重复 ID"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            test_ids,
            k_values=(1,2)
        )


# 测试测试集为空
def test_empty_test_topic_ids(evaluation_data):
    topic_ids,content_ids,indices,relations,_=evaluation_data

    with pytest.raises(ValueError,match="不能为空"):
        evaluate_retrieval(
            topic_ids,
            content_ids,
            indices,
            relations,
            [],
            k_values=(1,2)
        )
