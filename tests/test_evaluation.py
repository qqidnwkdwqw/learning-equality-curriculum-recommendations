<<<<<<< HEAD

=======
>>>>>>> 9b155e351bd502f2aa9e3a49298f7d45a9187e22
import numpy as np
import pytest

from src.retrieval.evaluation import evaluate_retrieval


<<<<<<< HEAD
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
=======
# 构造评估测试数据
@pytest.fixture
def evaluation_data():
    # 故意让 Topic 顺序与测试集顺序不同，检查 ID 到矩阵行号的映射
    topic_ids=["t2","t1"]
    content_ids=["c1","c2","c3","c4"]

    # 第 0 行对应 t2，第 1 行对应 t1
    topk_indices=np.array([
        [3,2,1,0],
        [0,1,2,3]
    ],dtype=np.int32)

    # 每条 Topic 的真实关联 Content
    topic_to_content_ids={
        "t1":["c1","c3","c4"],
        "t2":["c2"]
    }

    # 测试集顺序与 topic_ids 不同
    test_topic_ids=["t1","t2"]

    return {
        "topic_ids":topic_ids,
        "content_ids":content_ids,
        "topk_indices":topk_indices,
        "topic_to_content_ids":topic_to_content_ids,
        "test_topic_ids":test_topic_ids,
        "k_values":(1,2,3,4)
    }


# 测试各项指标的计算结果
def test_evaluate_retrieval_metrics(evaluation_data):
    results=evaluate_retrieval(**evaluation_data)

    assert results["topic_count"]==2

    metrics=results["metrics"]

    # K=1：两条 Topic 中只有 t1 命中
    assert metrics["f2@1"]==pytest.approx(5/26)
    assert metrics["precision@1"]==pytest.approx(0.5)
    assert metrics["recall@1"]==pytest.approx(1/6)
    assert metrics["mrr@1"]==pytest.approx(0.5)
    assert metrics["ndcg@1"]==pytest.approx(0.5)

    # K=2：t1 命中一个，t2 尚未命中
    assert metrics["f2@2"]==pytest.approx(5/28)
    assert metrics["precision@2"]==pytest.approx(0.25)
    assert metrics["recall@2"]==pytest.approx(1/6)
    assert metrics["mrr@2"]==pytest.approx(0.5)

    expected_ndcg_t1=1/(1+1/np.log2(3))
    assert metrics["ndcg@2"]==pytest.approx(expected_ndcg_t1/2)

    # K=3：t1 命中两个，t2 在第 3 位命中一个
    assert metrics["f2@3"]==pytest.approx(29/42)
    assert metrics["precision@3"]==pytest.approx(0.5)
    assert metrics["recall@3"]==pytest.approx(5/6)
    assert metrics["mrr@3"]==pytest.approx(2/3)

    ideal_dcg_t1=(
        1
        +1/np.log2(3)
        +1/np.log2(4)
    )
    expected_ndcg_t1=1.5/ideal_dcg_t1
    assert metrics["ndcg@3"]==pytest.approx(
        (expected_ndcg_t1+0.5)/2
    )

    # K=4：两条 Topic 的真实关联 Content 均全部命中
    assert metrics["f2@4"]==pytest.approx(25/32)
    assert metrics["precision@4"]==pytest.approx(0.5)
    assert metrics["recall@4"]==pytest.approx(1.0)
    assert metrics["mrr@4"]==pytest.approx(2/3)
    assert metrics["ndcg@4"]==pytest.approx(0.75)


# 测试返回的指标名称
def test_metric_names(evaluation_data):
    results=evaluate_retrieval(**evaluation_data)

    expected_names={
        f"{metric}@{k}"
        for metric in ["f2","precision","recall","mrr","ndcg"]
        for k in evaluation_data["k_values"]
    }

    assert set(results["metrics"])==expected_names


# 测试候选索引不是二维数组
def test_invalid_candidate_dimensions(evaluation_data):
    evaluation_data["topk_indices"]=np.array([0,1,2,3])

    with pytest.raises(ValueError,match="二维数组"):
        evaluate_retrieval(**evaluation_data)


# 测试 Topic ID 数量与候选矩阵行数不一致
def test_topic_count_mismatch(evaluation_data):
    evaluation_data["topic_ids"]=["t1"]

    with pytest.raises(ValueError,match="Topic ID 数量"):
        evaluate_retrieval(**evaluation_data)


# 测试候选矩阵没有候选列
def test_empty_candidate_matrix(evaluation_data):
    evaluation_data["topk_indices"]=np.empty((2,0),dtype=np.int32)

    with pytest.raises(ValueError,match="候选矩阵不能为空"):
        evaluate_retrieval(**evaluation_data)


# 测试候选索引不是整数
def test_candidate_indices_not_integer(evaluation_data):
    evaluation_data["topk_indices"]=(
        evaluation_data["topk_indices"].astype(np.float32)
    )

    with pytest.raises(ValueError,match="必须是整数"):
        evaluate_retrieval(**evaluation_data)


# 测试候选索引超出 Content 范围
@pytest.mark.parametrize(
    "invalid_index",
    [-1,4]
)
def test_candidate_index_out_of_range(evaluation_data,invalid_index):
    evaluation_data["topk_indices"][0,0]=invalid_index

    with pytest.raises(ValueError,match="超出 Content ID 范围"):
        evaluate_retrieval(**evaluation_data)


# 测试同一 Topic 的候选索引不能重复
def test_duplicate_candidate_indices(evaluation_data):
    evaluation_data["topk_indices"][0]=[0,0,1,2]

    with pytest.raises(ValueError,match="候选索引存在重复值"):
        evaluate_retrieval(**evaluation_data)


# 测试测试集 Topic 必须存在于候选结果中
def test_missing_test_topic(evaluation_data):
    evaluation_data["test_topic_ids"]=["t3"]

    with pytest.raises(ValueError,match="测试集 Topic 不存在"):
        evaluate_retrieval(**evaluation_data)


# 测试测试集 Topic 必须具有真实关联标签
def test_missing_relevant_labels(evaluation_data):
    evaluation_data["topic_to_content_ids"].pop("t1")

    with pytest.raises(ValueError,match="缺少真实关联标签"):
        evaluate_retrieval(**evaluation_data)


# 测试真实关联 Content 列表不能为空
def test_empty_relevant_labels(evaluation_data):
    evaluation_data["topic_to_content_ids"]["t1"]=[]

    with pytest.raises(ValueError,match="没有真实关联 Content"):
        evaluate_retrieval(**evaluation_data)


# 测试真实关联 Content 不能重复
def test_duplicate_relevant_content_ids(evaluation_data):
    evaluation_data["topic_to_content_ids"]["t1"]=[
        "c1","c1","c3"
    ]

    with pytest.raises(ValueError,match="存在重复关联 Content"):
        evaluate_retrieval(**evaluation_data)


# 测试真实关联不能引用不存在的 Content
def test_unknown_relevant_content_id(evaluation_data):
    evaluation_data["topic_to_content_ids"]["t1"]=[
        "c1","c3","c_unknown"
    ]

    with pytest.raises(ValueError,match="引用了不存在的 Content"):
        evaluate_retrieval(**evaluation_data)


# 测试 Topic、Content 和测试集 ID 不能为空
@pytest.mark.parametrize(
    "field",
    ["topic_ids","content_ids","test_topic_ids"]
)
def test_empty_id_list(evaluation_data,field):
    evaluation_data[field]=[]

    with pytest.raises(ValueError,match="ID 不能为空"):
        evaluate_retrieval(**evaluation_data)


# 测试 ID 列表不能包含空值或非法值
@pytest.mark.parametrize(
    "field,invalid_ids",
    [
        ("topic_ids",["t1",""]),
        ("content_ids",["c1",None]),
        ("test_topic_ids",["t1","  "])
    ]
)
def test_invalid_ids(evaluation_data,field,invalid_ids):
    evaluation_data[field]=invalid_ids

    with pytest.raises(ValueError,match="非法 ID"):
        evaluate_retrieval(**evaluation_data)


# 测试 ID 列表不能重复
@pytest.mark.parametrize(
    "field,duplicate_ids",
    [
        ("topic_ids",["t1","t1"]),
        ("content_ids",["c1","c1"]),
        ("test_topic_ids",["t1","t1"])
    ]
)
def test_duplicate_ids(evaluation_data,field,duplicate_ids):
    evaluation_data[field]=duplicate_ids

    with pytest.raises(ValueError,match="重复 ID"):
        evaluate_retrieval(**evaluation_data)


# 测试 K 值列表不能为空
@pytest.mark.parametrize("k_values",[[],()])
def test_empty_k_values(evaluation_data,k_values):
    evaluation_data["k_values"]=k_values

    with pytest.raises(ValueError,match="k_values 不能为空"):
        evaluate_retrieval(**evaluation_data)


# 测试 K 必须是正整数
@pytest.mark.parametrize("k_value",[0,-1,1.5,True])
def test_invalid_k_value(evaluation_data,k_value):
    evaluation_data["k_values"]=(k_value,)

    with pytest.raises(ValueError,match="K 必须是正整数"):
        evaluate_retrieval(**evaluation_data)


# 测试 K 值不能重复
def test_duplicate_k_values(evaluation_data):
    evaluation_data["k_values"]=(1,1)

    with pytest.raises(ValueError,match="K 值不能重复"):
        evaluate_retrieval(**evaluation_data)


# 测试 K 不能超过候选矩阵的列数
def test_k_exceeds_candidate_count(evaluation_data):
    evaluation_data["k_values"]=(5,)

    with pytest.raises(ValueError,match="K 不能超过候选数量"):
        evaluate_retrieval(**evaluation_data)
>>>>>>> 9b155e351bd502f2aa9e3a49298f7d45a9187e22
