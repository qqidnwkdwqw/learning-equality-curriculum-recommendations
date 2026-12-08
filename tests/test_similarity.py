import numpy as np
import pytest

from src.retrieval.similarity import compute_topk_similarities


# 构造测试向量
@pytest.fixture
def embedding_data():
    topic_embeddings=np.array([
        [1,0],
        [0,1],
        [0.8,0.6]
    ],dtype=np.float32)

    content_embeddings=np.array([
        [1,0],
        [0,1],
        [-1,0],
        [0.6,0.8]
    ],dtype=np.float32)

    return topic_embeddings,content_embeddings


# 测试相似度计算和 Top-K 结果
def test_compute_topk_similarities(embedding_data):
    topic_embeddings,content_embeddings=embedding_data

    indices,scores=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=2,
        batch_size=2
    )

    # 检查结果矩阵形状和数据类型
    assert indices.shape==(3,2)
    assert scores.shape==(3,2)
    assert indices.dtype==np.int32
    assert scores.dtype==np.float32

    # 检查每条 Topic 对应的 Top-K Content 索引
    np.testing.assert_array_equal(
        indices,
        [
            [0,3],
            [1,3],
            [3,0]
        ]
    )

    # 检查对应的相似度分数
    np.testing.assert_allclose(
        scores,
        [
            [1,0.6],
            [1,0.8],
            [0.96,0.8]
        ],
        atol=1e-6
    )


# 测试 Top-K 分数是否按照从高到低排列
def test_topk_scores_sorted(embedding_data):
    topic_embeddings,content_embeddings=embedding_data

    _,scores=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=3
    )

    assert np.all(scores[:,:-1]>=scores[:,1:])


# 测试不同 batch_size 是否得到相同结果
def test_different_batch_sizes(embedding_data):
    topic_embeddings,content_embeddings=embedding_data

    indices_1,scores_1=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=2,
        batch_size=1
    )

    indices_2,scores_2=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=2,
        batch_size=2
    )

    np.testing.assert_array_equal(indices_1,indices_2)
    np.testing.assert_allclose(scores_1,scores_2,atol=1e-6)


# 测试 Top-K 等于 Content 总数
def test_topk_equals_content_count():
    topic_embeddings=np.array([[1,0]],dtype=np.float32)
    content_embeddings=np.array([
        [1,0],
        [0,1],
        [-1,0],
        [0.6,0.8]
    ],dtype=np.float32)

    indices,scores=compute_topk_similarities(
        topic_embeddings,
        content_embeddings,
        top_k=4
    )

    np.testing.assert_array_equal(indices,[[0,3,1,2]])
    np.testing.assert_allclose(scores,[[1,0.6,0,-1]],atol=1e-6)


# 测试输入不是二维矩阵
def test_invalid_embedding_dimensions():
    with pytest.raises(ValueError,match="二维数组"):
        compute_topk_similarities(
            np.array([1,0]),
            np.array([[1,0]])
        )


# 测试 Embedding 矩阵为空
@pytest.mark.parametrize(
    "topic_embeddings,content_embeddings",
    [
        (np.empty((0,2)),np.ones((2,2))),
        (np.ones((2,2)),np.empty((0,2)))
    ]
)
def test_empty_embeddings(topic_embeddings,content_embeddings):
    with pytest.raises(ValueError,match="不能为空"):
        compute_topk_similarities(
            topic_embeddings,
            content_embeddings
        )


# 测试 Topic 和 Content 向量维度不一致
def test_different_embedding_dimensions():
    with pytest.raises(ValueError,match="维度不一致"):
        compute_topk_similarities(
            np.ones((2,3)),
            np.ones((3,4))
        )


# 测试 Embedding 中存在非法数值
@pytest.mark.parametrize(
    "topic_embeddings,content_embeddings",
    [
        (np.array([[np.nan,1]]),np.ones((2,2))),
        (np.ones((2,2)),np.array([[np.inf,1]]))
    ]
)
def test_invalid_embedding_values(topic_embeddings,content_embeddings):
    with pytest.raises(ValueError,match="非法数值"):
        compute_topk_similarities(
            topic_embeddings,
            content_embeddings
        )


# 测试非法 Top-K
@pytest.mark.parametrize("top_k",[0,-1,5])
def test_invalid_top_k(embedding_data,top_k):
    topic_embeddings,content_embeddings=embedding_data

    with pytest.raises(ValueError):
        compute_topk_similarities(
            topic_embeddings,
            content_embeddings,
            top_k=top_k
        )


# 测试非法 batch_size
@pytest.mark.parametrize("batch_size",[0,-1])
def test_invalid_batch_size(embedding_data,batch_size):
    topic_embeddings,content_embeddings=embedding_data

    with pytest.raises(ValueError,match="batch_size"):
        compute_topk_similarities(
            topic_embeddings,
            content_embeddings,
            top_k=2,
            batch_size=batch_size
        )
