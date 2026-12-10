import json
import numpy as np
import pytest

from src.retrieval.candidate_store import (
    save_candidates,
    load_candidates
)


# 构造候选结果测试数据
@pytest.fixture
def candidate_data(tmp_path):
    topic_ids=["t1","t2"]
    content_ids=["c1","c2","c3","c4"]

    topk_indices=np.array([
        [0,3],
        [1,2]
    ],dtype=np.int32)

    topk_scores=np.array([
        [0.9,0.7],
        [0.8,0.6]
    ],dtype=np.float32)

    # 创建模拟 Embedding 存储目录
    embedding_dir=(
        tmp_path
        / "processed"
        / "embeddings"
        / "test-model--revision"
    )
    embedding_dir.mkdir(parents=True)

    # 写入模拟 Embedding 元数据
    metadata={
        "model_name":"test-model",
        "model_revision":"revision",
        "max_seq_length":512,
        "normalize_embeddings":True,
        "topic_prefix":"query: ",
        "content_prefix":"passage: ",
        "dimension":384,
        "topic_count":2,
        "content_count":4
    }

    with (embedding_dir/"metadata.json").open("w",encoding="utf-8") as file:
        json.dump(metadata,file)

    return (
        topic_ids,
        content_ids,
        topk_indices,
        topk_scores,
        embedding_dir
    )


# 测试候选结果保存和读取
def test_save_and_load_candidates(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    # 保存候选结果
    output_dir=save_candidates(
        topic_ids,
        content_ids,
        indices,
        scores,
        embedding_dir
    )

    # 检查保存目录
    assert output_dir==(
        embedding_dir.parent.parent
        / "candidates"
        / embedding_dir.name
    )

    # 读取候选结果
    results=load_candidates(output_dir)

    # 检查 ID
    assert results["topic_ids"]==topic_ids
    assert results["content_ids"]==content_ids

    # 检查候选索引和相似度分数
    np.testing.assert_array_equal(
        results["topk_indices"],
        indices
    )

    np.testing.assert_allclose(
        results["topk_scores"],
        scores
    )

    # 检查元数据
    assert results["metadata"]["model_name"]=="test-model"
    assert results["metadata"]["top_k"]==2


# 测试候选索引和分数形状不一致
def test_different_candidate_shapes(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    scores=scores[:,:1]

    with pytest.raises(ValueError,match="形状不一致"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试 Topic 数量与候选矩阵行数不一致
def test_different_topic_counts(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    topic_ids=topic_ids[:1]

    with pytest.raises(ValueError,match="Topic ID 数量"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试候选索引不是整数
def test_invalid_candidate_indices(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    indices=indices.astype(np.float32)

    with pytest.raises(ValueError,match="必须是整数"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试候选索引超出 Content 范围
def test_candidate_index_out_of_range(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    indices[0,0]=len(content_ids)

    with pytest.raises(ValueError,match="超出 Content ID 范围"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试同一 Topic 的候选索引不能重复
def test_duplicate_candidate_indices(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    indices[0]=[0,0]

    with pytest.raises(ValueError,match="候选索引存在重复值"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试读取到重复候选索引时拒绝加载
def test_load_duplicate_candidate_indices(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    output_dir=save_candidates(
        topic_ids,
        content_ids,
        indices,
        scores,
        embedding_dir
    )

    indices[0]=[0,0]
    np.savez_compressed(
        output_dir/"candidates.npz",
        topic_ids=np.asarray(topic_ids,dtype=np.str_),
        content_ids=np.asarray(content_ids,dtype=np.str_),
        topk_indices=indices,
        topk_scores=scores
    )

    with pytest.raises(ValueError,match="候选索引存在重复值"):
        load_candidates(output_dir)


# 测试相似度分数存在非法数值
def test_invalid_candidate_scores(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    scores[0,0]=np.nan

    with pytest.raises(ValueError,match="非法数值"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试相似度分数没有按照降序排列
def test_candidate_scores_not_sorted(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    scores[0]=[0.5,0.9]

    with pytest.raises(ValueError,match="降序排列"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试 Topic ID 存在重复
def test_duplicate_topic_ids(candidate_data):
    topic_ids,content_ids,indices,scores,embedding_dir=candidate_data

    topic_ids=["t1","t1"]

    with pytest.raises(ValueError,match="重复 ID"):
        save_candidates(
            topic_ids,
            content_ids,
            indices,
            scores,
            embedding_dir
        )


# 测试 Embedding 元数据缺失
def test_missing_embedding_metadata(tmp_path):
    embedding_dir=tmp_path/"embeddings"/"test-model"
    embedding_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        save_candidates(
            ["t1"],
            ["c1"],
            np.array([[0]],dtype=np.int32),
            np.array([[0.9]],dtype=np.float32),
            embedding_dir
        )


# 测试候选结果文件缺失
def test_missing_candidate_file(tmp_path):
    candidate_dir=tmp_path/"candidates"
    candidate_dir.mkdir()

    metadata={
        "model_name":"test-model",
        "model_revision":"revision",
        "topic_count":1,
        "content_count":1,
        "top_k":1
    }

    with (candidate_dir/"metadata.json").open("w",encoding="utf-8") as file:
        json.dump(metadata,file)

    with pytest.raises(FileNotFoundError):
        load_candidates(candidate_dir)
