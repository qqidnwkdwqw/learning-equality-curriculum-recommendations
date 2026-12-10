# 保存和读取 Top-K 候选结果

import json
from pathlib import Path
import numpy as np

# 检查 Topic 和 Content ID
def _validate_ids(
    ids: list[str],
    name: str
)->None:
    if not ids:
        raise ValueError(f"{name} ID 不能为空。")

    if any(not isinstance(sample_id,str) or not sample_id.strip() for sample_id in ids):
        raise ValueError(f"{name} 存在非法 ID。")

    if len(ids)!=len(set(ids)):
        raise ValueError(f"{name} 存在重复 ID。")


# 检查候选索引矩阵和相似度矩阵
def _validate_candidate_data(
    topic_ids: list[str],
    content_ids: list[str],
    topk_indices: np.ndarray,
    topk_scores: np.ndarray
)->tuple[np.ndarray,np.ndarray]:

    # 检查 ID
    _validate_ids(topic_ids,"Topic")
    _validate_ids(content_ids,"Content")

    # 转换为 NumPy 数组
    topk_indices=np.asarray(topk_indices)
    topk_scores=np.asarray(topk_scores,dtype=np.float32)

    # 检查矩阵维度
    if topk_indices.ndim!=2 or topk_scores.ndim!=2:
        raise ValueError("候选索引和相似度矩阵必须是二维数组。")

    # 检查两个矩阵的形状
    if topk_indices.shape!=topk_scores.shape:
        raise ValueError("候选索引和相似度矩阵的形状不一致。")

    # 检查 Topic 数量
    if topk_indices.shape[0]!=len(topic_ids):
        raise ValueError("Topic ID 数量与候选矩阵行数不一致。")

    # 检查 Top-K 数量
    top_k=topk_indices.shape[1]
    if top_k==0 or top_k>len(content_ids):  
        raise ValueError("Top-K 数量不合法。")

    # 检查索引类型
    if not np.issubdtype(topk_indices.dtype,np.integer):
        raise ValueError("候选索引必须是整数。")

    # 检查 Content 索引范围
    if np.any(topk_indices<0) or np.any(topk_indices>=len(content_ids)):
        raise ValueError("候选索引超出 Content ID 范围。")

    # 同一 Topic 的候选结果不能重复引用同一个 Content
    if any(len(set(row.tolist()))!=len(row) for row in topk_indices):
        raise ValueError("候选索引存在重复值。")

    # 检查相似度分数
    if not np.isfinite(topk_scores).all():
        raise ValueError("相似度分数存在非法数值。")

    # 检查分数是否按照降序排列
    if not np.all(topk_scores[:,:-1]>=topk_scores[:,1:]):
        raise ValueError("相似度分数必须按照降序排列。")

    # 统一存储数据类型
    topk_indices=topk_indices.astype(np.int32)
    topk_scores=topk_scores.astype(np.float32)

    return topk_indices,topk_scores


# 保存 Top-K 候选结果
def save_candidates(
    topic_ids: list[str],
    content_ids: list[str],
    topk_indices: np.ndarray,
    topk_scores: np.ndarray,
    embedding_dir: str | Path
)->Path:

    # 检查 Embedding 存储目录
    embedding_dir=Path(embedding_dir)
    if not embedding_dir.is_dir():
        raise FileNotFoundError(
            f"找不到 Embedding 目录：{embedding_dir}"
        )

    # 读取 Embedding 元数据
    metadata_path=embedding_dir/"metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"找不到 Embedding 元数据：{metadata_path}"
        )

    with metadata_path.open("r",encoding="utf-8") as file:
        embedding_metadata=json.load(file)

    # 检查生成候选所需的 Embedding 元数据
    required_metadata=[
        "model_name",
        "model_revision",
        "topic_count",
        "content_count",
        "max_seq_length",
        "normalize_embeddings",
        "topic_prefix",
        "content_prefix",
        "dimension"
    ]
    missing_metadata=[
        key for key in required_metadata
        if key not in embedding_metadata
    ]
    if missing_metadata:
        raise ValueError(
            f"Embedding 元数据缺少必要字段：{missing_metadata}"
        )

    # 检查 ID 数量是否与 Embedding 数据一致
    if embedding_metadata["topic_count"]!=len(topic_ids):
        raise ValueError("Topic ID 数量与 Embedding 元数据不一致。")

    if embedding_metadata["content_count"]!=len(content_ids):
        raise ValueError("Content ID 数量与 Embedding 元数据不一致。")

    # 检查候选数据
    topk_indices,topk_scores=_validate_candidate_data(
        topic_ids,
        content_ids,
        topk_indices,
        topk_scores
    )

    # 根据 Embedding 模型目录创建对应的候选结果目录
    output_dir=(
        embedding_dir.parent.parent
        / "candidates"
        / embedding_dir.name
    )
    output_dir.mkdir(parents=True,exist_ok=True)

    # 保存 Topic、Content ID 和 Top-K 结果
    np.savez_compressed(
        output_dir/"candidates.npz",
        topic_ids=np.asarray(topic_ids,dtype=np.str_),
        content_ids=np.asarray(content_ids,dtype=np.str_),
        topk_indices=topk_indices,
        topk_scores=topk_scores
    )

    # 记录候选结果信息
    metadata={
        "model_name":embedding_metadata["model_name"],
        "model_revision":embedding_metadata["model_revision"],
        "max_seq_length":embedding_metadata["max_seq_length"],
        "normalize_embeddings":embedding_metadata["normalize_embeddings"],
        "topic_prefix":embedding_metadata["topic_prefix"],
        "content_prefix":embedding_metadata["content_prefix"],
        "dimension":embedding_metadata["dimension"],
        "topic_count":len(topic_ids),
        "content_count":len(content_ids),
        "top_k":topk_indices.shape[1],
        "index_dtype":"int32",
        "score_dtype":"float32"
    }

    # 保存元数据
    with (output_dir/"metadata.json").open("w",encoding="utf-8") as file:
        json.dump(metadata,file,ensure_ascii=False,indent=4)

    return output_dir


# 读取 Top-K 候选结果
def load_candidates(
    candidate_dir: str | Path
)->dict:

    candidate_dir=Path(candidate_dir)

    # 检查候选结果目录
    if not candidate_dir.is_dir():
        raise FileNotFoundError(
            f"找不到候选结果目录：{candidate_dir}"
        )

    # 读取元数据
    metadata_path=candidate_dir/"metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"找不到候选结果元数据：{metadata_path}"
        )

    with metadata_path.open("r",encoding="utf-8") as file:
        metadata=json.load(file)

    # 读取候选结果矩阵
    candidates_path=candidate_dir/"candidates.npz"
    if not candidates_path.is_file():
        raise FileNotFoundError(
            f"找不到候选结果文件：{candidates_path}"
        )

    with np.load(candidates_path,allow_pickle=False) as data:
        topic_ids=data["topic_ids"].tolist()
        content_ids=data["content_ids"].tolist()
        topk_indices=data["topk_indices"]
        topk_scores=data["topk_scores"]

    # 检查候选数据
    topk_indices,topk_scores=_validate_candidate_data(
        topic_ids,
        content_ids,
        topk_indices,
        topk_scores
    )

    # 检查元数据中的数量
    if metadata["topic_count"]!=len(topic_ids):
        raise ValueError("元数据中的 Topic 数量不一致。")

    if metadata["content_count"]!=len(content_ids):
        raise ValueError("元数据中的 Content 数量不一致。")

    if metadata["top_k"]!=topk_indices.shape[1]:
        raise ValueError("元数据中的 Top-K 数量不一致。")

    return {
        "topic_ids":topic_ids,
        "content_ids":content_ids,
        "topk_indices":topk_indices,
        "topk_scores":topk_scores,
        "metadata":metadata
    }
