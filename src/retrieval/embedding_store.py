# 保存和读取 Embedding 向量

import json
from pathlib import Path
import numpy as np
from src.retrieval.embedding_config import EmbeddingConfig

# 保存embedding矩阵
def save_embeddings(
    topic_ids: list[str],
    topic_embeddings: np.ndarray,
    content_ids: list[str],
    content_embeddings: np.ndarray,
    config: EmbeddingConfig
)->Path:
    # 检查配置对象
    if not isinstance(config,EmbeddingConfig):
        raise ValueError("必须传入有效的 EmbeddingConfig 对象。")

    # 用模型名称和版本来标识embedding矩阵存储路径
    model_name=config.model.name
    model_revision=config.model.revision.replace("/","--")
    model_dir=f"{model_name.replace('/','--')}--{model_revision}"

    # 检查 ID 数量和重复情况
    for ids,name in [
        (topic_ids,"Topic"),
        (content_ids,"Content")
    ]:
        if any(not isinstance(sample_id,str) or not sample_id.strip() for sample_id in ids):
            raise ValueError(f"{name} 存在非法 ID。")
        if len(ids)!=len(set(ids)):
            raise ValueError(f"{name} 存在重复 ID。")
    
    # 处理 topic_embeddings 和 content_embeddings 两个矩阵
    
    # 转换为 NumPy 数组（防御）
    topic_embeddings=np.asarray(topic_embeddings)
    content_embeddings=np.asarray(content_embeddings)
    # 检查向量矩阵
    for ids,embeddings,name in [
        (topic_ids,topic_embeddings,"Topic"),
        (content_ids,content_embeddings,"Content")
    ]:
        if embeddings.ndim!=2:
            raise ValueError(f"{name} Embedding 必须是二维数组。")
        if embeddings.shape[0]!=len(ids):
            raise ValueError(f"{name} ID 数量与向量数量不一致。")
        if embeddings.shape[1]==0:
            raise ValueError(f"{name} Embedding 向量维度不能为零。")
        if not np.isfinite(embeddings).all():
            raise ValueError(f"{name} Embedding 存在非法数值。")

    # Topic 和 Content 必须具有相同的向量维度（后面要做内积，维度必须一致）
    if topic_embeddings.shape[1]!=content_embeddings.shape[1]:
        raise ValueError("Topic 和 Content 的向量维度不一致。")

    # 统一使用 float32 保存
    topic_embeddings=topic_embeddings.astype(np.float32)
    content_embeddings=content_embeddings.astype(np.float32)

    # 创建存储文件目录（data/processed/embeddings/model_dir）
    output_dir=(
        Path(config.storage.output_dir)  # 语法上拼接路径的时候：第一个是Path，后面可以是str
        / "embeddings"
        / model_dir
    )
    output_dir.mkdir(parents=True,exist_ok=True)  # 创建


    # 存储topic和content的id列表(numpy一维数组形式)和对应embedding矩阵，存储为np的压缩格式.npz
    
    np.savez_compressed(
        output_dir/config.storage.topic_file,  # 存储路径
        ids=np.asarray(topic_ids,dtype=np.str_),
        embeddings=topic_embeddings
    )
    np.savez_compressed(
        output_dir/config.storage.content_file,  # 存储路径
        ids=np.asarray(content_ids,dtype=np.str_),
        embeddings=content_embeddings
    )

    # 记录模型和编码配置信息
    metadata={
        "model_name":config.model.name,
        "model_revision":config.model.revision,
        "device":config.model.device,
        "max_seq_length":config.model.max_seq_length,
        "batch_size":config.encoding.batch_size,
        "normalize_embeddings":config.encoding.normalize_embeddings,
        "topic_prefix":config.encoding.topic_prefix,
        "content_prefix":config.encoding.content_prefix,
        "dimension":topic_embeddings.shape[1],
        "dtype":"float32",
        "topic_count":len(topic_ids),
        "content_count":len(content_ids)
    }
    # 写入元数据，保存为json
    with (output_dir/"metadata.json").open("w",encoding="utf-8") as file:
        json.dump(metadata,file,ensure_ascii=False,indent=4)  # 将元数据(python字典)转为json，并写入文件

    return output_dir

# 从存储文件读取embedding矩阵
def load_embeddings(
    model_dir: str | Path,
    config: EmbeddingConfig
)->dict:
    # 检查配置对象
    if not isinstance(config,EmbeddingConfig):
        raise ValueError("必须传入有效的 EmbeddingConfig 对象。")

    model_dir=Path(model_dir)
    # 检查目录是否存在
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到 Embedding 目录：{model_dir}")

    # 读取embedding模型元数据
    metadata_path=model_dir/"metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到元数据文件：{metadata_path}")

    with metadata_path.open("r",encoding="utf-8") as file:
        metadata=json.load(file)  # json -> python字典

    # 检查模型名称和版本是否与当前配置一致
    if metadata["model_name"]!=config.model.name:
        raise ValueError("Embedding 模型名称与当前配置不一致。")
    if metadata["model_revision"]!=config.model.revision:
        raise ValueError("Embedding 模型版本与当前配置不一致。")

    # 检查会改变 Embedding 内容的编码配置，避免误用旧向量
    expected_settings={
        "max_seq_length":config.model.max_seq_length,
        "normalize_embeddings":config.encoding.normalize_embeddings,
        "topic_prefix":config.encoding.topic_prefix,
        "content_prefix":config.encoding.content_prefix
    }
    for key,expected_value in expected_settings.items():
        if metadata.get(key)!=expected_value:
            raise ValueError(
                f"Embedding 元数据中的 {key} 与当前配置不一致。"
            )

    # 读取 Topic 和 Content 的ids列表和embedding向量
    results={}
    file_map={
        "topic":config.storage.topic_file,
        "content":config.storage.content_file
    }
    for name in ["topic","content"]:
        file_path=model_dir/file_map[name]  # 压缩文件路径
        if not file_path.is_file() :
            raise FileNotFoundError(f"找不到向量文件：{file_path}")

        with np.load(file_path,allow_pickle=False) as data:
            ids=data["ids"].tolist()
            embeddings=data["embeddings"]

        # 检查 ID 和向量数量
        if embeddings.ndim!=2:
            raise ValueError(f"{name} Embedding 必须是二维数组。")
        if len(ids)!=embeddings.shape[0]:
            raise ValueError(f"{name} ID 数量与向量数量不一致。")
        if not np.isfinite(embeddings).all():
            raise ValueError(f"{name} Embedding 存在非法数值。")

        results[f"{name}_ids"]=ids
        results[f"{name}_embeddings"]=embeddings

    # 检查 Topic 和 Content 的向量维度
    if results["topic_embeddings"].shape[1]!=results["content_embeddings"].shape[1]:
        raise ValueError("Topic 和 Content 的向量维度不一致。")

    # 检查元数据中的向量维度和数量
    if metadata["dimension"]!=results["topic_embeddings"].shape[1]:
        raise ValueError("元数据中的向量维度不一致。")
    if metadata["topic_count"]!=len(results["topic_ids"]):
        raise ValueError("元数据中的 Topic 数量不一致。")
    if metadata["content_count"]!=len(results["content_ids"]):
        raise ValueError("元数据中的 Content 数量不一致。")

    results["metadata"]=metadata

    return results
