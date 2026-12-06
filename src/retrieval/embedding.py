# 加载 Embedding 模型，并将 Topic 和 Content 文本转换为向量

import numpy as np
from sentence_transformers import SentenceTransformer
from src.retrieval.embedding_config import EmbeddingConfig

# 加载embedding模型
def load_embedding_model(
    config: EmbeddingConfig  # 调用load_embedding_config
)->SentenceTransformer:
    # config 必须是 EmbeddingConfig 对象
    if not isinstance(config,EmbeddingConfig):
        raise ValueError("必须传入有效的 EmbeddingConfig 对象。")
    
    # 根据配置加载指定模型和版本
    model= SentenceTransformer(
        config.model.name,
        revision =config.model.revision,
        device =config.model.device
    )

    # 检查配置的最大输入长度是否超过模型限制
    model_limit=model.max_seq_length
    if (
        model_limit is not None
        and model_limit < config.model.max_seq_length
    ):
        raise ValueError(
            f"配置的最大输入长度为 {config.model.max_seq_length}，"
            f"超过模型{config.model.name}限制 {model_limit}。"
        )
    # 没超过token限制的情况下修改模型最大输入长度
    model.max_seq_length=config.model.max_seq_length
    return model    

# 批量将文本转换为向量(返回eembedding矩阵)
def encode_texts(
    texts: list[str],  # 所有拼接后的样本构成的字符串列表
    model: SentenceTransformer,
    config: EmbeddingConfig
)->np.ndarray:
    # 检查输入格式
    if not isinstance(texts,list):
        raise ValueError("texts 必须是列表。")    

    # 检查文本是否为空或格式错误
    for index,text in enumerate(texts):
        if not isinstance(text,str) or not text.strip():
            raise ValueError(
                f"第 {index+1} 条文本为空或格式错误。"
            )
    # 空文本列表直接返回固定格式（0行dimension列）的空矩阵
    if not texts:
        dimension=model.get_embedding_dimension()    # 获取模型默认向量维度（e5-small默认的384）
        # 校验模型维度
        if dimension is None or dimension<=0:
            raise ValueError("无法获取有效的向量维度。")
        # 返回0行dimension列的空矩阵
        return np.empty(   
            (0,dimension),  
            dtype=np.float32
        )
    # 批量编码
    embeddings=model.encode(
        texts,                                          # 待编码的文本列表
        batch_size=config.encoding.batch_size,          # 每批处理的文本数
        show_progress_bar=config.encoding.show_progress_bar, # 是否显示进度条
        convert_to_numpy=True,                          # 转为 Numpy 数组
        normalize_embeddings=config.encoding.normalize_embeddings # 是否 L2 归一化
    )
    # 精度 float32
    embeddings=np.asarray(embeddings,dtype=np.float32)

    # 检查向量维度
    if embeddings.ndim!=2:
        raise ValueError("模型返回的向量必须是二维数组。")
    # 检查文本数量和向量数量是否一致
    if embeddings.shape[0]!=len(texts):
        raise ValueError("文本数量与向量数量不一致。")
    # 检查向量维度是否有效
    if embeddings.shape[1]==0:
        raise ValueError("模型返回的向量维度为零。")
    # 检查向量中是否存在非法数值
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding 中存在非法数值。")

    return embeddings


# 将样本 ID 和样本拼凑后的文本对应
def _embed_text_dict(
    texts_by_id: dict[str,str],
    model: SentenceTransformer,
    prefix: str,  # e5模型规定的前缀，也要加入embedding（query和passage字段）
    config: EmbeddingConfig
)->tuple[list[str],np.ndarray]:
    # 检查输入格式
    if not isinstance(texts_by_id,dict):
        raise ValueError("输入必须是 ID 到文本的字典。")

    ids=[]  
    texts=[]

    for sample_id,text in texts_by_id.items():        # 检查样本 ID
        if not isinstance(sample_id,str) or not sample_id.strip():
            raise ValueError("样本 ID 必须是非空字符串。")

        # 检查文本
        if not isinstance(text,str) or not text.strip():
            raise ValueError(
                f"ID {sample_id} 对应的文本为空或格式错误。"
            )

        ids.append(sample_id)
        texts.append(prefix+text.strip())  # 前缀也要加进入embedding

    embeddings=encode_texts(
        texts=texts,
        model=model,
        config=config
    )

    return ids,embeddings
    
# 构建 Topic Embedding
def embed_topic_texts(
    topic_texts: dict[str,str],
    model: SentenceTransformer,
    config: EmbeddingConfig
)->tuple[list[str],np.ndarray]:

    return _embed_text_dict(
        texts_by_id=topic_texts,
        model=model,
        prefix=config.encoding.topic_prefix,
        config=config
    )

# 构建 Content Embedding
def embed_content_texts(
    content_texts: dict[str,str],
    model: SentenceTransformer,
    config: EmbeddingConfig
)->tuple[list[str],np.ndarray]:

    return _embed_text_dict(
        texts_by_id=content_texts,
        model=model,
        prefix=config.encoding.content_prefix,
        config=config
    )
