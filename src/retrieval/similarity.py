# 读取传入的两个向量矩阵，分批计算相似度，为每条 Topic 返回最相似的 Content 索引和分数
# 返回两个矩阵：topic -> top_k的content索引 ; topic -> top_k的相似度分数

import numpy as np

def compute_topk_similarities(
    topic_embeddings: np.ndarray,
    content_embeddings: np.ndarray,
    top_k: int = 300,
    batch_size: int = 64    
)->tuple[np.ndarray,np.ndarray]:
    topic_embeddings=np.asarray(topic_embeddings,dtype=np.float32)
    content_embeddings=np.asarray(content_embeddings,dtype=np.float32)

    # 检查向量矩阵
    if topic_embeddings.ndim!=2 or content_embeddings.ndim!=2:
        raise ValueError("Embedding 必须是二维数组。")
    if topic_embeddings.shape[0]==0 or content_embeddings.shape[0]==0:
        raise ValueError("Embedding 矩阵不能为空。")
    if topic_embeddings.shape[1]!=content_embeddings.shape[1]:
        raise ValueError("Topic 和 Content 的向量维度不一致。")
    if not np.isfinite(topic_embeddings).all():
        raise ValueError("Topic Embedding 存在非法数值。")
    if not np.isfinite(content_embeddings).all():
        raise ValueError("Content Embedding 存在非法数值。")

    # 检查 Top-K 和批处理大小
    if type(top_k) is not int or top_k<=0:
        raise ValueError("top_k 必须是正整数。")
    if top_k>content_embeddings.shape[0]:
        raise ValueError("top_k 不能超过 Content 数量。")
    if type(batch_size) is not int or batch_size<=0:
        raise ValueError("batch_size 必须是正整数。")

    topic_count=topic_embeddings.shape[0]
    content_count=content_embeddings.shape[0]

    # 创建矩阵：topic -> top_k的content索引
    topk_indices=np.empty(
        (topic_count,top_k),
        dtype=np.int32
    )

    # 创建矩阵：topic -> top_k的相似度分数
    topk_scores=np.empty(
        (topic_count,top_k),
        dtype=np.float32
    )

    # 按batch_size遍历topic，计算Topic 与全部 Content 的相似度
    for start in range(0,topic_count,batch_size):
        # 该轮结束位置
        end=min(start+batch_size,topic_count)

        # 切片划定范围
        topic_batch=topic_embeddings[start:end]

        # 矩阵乘法计算当前批次与全部 Content 的相似度，得到similarity矩阵
        similarity=topic_batch @ content_embeddings.T

        # 获取每条 Topic 相似度最高的 Top-K 索引
        indices=np.argpartition(  # np.argpartition返回的是索引
            similarity,
            kth=content_count-top_k,  # 将kth个较小数放到左边，右边则是top_k个最大数（内部无序）
            axis=1
        )[:,-top_k:]  # 二维数组的切片，每行获取后top_k个数

        # 获取对应的相似度分数
        # scores和indices大小一致（在similarity中按照indices的标记的索引取出相应值）
        scores=np.take_along_axis(
            similarity,  # 原矩阵
            indices,  # 索引标记
            axis=1
        )

        # 得到的投票top_k分数内部排序（降序），获得对应索引
        order=np.argsort(scores,axis=1)[:,::-1]

        indices=np.take_along_axis(indices,order,axis=1)
        scores=np.take_along_axis(scores,order,axis=1)

        topk_indices[start:end]=indices  # 每一行（每个 Topic）得分最高的前 K 个 Content 的索引（行号），并且它们已经按照相似度分数从高到低排好序了。
        topk_scores[start:end]=scores

    return topk_indices,topk_scores

