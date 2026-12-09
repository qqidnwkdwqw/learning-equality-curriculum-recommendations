# 评估 Top-K 候选结果的召回效果

import numpy as np

# 检查 ID 列表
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

# 检查评估所需的数据
def _validate_evaluation_data(
    topic_ids: list[str],                       # 所有 Topic 的 ID 列表（与候选矩阵的行一一对应）
    content_ids: list[str],                     # 所有 Content 的 ID 列表（用于把索引还原成真实 ID）
    topk_indices: np.ndarray,                   # Top-K 候选的索引矩阵（二维数组，形状为 topic数 × K）
    topic_to_content_ids: dict[str, list[str]], # 标准答案字典（Topic ID 对应的正确 Content ID 列表）
    test_topic_ids: list[str],                  # 当前评估用的测试集 Topic ID 列表
    k_values: tuple[int,...] | list[int]        # 需要计算指标的 K 值集合（如 (10, 50)）
)->np.ndarray:

    # 检查 ID
    _validate_ids(topic_ids,"Topic")
    _validate_ids(content_ids,"Content")
    _validate_ids(test_topic_ids,"测试集 Topic")

    # 检查候选索引矩阵
    topk_indices=np.asarray(topk_indices)

    if topk_indices.ndim!=2:
        raise ValueError("候选索引必须是二维数组。")

    if topk_indices.shape[0]!=len(topic_ids):
        raise ValueError("Topic ID 数量与候选矩阵行数不一致。")

    if topk_indices.shape[1]==0:
        raise ValueError("候选矩阵不能为空。")

    # 检查索引类型
    if not np.issubdtype(topk_indices.dtype,np.integer):
        raise ValueError("候选索引必须是整数。")

    # 检查 Content 索引范围
    if np.any(topk_indices<0) or np.any(topk_indices>=len(content_ids)):
        raise ValueError("候选索引超出 Content ID 范围。")

    # 检查每条 Topic 的候选索引是否重复
    if any(len(set(row.tolist()))!=len(row) for row in topk_indices):
        raise ValueError("候选索引存在重复值。")

    # 检查测试集 Topic 是否存在于候选结果中
    topic_id_set=set(topic_ids)
    missing_topics=set(test_topic_ids)-topic_id_set

    if missing_topics:
        raise ValueError(
            f"测试集 Topic 不存在于候选结果中：{sorted(missing_topics)[:5]}"
        )

    # 检查真实关联标签
    content_id_set=set(content_ids)

    for topic_id in test_topic_ids:
        if topic_id not in topic_to_content_ids:
            raise ValueError(
                f"测试集 Topic {topic_id} 缺少真实关联标签。"
            )

        relevant_ids=topic_to_content_ids[topic_id]

        if not relevant_ids:
            raise ValueError(
                f"测试集 Topic {topic_id} 没有真实关联 Content。"
            )

        if len(relevant_ids)!=len(set(relevant_ids)):
            raise ValueError(
                f"测试集 Topic {topic_id} 存在重复关联 Content。"
            )

        unknown_ids=set(relevant_ids)-content_id_set

        if unknown_ids:
            raise ValueError(
                f"Topic {topic_id} 引用了不存在的 Content："
                f"{sorted(unknown_ids)[:5]}"
            )

    # 检查 K 值
    if not isinstance(k_values,(tuple,list)) or not k_values:
        raise ValueError("k_values 不能为空。")

    if any(type(k) is not int or k<=0 for k in k_values):
        raise ValueError("K 必须是正整数。")

    if len(k_values)!=len(set(k_values)):
        raise ValueError("K 值不能重复。")

    if max(k_values)>topk_indices.shape[1]:
        raise ValueError("K 不能超过候选数量。")

    return topk_indices


# 计算 Precision、Recall、F2、MRR 和 nDCG
def evaluate_retrieval(
    topic_ids: list[str],
    content_ids: list[str],
    topk_indices: np.ndarray,
    topic_to_content_ids: dict[str,list[str]],
    test_topic_ids: list[str],
    k_values: tuple[int,...] | list[int]=(5,10,20,50,100,300)
)->dict:
    # 检查输入数据
    topk_indices=_validate_evaluation_data(
        topic_ids,
        content_ids,
        topk_indices,
        topic_to_content_ids,
        test_topic_ids,
        k_values
    )
    # 建立 Topic ID -> topic行号 的映射（方便后面传入topic行索引）
    topic_index={topic_id:index for index,topic_id in enumerate(topic_ids)}

    # 将 Content ID 转换为 NumPy 数组，方便根据索引获取 ID
    content_ids_array =np.asarray(content_ids,dtype=np.str_)   

    # 初始化指标统计字典
    metric_totals={}
    for k in k_values:
        for metric in ["f2","precision","recall","mrr","ndcg"]:
            metric_totals[f"{metric}@{k}"]=0.0

    # 逐个计算测试集 Topic 的评估指标
    for topic_id in test_topic_ids:
        row_index=topic_index[topic_id]  # 该条测试样本topic在topic_ids中的行号
        candidate_indices=topk_indices[row_index]  #  该topic 的 Top-K 个候选 Content 的索引列表（已排序）
        candidate_ids=content_ids_array[candidate_indices]  # 根据索引获取所有候选 Content ID表
        # 获取当前 Topic 的真实关联 Content（标签）
        relevant_ids=set(topic_to_content_ids[topic_id])
        # 记录所有正确候选的排名（即：candidate_ids中出现在真实标签relevant_ids中的content_id）
        relevant_ranks=[
            rank
            for rank,content_id in enumerate(candidate_ids,start=1)
            if content_id in relevant_ids
        ]
        # 计算不同 K 下的指标，并将结果加到的对应总和
        for k in k_values:
            # 获取前 K 个候选中正确结果的数量
            hit_count=sum(
                rank<=k  # 排名小于等于k的位True
                for rank in relevant_ranks  # bool值求和：True位1，False为0
            )
            fp=k-hit_count  # 不相关却被召回
            fn=len(relevant_ids)-hit_count  # 相关但没被召回

            # Precision@K
            precision=hit_count/k
    
            # Recall@K
            recall=hit_count/len(relevant_ids)

            # F2@K
            denominator=5*hit_count+4*fn+fp
            f2=5*hit_count/denominator

            # MRR@K
            if relevant_ranks and relevant_ranks[0]<=k:
                mrr=1.0/relevant_ranks[0]
            else:
                mrr=0.0

            # DCG@K
            dcg=sum(
                1.0/np.log2(rank+1)
                for rank in relevant_ranks
                if rank<=k
            )

            # 理想情况下前 K 个位置能够放入的正确结果数量
            ideal_count=min(len(relevant_ids),k)

            # IDCG@K
            idcg=sum(
                1.0/np.log2(rank+1)
                for rank in range(1,ideal_count+1)
            )

            # nDCG@K
            ndcg=dcg/idcg

            # 累加当前 Topic 的指标
            metric_totals[f"f2@{k}"]+=f2
            metric_totals[f"precision@{k}"]+=precision
            metric_totals[f"recall@{k}"]+=recall
            metric_totals[f"mrr@{k}"]+=mrr
            metric_totals[f"ndcg@{k}"]+=ndcg

    # 测试集所有样本算出的指标求平均值
    topic_count=len(test_topic_ids)
    metrics={
        name:value/topic_count
        for name,value in metric_totals.items()
    }

    return {
        "topic_count":topic_count,   # 指标名称
        "metrics":metrics  # 指标数值
    }

    
