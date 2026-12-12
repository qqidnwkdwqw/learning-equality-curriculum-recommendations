# 多字段 BM25：字段独立建索引，再进行查询级分数归一化融合。
import math

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from src.retrieval.title_bm25 import Ranking, title_terms


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def field_bm25(
    queries,
    documents,
    topic_languages,
    content_languages,
    depth: int = 300,
    batch_size: int = 128,
) -> Ranking:
    """对单个 Topic 字段和单个 Content 字段执行同语言 BM25。

    返回的索引始终指向全局 Content 行。无命中时保留 -1，不在本函数中
    添加提交回退项，避免回退候选污染字段召回和候选池评估。
    """
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth 必须是正整数。")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size 必须是正整数。")

    queries = [_to_text(value) for value in queries]
    documents = [_to_text(value) for value in documents]
    topic_languages = np.asarray(topic_languages, dtype=str)
    content_languages = np.asarray(content_languages, dtype=str)

    if len(queries) != len(topic_languages):
        raise ValueError("Topic 文本数量与语言数量不一致。")
    if len(documents) != len(content_languages):
        raise ValueError("Content 文本数量与语言数量不一致。")

    ranking = Ranking.empty(len(queries), depth)

    for language in np.unique(topic_languages):
        rows = np.flatnonzero(topic_languages == language)
        columns = np.flatnonzero(content_languages == language)
        if not len(columns):
            continue

        corpus = [documents[index] for index in columns]
        if not any(title_terms(document) for document in corpus):
            continue

        vectorizer = CountVectorizer(analyzer=title_terms, dtype=np.float32)
        docs = vectorizer.fit_transform(corpus).tocsr()
        if docs.shape[1] == 0:
            continue

        document_lengths = np.asarray(docs.sum(axis=1)).ravel()
        average_length = float(document_lengths.mean())
        if average_length <= 0:
            continue

        # BM25 参数与现有标题检索保持一致。
        document_frequency = np.bincount(
            docs.indices,
            minlength=docs.shape[1],
        )
        inverse_document_frequency = np.log1p(
            (len(columns) - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        length_norm = 1.2 * (
            0.25 + 0.75 * document_lengths / average_length
        )
        docs.data *= (
            2.2 * inverse_document_frequency[docs.indices]
            / (docs.data + np.repeat(length_norm, np.diff(docs.indptr)))
        )

        # 转为倒排矩阵后释放文档矩阵，降低索引阶段的峰值内存。
        postings = docs.T.tocsr()
        del docs

        query_vectors = vectorizer.transform([queries[index] for index in rows])
        query_vectors.data.fill(1.0)

        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            batch_scores = (
                query_vectors[start:stop] @ postings
            ).tocsr()

            for offset, row in enumerate(rows[start:stop]):
                begin, end = batch_scores.indptr[offset:offset + 2]
                if begin == end:
                    continue

                local_indices = batch_scores.indices[begin:end]
                scores = batch_scores.data[begin:end]
                global_indices = columns[local_indices]
                order = np.lexsort((global_indices, -scores))[:depth]

                ranking.indices[row, :len(order)] = global_indices[order]
                ranking.scores[row, :len(order)] = scores[order]

        del postings, query_vectors

    return ranking


def fuse_field_rankings(
    rankings: dict[str, Ranking],
    weights: dict[str, float],
    depth: int = 300,
) -> Ranking:
    """按字段分别归一化每条 Topic 的 BM25 分数，再进行加权求和。

    不直接相加不同字段的原始 BM25 分数，避免字段长度和词频分布造成
    分数尺度不一致。每个字段的分数除以该 Topic 在该字段的最高分。
    """
    if not rankings:
        raise ValueError("至少需要一个字段检索结果。")
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth 必须是正整数。")
    if set(rankings) != set(weights):
        raise ValueError("rankings 和 weights 的字段名称必须完全一致。")

    row_count = None
    for name, ranking in rankings.items():
        if not isinstance(ranking, Ranking):
            raise ValueError(f"{name} 不是有效的 Ranking。")
        if (
            ranking.indices.ndim != 2
            or ranking.scores.shape != ranking.indices.shape
        ):
            raise ValueError(f"{name} 的候选索引和分数矩阵形状不一致。")
        if row_count is None:
            row_count = ranking.indices.shape[0]
        elif ranking.indices.shape[0] != row_count:
            raise ValueError("各字段的 Topic 数量必须一致。")

        weight = weights[name]
        if (
            not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"{name} 的融合权重必须是有限正数。")

    result = Ranking.empty(row_count or 0, depth)

    for row in range(row_count or 0):
        combined = {}

        for name, ranking in rankings.items():
            indices = ranking.indices[row]
            scores = ranking.scores[row]
            valid = (indices >= 0) & np.isfinite(scores)
            if not np.any(valid):
                continue

            valid_indices = indices[valid]
            valid_scores = scores[valid]
            maximum = float(valid_scores.max())
            if maximum <= 0:
                continue

            normalized_scores = valid_scores / maximum
            weight = float(weights[name])
            for content_index, score in zip(valid_indices, normalized_scores):
                key = int(content_index)
                combined[key] = combined.get(key, 0.0) + weight * float(score)

        if not combined:
            continue

        ordered = sorted(combined.items(), key=lambda item: (-item[1], item[0]))
        selected = ordered[:depth]
        result.indices[row, :len(selected)] = [item[0] for item in selected]
        result.scores[row, :len(selected)] = [item[1] for item in selected]

    return result


def apply_language_fallback(
    ranking: Ranking,
    topic_languages,
    content_languages,
) -> Ranking:
    """仅在融合后为无候选 Topic 添加提交格式要求的最低回退候选。"""
    topic_languages = np.asarray(topic_languages, dtype=str)
    content_languages = np.asarray(content_languages, dtype=str)

    if len(topic_languages) != ranking.indices.shape[0]:
        raise ValueError("Topic 语言数量与候选矩阵行数不一致。")

    result = Ranking(ranking.indices.copy(), ranking.scores.copy())
    if result.indices.shape[1] == 0:
        raise ValueError("候选矩阵深度必须大于 0。")

    for row in np.flatnonzero(result.indices[:, 0] < 0):
        same_language = np.flatnonzero(content_languages == topic_languages[row])
        fallback = same_language if len(same_language) else np.arange(len(content_languages))
        if len(fallback):
            result.indices[row, 0] = int(fallback[0])
            result.scores[row, 0] = 0.0

    return result
