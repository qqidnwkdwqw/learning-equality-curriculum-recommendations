# 召回对照使用独立候选矩阵，-1 表示没有候选。
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from src.retrieval.similarity import compute_topk_similarities
from src.retrieval.threshold_experiments import metrics


@dataclass
class Ranking:
    indices: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls, rows, depth):
        return cls(np.full((rows, depth), -1, dtype=np.int32),
                   np.full((rows, depth), -np.inf, dtype=np.float32))


def same_language_dense(queries, contents, topic_languages, content_languages, depth):
    ranking = Ranking.empty(len(queries), depth)
    for language in np.unique(topic_languages):
        rows = np.flatnonzero(topic_languages == language)
        columns = np.flatnonzero(content_languages == language)
        if not len(columns):
            continue
        width = min(depth, len(columns))
        indices, scores = compute_topk_similarities(
            queries[rows], contents[columns], top_k=width, batch_size=128
        )
        ranking.indices[rows, :width] = columns[indices]
        ranking.scores[rows, :width] = scores
    return ranking


def hierarchy_vectors(vectors, row_by_id, parent_by_id, topic_ids):
    # 混合近两级祖先向量，缺失父节点和循环均停止遍历。
    result = vectors[[row_by_id[topic_id] for topic_id in topic_ids]].copy()
    for row, topic_id in enumerate(topic_ids):
        seen = {topic_id}
        current = topic_id
        for weight in (0.25, 0.125):
            parent = parent_by_id.get(current)
            if parent in seen or parent not in row_by_id:
                break
            result[row] += weight * vectors[row_by_id[parent]]
            seen.add(parent)
            current = parent
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    return np.divide(result, norms, out=result, where=norms > 0)


_WORDS = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+|[^\W_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def title_terms(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    terms = []
    # 西文按词，东亚无空格文本补充字和相邻字。
    for word in _WORDS.findall(text):
        if _CJK.search(word):
            terms.extend(word)
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.append(word)
    return terms


def title_bm25(queries, titles, topic_languages, content_languages, depth):
    # 倒排索引按语言构建，相同分数按全局 Content 行号排序。
    ranking = Ranking.empty(len(queries), depth)
    for language in np.unique(topic_languages):
        rows = np.flatnonzero(topic_languages == language)
        columns = np.flatnonzero(content_languages == language)
        corpus = [titles[i] for i in columns]
        if not any(title_terms(title) for title in corpus):
            continue
        vectorizer = CountVectorizer(analyzer=title_terms, dtype=np.float32)
        docs = vectorizer.fit_transform(corpus).tocsr()
        sizes = np.asarray(docs.sum(axis=1)).ravel()
        freq = np.bincount(docs.indices, minlength=docs.shape[1])
        idf = np.log1p((len(columns) - freq + 0.5) / (freq + 0.5))
        norm = 1.2 * (0.25 + 0.75 * sizes / sizes.mean())
        docs.data *= 2.2 * idf[docs.indices] / (
            docs.data + np.repeat(norm, np.diff(docs.indptr))
        )
        postings = docs.T.tocsr()
        query_vectors = vectorizer.transform([queries[i] for i in rows])
        query_vectors.data.fill(1.0)
        for start in range(0, len(rows), 128):
            batch = (query_vectors[start:start + 128] @ postings).tocsr()
            for offset, row in enumerate(rows[start:start + 128]):
                begin, end = batch.indptr[offset:offset + 2]
                indices = columns[batch.indices[begin:end]]
                scores = batch.data[begin:end]
                order = np.lexsort((indices, -scores))[:depth]
                ranking.indices[row, :len(order)] = indices[order]
                ranking.scores[row, :len(order)] = scores[order]
    return ranking


def reciprocal_rank_fusion(dense, sparse, sparse_weight, depth, offset=60):
    result = Ranking.empty(len(dense.indices), depth)
    ranks = 1 / (offset + np.arange(1, max(dense.indices.shape[1], sparse.indices.shape[1]) + 1))
    for row, (dense_ids, sparse_ids) in enumerate(zip(dense.indices, sparse.indices)):
        left = dense_ids >= 0
        right = sparse_ids >= 0
        ids, inverse = np.unique(np.r_[dense_ids[left], sparse_ids[right]], return_inverse=True)
        scores = np.bincount(
            inverse, weights=np.r_[ranks[:len(left)][left], sparse_weight * ranks[:len(right)][right]]
        )
        order = np.lexsort((ids, -scores))[:depth]
        result.indices[row, :len(order)] = ids[order]
        result.scores[row, :len(order)] = scores[order]
    return result


def title_overlap(topic_terms, content_terms, indices):
    # 只评估召回到的标题，集合相交支持多语言。
    features = np.zeros(indices.shape, dtype=np.float32)
    for row, (query, candidates) in enumerate(zip(topic_terms, indices)):
        if query:
            features[row] = [
                len(query & content_terms[cid]) / len(query | content_terms[cid])
                if cid >= 0 else 0.0 for cid in candidates
            ]
    return features


def rerank(ranking, scores):
    scores = np.where(ranking.indices >= 0, scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    return Ranking(np.take_along_axis(ranking.indices, order, axis=1),
                   np.take_along_axis(scores, order, axis=1))


def relevant_indices(labels, topic_ids, content_ids):
    rows = {cid: i for i, cid in enumerate(content_ids)}
    return [set(rows[cid] for cid in labels[tid]) for tid in topic_ids]


def candidate_hits(indices, relevant):
    hits = np.zeros(indices.shape, dtype=bool)
    for row, (candidates, truth) in enumerate(zip(indices, relevant)):
        # 标签通常很少，比较只遍历真实关联。
        for cid in truth:
            hits[row] |= candidates == cid
    return hits


_FIXED_K = (*range(1, 31), 40, 50, 75, 100, 200, 300)


def evaluate_ranking(ranking, relevant, dev_count):
    # 前 dev_count 行为 Development，其余为 Validation。
    hits = candidate_hits(ranking.indices, relevant)
    prefix = np.zeros((len(hits), hits.shape[1] + 1), dtype=np.int32)
    np.cumsum(hits, axis=1, dtype=np.int32, out=prefix[:, 1:])
    available = (ranking.indices >= 0).sum(axis=1)
    truth_sizes = np.array([len(row) for row in relevant])
    dev = slice(0, dev_count)
    val = slice(dev_count, None)

    def score(part, counts):
        return metrics((ranking.scores[part], prefix[part], truth_sizes[part]), counts)

    def counts(part, method, parameter):
        if method == "fixed":
            return np.minimum(available[part], parameter)
        scores = ranking.scores[part]
        return np.minimum(available[part], (scores >= scores[:, :1] - parameter).sum(axis=1))

    # 最大预测数由池宽限制；固定 K 和相对分差仅在 Development 搜索。
    grid = [("fixed", k) for k in _FIXED_K if k <= hits.shape[1]]
    gaps = np.subtract(
        ranking.scores[dev, :1], ranking.scores[dev],
        out=np.zeros_like(ranking.scores[dev]), where=ranking.indices[dev] >= 0
    )
    if available[dev].any():
        grid.extend(("relative", float(delta)) for delta in np.unique(
            np.quantile(gaps[ranking.indices[dev] >= 0], np.linspace(0, 1, 101))
        ))
    best_key = (-1.0, 0.0)
    for method, parameter in grid:
        development = score(dev, counts(dev, method, parameter))
        key = (development["mean_f2"], -development["mean_predicted_count"])
        if key > best_key:
            best_key = key
            best = (method, parameter, development)
    method, parameter, development = best
    return {
        "selection": {"method": method, "parameter": parameter},
        "development": development,
        "validation": score(val, counts(val, method, parameter)),
        "validation_fixed_top5": score(val, np.minimum(available[val], 5)),
        "development_pool_recall": score(dev, available[dev])["recall"],
        "validation_pool_recall": score(val, available[val])["recall"],
        "pool_size": hits.shape[1],
    }
