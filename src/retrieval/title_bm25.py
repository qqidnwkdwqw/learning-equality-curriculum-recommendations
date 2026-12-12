# 同语言标题 BM25 召回。
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


@dataclass
class Ranking:
    indices: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls, rows: int, depth: int):
        return cls(
            np.full((rows, depth), -1, dtype=np.int32),
            np.full((rows, depth), -np.inf, dtype=np.float32)
        )


_WORDS = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+|[^\W_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def title_terms(value: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    terms = []

    # 西文按词，东亚无空格文本补充字和相邻字。
    for word in _WORDS.findall(text):
        if _CJK.search(word):
            terms.extend(word)
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.append(word)

    return terms


def title_bm25(
    queries,
    titles,
    topic_languages,
    content_languages,
    depth: int
) -> Ranking:
    # 按语言构建倒排索引，结果索引始终指向全局 Content 行。
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth 必须是正整数。")

    topic_languages = np.asarray(topic_languages, dtype=str)
    content_languages = np.asarray(content_languages, dtype=str)

    if len(queries) != len(topic_languages):
        raise ValueError("Topic 文本数量与语言数量不一致。")
    if len(titles) != len(content_languages):
        raise ValueError("Content 标题数量与语言数量不一致。")

    ranking = Ranking.empty(len(queries), depth)

    for language in np.unique(topic_languages):
        rows = np.flatnonzero(topic_languages == language)
        columns = np.flatnonzero(content_languages == language)
        if not len(columns):
            continue

        corpus = [titles[i] for i in columns]
        if not any(title_terms(title) for title in corpus):
            continue

        vectorizer = CountVectorizer(analyzer=title_terms, dtype=np.float32)
        docs = vectorizer.fit_transform(corpus).tocsr()
        sizes = np.asarray(docs.sum(axis=1)).ravel()
        average_size = float(sizes.mean())
        if average_size <= 0:
            continue

        # BM25：k1=1.2、b=0.75，查询词频按二值处理。
        frequency = np.bincount(docs.indices, minlength=docs.shape[1])
        idf = np.log1p(
            (len(columns) - frequency + 0.5) / (frequency + 0.5)
        )
        norm = 1.2 * (0.25 + 0.75 * sizes / average_size)
        docs.data *= 2.2 * idf[docs.indices] / (
            docs.data + np.repeat(norm, np.diff(docs.indptr))
        )
        postings = docs.T.tocsr()

        query_vectors = vectorizer.transform([queries[i] for i in rows])
        query_vectors.data.fill(1.0)

        for start in range(0, len(rows), 128):
            batch = (
                query_vectors[start:start + 128] @ postings
            ).tocsr()

            for offset, row in enumerate(rows[start:start + 128]):
                begin, end = batch.indptr[offset:offset + 2]
                indices = columns[batch.indices[begin:end]]
                scores = batch.data[begin:end]
                order = np.lexsort((indices, -scores))[:depth]

                ranking.indices[row, :len(order)] = indices[order]
                ranking.scores[row, :len(order)] = scores[order]

    # 无标题词项命中时，回退到同语言首个 Content。
    # 若该语言没有 Content，则回退到全局首个 Content。
    for row in np.flatnonzero(ranking.indices[:, 0] < 0):
        language_columns = np.flatnonzero(
            content_languages == topic_languages[row]
        )
        fallback_columns = (
            language_columns
            if len(language_columns)
            else np.arange(len(titles))
        )
        if len(fallback_columns):
            ranking.indices[row, 0] = fallback_columns[0]
            ranking.scores[row, 0] = 0.0

    return ranking
