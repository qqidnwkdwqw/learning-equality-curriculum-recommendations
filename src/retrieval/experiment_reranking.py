# 监督重排用 Development 的按频道交叉拟合选择截断。
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from src.retrieval.retrieval_experiments import Ranking, candidate_hits, rerank, title_overlap


def _source_rank(pool, source):
    feature = np.zeros(pool.shape, dtype=np.float32)
    for row, (items, original) in enumerate(zip(pool, source.indices)):
        ranks = {cid: 1 / (rank + 1) for rank, cid in enumerate(original) if cid >= 0}
        feature[row] = [ranks.get(cid, 0.0) for cid in items]
    return feature


def pair_features(pool, dense, sparse, queries, contents, topics, titles, parents):
    ids = pool.indices
    cosine = np.zeros(ids.shape, dtype=np.float32)
    for start in range(0, len(ids), 256):
        part = slice(start, start + 256)
        cosine[part] = np.einsum("ik,ijk->ij", queries[part], contents[np.maximum(ids[part], 0)])
    columns = (
        cosine,
        cosine - cosine[:, :1],
        _source_rank(ids, dense),
        _source_rank(ids, sparse),
        title_overlap(topics, titles, ids),
        title_overlap(parents, titles, ids),
        np.broadcast_to(1 / np.arange(1, ids.shape[1] + 1), ids.shape),
    )
    return np.stack(columns, axis=-1, dtype=np.float32)


def cross_fitted_ranking(pool, features, dev_relevant, groups):
    n_dev = len(dev_relevant)
    hits = candidate_hits(pool.indices[:n_dev], dev_relevant)
    valid = pool.indices >= 0
    predictions = np.full(valid.shape, -np.inf, dtype=np.float32)
    splitter = GroupKFold(n_splits=2)

    def predict(train, target):
        train_mask = valid[train]
        labels = hits[train][train_mask]
        model = HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=80, max_leaf_nodes=15,
            early_stopping=False, random_state=42
        )
        model.fit(features[train][train_mask], labels)
        target_mask = valid[target]
        if target_mask.any():
            scores = np.full(target_mask.shape, -np.inf, dtype=np.float32)
            scores[target_mask] = model.predict_proba(features[target][target_mask])[:, 1]
            predictions[target] = scores

    for train, tune in splitter.split(groups, groups=groups):
        predict(train, tune)
    predict(slice(0, n_dev), slice(n_dev, None))
    return rerank(Ranking(pool.indices, pool.scores), predictions)
