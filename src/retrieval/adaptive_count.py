# 逐 Topic 预测数量：以候选前缀的真实 F2 最优长度作为训练目标。
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from src.retrieval.retrieval_experiments import candidate_hits
from src.retrieval.threshold_experiments import metrics


def count_features(ranking):
    valid = ranking.indices >= 0
    available = valid.sum(axis=1)
    scores = np.where(valid, ranking.scores, 0.0)
    columns = [available, scores[:, 0]]
    for k in (2, 3, 5, 10, 20, 50, 100):
        i = min(k, scores.shape[1]) - 1
        columns.extend([scores[:, i], scores[:, 0] - scores[:, i]])
    columns.append(scores.sum(axis=1) / np.maximum(available, 1))
    return np.column_stack(columns).astype(np.float32)


def adaptive_counts(ranking, truth, dev_count, groups):
    # 仅使用 Development 标签训练；按频道交叉拟合预测数量。
    hits = candidate_hits(ranking.indices, truth)
    prefix = np.zeros((len(hits), hits.shape[1] + 1), dtype=np.int32)
    np.cumsum(hits, axis=1, dtype=np.int32, out=prefix[:, 1:])
    relevant = np.array([len(t) for t in truth])
    available = (ranking.indices >= 0).sum(axis=1)
    k = np.arange(1, hits.shape[1] + 1)
    oracle = 5 * prefix[:dev_count, 1:] / (4 * relevant[:dev_count, None] + k)
    oracle[k[None, :] > available[:dev_count, None]] = -1
    targets = np.log1p(np.argmax(oracle, axis=1) + 1)
    features = count_features(ranking)
    predictions = np.zeros(len(hits))

    def fit_predict(train, test):
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                              early_stopping=False, random_state=42)
        model.fit(features[train], targets[train])
        predictions[test] = np.expm1(model.predict(features[test]))

    for train, test in GroupKFold(n_splits=2).split(groups, groups=groups):
        fit_predict(train, test)
    fit_predict(slice(0, dev_count), slice(dev_count, None))
    def score(part, scale):
        counts = np.minimum(available[part], np.maximum(1, np.rint(predictions[part] * scale))).astype(int)
        return metrics((ranking.scores[part], prefix[part], relevant[part]), counts)
    dev = slice(0, dev_count)
    val = slice(dev_count, None)
    scale = max((0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
                key=lambda s: score(dev, s)["mean_f2"])
    return {"selection": {"method": "learned_count", "parameter": scale},
            "development": score(dev, scale), "validation": score(val, scale),
            "development_pool_recall": metrics((ranking.scores[dev], prefix[dev], relevant[dev]), available[dev])["recall"],
            "validation_pool_recall": metrics((ranking.scores[val], prefix[val], relevant[val]), available[val])["recall"]}
