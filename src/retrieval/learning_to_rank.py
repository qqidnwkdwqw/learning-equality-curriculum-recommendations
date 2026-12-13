# 多路候选、来源特征与按 Topic 分组的 LambdaRank。
import numpy as np
from sklearn.model_selection import GroupKFold
from src.retrieval.title_bm25 import Ranking
from src.retrieval.retrieval_experiments import candidate_hits, rerank


def union_pool(sources, depth=500, offset=60):
    # 按 RRF 排序后保留候选并集的前 depth 项。
    result = Ranking.empty(len(next(iter(sources.values())).indices), depth)
    for row in range(len(result.indices)):
        scores = {}
        for source in sources.values():
            for rank, cid in enumerate(source.indices[row]):
                if cid >= 0:
                    scores[int(cid)] = scores.get(int(cid), 0.0) + 1 / (offset + rank + 1)
        ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:depth]
        result.indices[row, :len(ordered)] = [x[0] for x in ordered]
        result.scores[row, :len(ordered)] = [x[1] for x in ordered]
    return result


def source_features(pool, sources):
    # 未被某通道召回时分数、排名特征均为零。
    shape = (*pool.indices.shape, 3 * len(sources) + 1)
    features = np.zeros(shape, dtype=np.float32)
    for row, ids in enumerate(pool.indices):
        positions = {int(cid): i for i, cid in enumerate(ids) if cid >= 0}
        for j, source in enumerate(sources.values()):
            top = max(abs(float(source.scores[row, 0])), 1e-8)
            for rank, (cid, score) in enumerate(zip(source.indices[row], source.scores[row])):
                pos = positions.get(int(cid))
                if pos is None:
                    continue
                features[row, pos, 3*j:3*j+3] = (score, score/top, 1/(rank+1))
                features[row, pos, -1] += 1
    return features


def oracle_f2(pool, truth):
    hits = candidate_hits(pool.indices, truth).sum(axis=1)
    sizes = np.array([len(t) for t in truth])
    return float(np.mean(5 * hits / (4 * sizes + hits)))


def cross_fitted_lambdarank(pool, features, dev_truth, groups, threads=8, seed=42):
    from lightgbm import LGBMRanker
    n = len(dev_truth)
    valid = pool.indices >= 0
    hits = candidate_hits(pool.indices[:n], dev_truth)
    predicted = np.full(valid.shape, -np.inf, dtype=np.float32)

    def fit_predict(train, target, fold_seed):
        mask = valid[train]
        labels = hits[train][mask].astype(np.int32)
        sizes = mask.sum(axis=1)
        model = LGBMRanker(objective="lambdarank", n_estimators=180,
                           learning_rate=0.05, num_leaves=31, min_child_samples=40,
                           n_jobs=threads, random_state=fold_seed, verbosity=-1)
        model.fit(features[train][mask], labels, group=sizes[sizes > 0])
        target_mask = valid[target]
        scores = np.full(target_mask.shape, -np.inf, dtype=np.float32)
        scores[target_mask] = model.predict(features[target][target_mask])
        predicted[target] = scores

    for fold, (train, test) in enumerate(GroupKFold(n_splits=3).split(groups, groups=groups)):
        fit_predict(train, test, seed + fold)
    fit_predict(slice(0, n), slice(n, None), seed + 100)
    return rerank(pool, predicted)


def probability_cutoff(ranking, truth, n, groups):
    # 排序分数不是概率；用 Development 分组拟合一维逻辑校准。
    from sklearn.linear_model import LogisticRegression
    from src.retrieval.threshold_experiments import metrics
    valid = ranking.indices >= 0
    hits = candidate_hits(ranking.indices, truth)
    probabilities = np.zeros(valid.shape, dtype=np.float32)
    def predict(train, test):
        mask = valid[train]
        y = hits[train][mask]
        if len(np.unique(y)) < 2:
            probabilities[test] = valid[test] * float(y.mean())
            return
        model = LogisticRegression(max_iter=200)
        model.fit(ranking.scores[train][mask].reshape(-1, 1), y)
        target = valid[test]
        p = np.zeros(target.shape, dtype=np.float32)
        p[target] = model.predict_proba(ranking.scores[test][target].reshape(-1, 1))[:, 1]
        probabilities[test] = p
    for train, test in GroupKFold(n_splits=3).split(groups, groups=groups):
        predict(train, test)
    predict(slice(0, n), slice(n, None))
    prefix = np.pad(np.cumsum(hits, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    sizes = np.array([len(t) for t in truth])
    available = valid.sum(axis=1)
    k = np.arange(1, valid.shape[1]+1)
    cumulative = np.cumsum(probabilities, axis=1)
    # 期望 F2 的比值近似；乘数补偿池外相关项及概率偏差。
    def score(part, scale):
        expected = 5*cumulative[part] / (4*scale*probabilities[part].sum(axis=1, keepdims=True)+k)
        expected[k[None,:] > available[part, None]] = -1
        counts = np.minimum(available[part], expected.argmax(axis=1)+1)
        return metrics((ranking.scores[part], prefix[part], sizes[part]), counts)
    dev, val = slice(0,n), slice(n,None)
    scale = max((0.5, 1., 1.5, 2., 3., 4.), key=lambda x: score(dev,x)["mean_f2"])
    return {"selection":{"method":"expected_f2_approx","parameter":scale},
            "development":score(dev,scale),"validation":score(val,scale)}
