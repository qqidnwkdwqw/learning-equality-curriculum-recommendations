# 对照实验：只使用 Development 标签选参，Validation 用于报告
import numpy as np
from src.retrieval.submission import _prepare_labeled_candidates


def prepare(candidates, labels, topic_ids):
    scores, hits, relevant = _prepare_labeled_candidates(candidates, labels, topic_ids)
    prefix = np.zeros((len(scores), scores.shape[1] + 1), dtype=np.int32)
    np.cumsum(hits, axis=1, dtype=np.int32, out=prefix[:, 1:])
    return scores, prefix, relevant


def metrics(prepared, counts):
    scores, prefix, relevant = prepared
    counts = np.asarray(counts, dtype=np.int32)
    tp = prefix[np.arange(len(scores)), counts]
    zero_prediction_count = int(np.count_nonzero(counts == 0))
    return {
        "mean_f2": float(np.mean(5.0 * tp / (4.0 * relevant + counts))),
        "precision": float(np.mean(np.divide(tp, counts, out=np.zeros(len(tp)), where=counts > 0))),
        "recall": float(np.mean(tp / relevant)),
        "mean_predicted_count": float(counts.mean()),
        "zero_prediction_topic_count": zero_prediction_count,
        "zero_prediction_ratio": float(zero_prediction_count / len(counts))
    }


def predict_counts(scores, method, parameter, minimum=0):
    # 所有策略均保留降序候选的前缀
    if method == "fixed":
        counts = np.full(len(scores), int(parameter))
    elif method == "global":
        counts = np.sum(scores >= parameter, axis=1)
    elif method == "relative":
        counts = np.sum(scores >= scores[:, :1] - parameter, axis=1)
    elif method == "statistical":
        threshold = scores.mean(axis=1) + parameter * scores.std(axis=1)
        counts = np.sum(scores >= threshold[:, None], axis=1)
    elif method == "gap":
        limit = min(int(parameter), scores.shape[1])
        counts = (np.argmax(scores[:, :limit-1] - scores[:, 1:limit], axis=1) + 1
                  if limit > 1 else np.ones(len(scores), dtype=int))
    else:
        raise ValueError(f"未知策略：{method}")
    return np.clip(counts, minimum, scores.shape[1])


def parameter_grid(prepared, method):
    scores, prefix, _ = prepared
    k = scores.shape[1]
    if method == "fixed":
        return list(range(1, min(k, 30) + 1)) + [x for x in (50, 100, 200, 300) if x <= k]
    if method == "global":
        positives = scores[np.diff(prefix, axis=1) > 0]
        q = np.linspace(0, 1, 101)
        values = [np.quantile(scores, q), [np.nextafter(scores.max(), np.float32(np.inf))]]
        if positives.size:
            values.append(np.quantile(positives, q))
        return np.unique(np.concatenate(values)).tolist()
    if method == "relative":
        return np.unique(np.quantile(scores[:, :1] - scores, np.linspace(0, 1, 101))).tolist()
    if method == "statistical":
        std = scores.std(axis=1)
        z = (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(std[:, None], 1e-8)
        return np.unique(np.quantile(z, np.linspace(0, 1, 101))).tolist()
    if method == "gap":
        return sorted({min(k, x) for x in (2, 3, 5, 10, 15, 20, 30, 50, 100, 300)})
    raise ValueError(method)


def fit(prepared, method, minimum=0):
    best = None
    for parameter in parameter_grid(prepared, method):
        result = metrics(prepared, predict_counts(prepared[0], method, parameter, minimum))
        # 同分优先较少预测，保证选择规则固定
        key = (result["mean_f2"], -result["mean_predicted_count"])
        if best is None or key > best[0]:
            best = (key, float(parameter), result)
    return best[1], best[2]


def subset(prepared, mask):
    return tuple(array[mask] for array in prepared)


def compare(dev, val, dev_languages, val_languages, min_language_topics=100):
    results = []
    for method, minimum in (("fixed", 1), ("global", 0), ("global", 1),
                            ("relative", 1), ("statistical", 1), ("gap", 1)):
        parameter, dev_metrics = fit(dev, method, minimum)
        results.append({
            "method": method, "minimum": minimum, "parameter": parameter,
            "development": dev_metrics,
            "validation": metrics(val, predict_counts(val[0], method, parameter, minimum))
        })

    # 小语种样本不足时回退全局阈值，避免不稳定的估计
    dev_languages, val_languages = np.asarray(dev_languages), np.asarray(val_languages)
    fallback, _ = fit(dev, "global", 1)
    thresholds = {}
    for language in np.unique(dev_languages):
        mask = dev_languages == language
        if mask.sum() >= min_language_topics:
            thresholds[str(language)], _ = fit(subset(dev, mask), "global", 1)

    def language_counts(prepared, languages):
        threshold = np.array([thresholds.get(str(lang), fallback) for lang in languages])
        return np.maximum(1, np.sum(prepared[0] >= threshold[:, None], axis=1))

    results.append({
        "method": "language", "minimum": 1, "parameter": fallback,
        "language_thresholds": thresholds, "min_language_topics": min_language_topics,
        "development": metrics(dev, language_counts(dev, dev_languages)),
        "validation": metrics(val, language_counts(val, val_languages))
    })
    return results
