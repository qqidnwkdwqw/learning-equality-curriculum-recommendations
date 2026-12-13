# LambdaRank 特征扩展与困难负样本训练。
import numpy as np
from src.retrieval.title_bm25 import title_terms
from src.retrieval.retrieval_experiments import candidate_hits, rerank


def _overlap(query, document):
    if not query or not document:
        return 0.0, 0.0, 0.0
    common = len(query & document)
    return (common / len(query | document),
            common / len(query),
            common / len(document))


def _char_ngrams(value, n=3):
    text = "".join(str(value or "").casefold().split())
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i+n] for i in range(len(text)-n+1)}


def build_advanced_pair_features(
    pool,
    topic_titles,
    topic_descriptions,
    parent_titles,
    content_titles,
    content_descriptions,
    content_texts,
    content_kinds,
    topic_levels,
):
    """为每个 Topic–Content 候选生成字段级匹配与资源属性特征。"""
    n_rows, depth = pool.indices.shape
    title_q = [set(title_terms(x)) for x in topic_titles]
    desc_q = [set(title_terms(x)) for x in topic_descriptions]
    parent_q = [set(title_terms(x)) for x in parent_titles]
    title_c = [set(title_terms(x)) for x in content_titles]
    desc_c = [set(title_terms(x)) for x in content_descriptions]
    title_q_char = [_char_ngrams(x) for x in topic_titles]
    title_c_char = [_char_ngrams(x) for x in content_titles]
    kinds = sorted({str(x or "") for x in content_kinds})
    kind_to_col = {value: i for i, value in enumerate(kinds)}
    text_lengths = np.log1p(np.asarray([len(str(x or "")) for x in content_texts], dtype=np.float32))
    title_lengths = np.log1p(np.asarray([len(x) for x in title_c], dtype=np.float32))
    desc_lengths = np.log1p(np.asarray([len(x) for x in desc_c], dtype=np.float32))
    topic_title_lengths = np.log1p(np.asarray([len(x) for x in title_q], dtype=np.float32))
    topic_desc_lengths = np.log1p(np.asarray([len(x) for x in desc_q], dtype=np.float32))
    level_values = np.asarray(topic_levels, dtype=np.float32)
    kind_values = np.asarray([kind_to_col[str(x or "")] for x in content_kinds], dtype=np.int32)

    # 15 个重合特征 + 字符相似度 + 长度/层级属性 + Content kind one-hot。
    width = 16 + 7 + len(kinds)
    output = np.zeros((n_rows, depth, width), dtype=np.float32)
    for row, ids in enumerate(pool.indices):
        q_title = title_q[row]
        q_desc = desc_q[row]
        q_parent = parent_q[row]
        q_char = title_q_char[row]
        for col, cid in enumerate(ids):
            if cid < 0:
                continue
            cid = int(cid)
            pairs = (
                _overlap(q_title, title_c[cid]),
                _overlap(q_desc, title_c[cid]),
                _overlap(q_title, desc_c[cid]),
                _overlap(q_desc, desc_c[cid]),
                _overlap(q_parent, title_c[cid]),
            )
            values = [value for triple in pairs for value in triple]
            c_char = title_c_char[cid]
            values.append(len(q_char & c_char) / len(q_char | c_char) if q_char or c_char else 0.0)
            values.extend((
                topic_title_lengths[row], topic_desc_lengths[row],
                title_lengths[cid], desc_lengths[cid], text_lengths[cid],
                min(topic_title_lengths[row], title_lengths[cid]) /
                    max(topic_title_lengths[row], title_lengths[cid], 1e-6),
                level_values[row],
            ))
            output[row, col, :23] = values
            output[row, col, 23 + kind_values[cid]] = 1.0
    return output, kinds


def cross_fitted_lambdarank_sampled(
    pool, features, dev_truth, groups, hard_negatives=120,
    random_negatives=40, seed=42, threads=8,
):
    """保留全部正例，混合高排名困难负例和随机负例训练 LambdaRank。"""
    from lightgbm import LGBMRanker
    from sklearn.model_selection import GroupKFold
    n = len(dev_truth)
    valid = pool.indices >= 0
    hits = candidate_hits(pool.indices[:n], dev_truth)
    predictions = np.full(valid.shape, -np.inf, dtype=np.float32)
    fold_stats = []

    def fit_predict(train_rows, target_rows, fold_seed):
        rng = np.random.default_rng(fold_seed)
        feature_parts, label_parts, group_sizes = [], [], []
        positive_count = hard_count = random_count = 0
        for row in train_rows:
            available = np.flatnonzero(valid[row])
            if not len(available):
                continue
            positive = available[hits[row, available]]
            negative = available[~hits[row, available]]
            if not len(positive) or not len(negative):
                continue
            # pool 按 RRF 降序，前段负例作为困难负例。
            hard = negative[:hard_negatives]
            remaining = negative[len(hard):]
            take = min(random_negatives, len(remaining))
            random_part = rng.choice(remaining, size=take, replace=False) if take else np.empty(0, dtype=int)
            selected = np.sort(np.concatenate((positive, hard, random_part)))
            positive_count += len(positive)
            hard_count += len(hard)
            random_count += len(random_part)
            feature_parts.append(features[row, selected])
            label_parts.append(hits[row, selected].astype(np.int32))
            group_sizes.append(len(selected))
        if not group_sizes:
            raise ValueError("当前训练折没有同时包含正负候选的 Topic")
        x_train = np.concatenate(feature_parts, axis=0)
        y_train = np.concatenate(label_parts, axis=0)
        model = LGBMRanker(
            objective="lambdarank", n_estimators=220, learning_rate=0.04,
            num_leaves=31, min_child_samples=30, n_jobs=threads,
            random_state=fold_seed, verbosity=-1,
        )
        model.fit(x_train, y_train, group=group_sizes)
        target_mask = valid[target_rows]
        scores = np.full(target_mask.shape, -np.inf, dtype=np.float32)
        scores[target_mask] = model.predict(features[target_rows][target_mask])
        predictions[target_rows] = scores
        fold_stats.append({
            "train_topic_count": int(len(train_rows)),
            "effective_group_count": int(len(group_sizes)),
            "positive_pairs": int(positive_count),
            "hard_negative_pairs": int(hard_count),
            "random_negative_pairs": int(random_count),
            "total_training_pairs": int(sum(group_sizes)),
        })

    for fold, (train, test) in enumerate(GroupKFold(n_splits=3).split(groups, groups=groups)):
        fit_predict(train, test, seed + fold)
    fit_predict(np.arange(n), slice(n, None), seed + 100)
    return rerank(pool, predictions), fold_stats
