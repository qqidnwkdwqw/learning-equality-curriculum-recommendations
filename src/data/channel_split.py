# EXP-010：固定频道隔离划分，不使用关联标签选择划分。
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_channel(topics, topic_ids, validation_ratio=0.2, seed=42):
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio 必须在 0 和 1 之间")
    if len(topic_ids) != len(set(topic_ids)):
        raise ValueError("Topic ID 重复")
    rows = topics.loc[topic_ids]
    if rows["channel"].isna().any():
        raise ValueError("channel 缺失")
    groups = rows["channel"].astype(str).str.strip().to_numpy()
    if np.any(groups == "") or len(set(groups)) < 2:
        raise ValueError("需要至少两个有效频道")
    # 固定种子生成候选划分，仅按 Topic 数量和语言分布选最接近目标的划分。
    languages = rows["language"].astype(str).to_numpy()
    _, codes = np.unique(languages, return_inverse=True)
    total = np.bincount(codes)
    best = None
    for dev, val in GroupShuffleSplit(
        n_splits=128, test_size=validation_ratio, random_state=seed
    ).split(rows, groups=groups):
        val_counts = np.bincount(codes[val], minlength=len(total))
        size_error = abs(len(val) / len(rows) - validation_ratio)
        language_error = np.abs(val_counts - total * validation_ratio).sum() / len(rows)
        key = (size_error + language_error, size_error)
        if best is None or key < best[0]:
            best = (key, dev, val)
    _, dev, val = best
    assert not set(groups[dev]) & set(groups[val])
    return dev, val
