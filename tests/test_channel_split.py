import numpy as np
import pandas as pd
import pytest

from src.data.channel_split import split_by_channel


def test_split_is_reproducible_and_channel_disjoint():
    ids = [f"t{i}" for i in range(60)]
    topics = pd.DataFrame({
        "channel": [f"c{i // 3}" for i in range(60)],
        "language": ["en" if i < 30 else "es" for i in range(60)],
    }, index=ids)
    dev, val = split_by_channel(topics, ids)
    dev2, val2 = split_by_channel(topics, ids)
    assert np.array_equal(dev, dev2)
    assert np.array_equal(val, val2)
    assert sorted(np.r_[dev, val].tolist()) == list(range(60))
    assert not set(topics.iloc[dev].channel) & set(topics.iloc[val].channel)
    assert len(val) == 12
    assert set(topics.iloc[val].language) == {"en", "es"}


@pytest.mark.parametrize("groups", [["a", "a"], ["a", None], ["a", " "]])
def test_invalid_channels(groups):
    topics = pd.DataFrame({"channel": groups, "language": ["en", "en"]},
                          index=["x", "y"])
    with pytest.raises(ValueError):
        split_by_channel(topics, ["x", "y"])


def test_duplicate_topics_rejected():
    topics = pd.DataFrame({"channel": ["a", "b"], "language": ["en", "en"]},
                          index=["x", "y"])
    with pytest.raises(ValueError):
        split_by_channel(topics, ["x", "x"])
