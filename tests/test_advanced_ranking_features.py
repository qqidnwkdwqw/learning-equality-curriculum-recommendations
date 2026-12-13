import numpy as np

from src.retrieval.title_bm25 import Ranking
from src.retrieval.advanced_ranking_features import (
    build_advanced_pair_features,
    cross_fitted_lambdarank_sampled,
)


def test_advanced_features_are_finite_and_include_content_kind():
    pool = Ranking(
        np.array([[0, 1, -1], [1, 0, -1]], dtype=np.int32),
        np.array([[0.8, 0.4, -np.inf], [0.7, 0.3, -np.inf]], dtype=np.float32),
    )
    features, kinds = build_advanced_pair_features(
        pool,
        ["fractions", "addition"],
        ["math fractions", "basic addition"],
        ["math", ""],
        ["fractions", "addition"],
        ["fraction lesson", "addition lesson"],
        ["long text", "short"],
        ["Video", "Document"],
        [2, 1],
    )
    assert features.shape == (2, 3, 25)
    assert kinds == ["Document", "Video"]
    assert np.isfinite(features).all()
    assert features[0, 0, 23 + kinds.index("Video")] == 1
    assert features[0, 2].sum() == 0


def test_sampled_lambdarank_is_deterministic_and_returns_valid_ranking():
    pool = Ranking(
        np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (12, 1)),
        np.tile(np.array([0.9, 0.7, 0.4, 0.1], dtype=np.float32), (12, 1)),
    )
    rng = np.random.default_rng(7)
    features = rng.normal(size=(12, 4, 5)).astype(np.float32)
    truth = [{0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}]
    groups = np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3)
    first, first_stats = cross_fitted_lambdarank_sampled(
        pool, features, truth, groups, hard_negatives=2,
        random_negatives=1, seed=19, threads=1,
    )
    second, second_stats = cross_fitted_lambdarank_sampled(
        pool, features, truth, groups, hard_negatives=2,
        random_negatives=1, seed=19, threads=1,
    )
    assert first_stats == second_stats
    assert len(first_stats) == 4
    assert all(item[\"positive_pairs\"] > 0 for item in first_stats)
    assert np.array_equal(first.indices, second.indices)
    assert np.all(first.indices >= 0)
    assert np.isfinite(first.scores).all()
