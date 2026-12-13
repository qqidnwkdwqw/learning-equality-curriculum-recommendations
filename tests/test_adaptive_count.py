import numpy as np
from src.retrieval.title_bm25 import Ranking
from src.retrieval.adaptive_count import adaptive_counts, count_features


def test_count_features_ignore_padding():
    ranking = Ranking(np.array([[0, -1], [0, 1]]),
                      np.array([[0.5, -np.inf], [0.8, 0.2]]))
    features = count_features(ranking)
    assert np.isfinite(features).all()
    assert features[:, 0].tolist() == [1, 2]


def test_adaptive_counts_uses_only_development_labels():
    ranking = Ranking(np.tile([0, 1, 2], (10, 1)),
                      np.tile([0.9, 0.6, 0.1], (10, 1)))
    groups = np.array(["a"] * 4 + ["b"] * 4)
    truth = [{0}, {0, 1}] * 5
    first = adaptive_counts(ranking, truth, 8, groups)
    second = adaptive_counts(ranking, truth[:8] + [{2}, {2}], 8, groups)
    assert first["selection"] == second["selection"]
    assert first["development"] == second["development"]
    assert first["validation"]["zero_prediction_topic_count"] == 0
    assert 1 <= first["validation"]["mean_predicted_count"] <= 3
