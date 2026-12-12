import numpy as np
import pytest

from src.retrieval import experiment_reranking
from src.retrieval.retrieval_experiments import (
    Ranking, evaluate_ranking, hierarchy_vectors, reciprocal_rank_fusion,
    same_language_dense, title_bm25,
)


def test_language_constraint_keeps_global_indices_and_missing_rows():
    languages = np.array(["en", "fr", "ko"])
    vectors = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    ranking = same_language_dense(
        vectors, vectors, languages, np.array(["fr", "en", "en"]), depth=3
    )
    assert ranking.indices.tolist() == [[2, 1, -1], [0, -1, -1], [-1, -1, -1]]
    assert np.isneginf(ranking.scores[2]).all()


def test_hierarchy_uses_parent_and_stops_cycle():
    vectors = np.eye(3, dtype=np.float32)
    ids = {"topic": 0, "parent": 1, "root": 2}
    parents = {"topic": "parent", "parent": "topic"}
    actual = hierarchy_vectors(vectors, ids, parents, ["topic", "root"])
    expected = np.array([1.0, 0.25, 0.0])
    assert actual[0] == pytest.approx(expected / np.linalg.norm(expected))
    assert actual[1] == pytest.approx(vectors[2])


def test_sparse_title_language_and_rrf_deduplicate():
    sparse = title_bm25(
        ["线性代数", "algebra"], ["线性代数", "线性方程", "Algebra"],
        np.array(["zh", "en"]), np.array(["zh", "zh", "en"]), depth=3
    )
    assert sparse.indices.tolist() == [[0, 1, -1], [2, -1, -1]]
    dense = Ranking(np.array([[1, 0, -1], [2, -1, -1]]),
                    np.array([[0.9, 0.8, -np.inf], [0.7, -np.inf, -np.inf]]))
    result = reciprocal_rank_fusion(dense, sparse, 1.0, depth=3)
    assert result.indices.tolist() == [[0, 1, -1], [2, -1, -1]]


def test_title_bm25_fallback_guarantees_one_candidate():
    ranking = title_bm25(
        ["unmatched query", "no french overlap", "unknown language"],
        ["algebra", "science"],
        np.array(["en", "fr", "xx"]),
        np.array(["en", "fr"]),
        depth=3,
    )

    assert ranking.indices.tolist() == [
        [0, -1, -1],
        [1, -1, -1],
        [0, -1, -1],
    ]
    assert ranking.scores[:, 0].tolist() == [0.0, 0.0, 0.0]


def test_development_selects_cutoff_and_missing_candidates_stay_empty():
    ranking = Ranking(np.array([[0, 1], [0, 1], [-1, -1]]),
                      np.array([[0.9, 0.8], [0.9, 0.8], [-np.inf, -np.inf]]))
    report = evaluate_ranking(ranking, [{0}, {1}, {0}], dev_count=1)
    assert report["selection"] == {"method": "fixed", "parameter": 1}
    assert report["development"]["mean_f2"] == 1.0
    assert report["validation"]["mean_f2"] == 0.0
    assert report["validation"]["zero_prediction_ratio"] == 0.5
    assert report["validation_pool_recall"] == 0.5


def test_reranker_scores_held_out_channels_and_refits_on_development(monkeypatch):
    trained = []
    scored = []

    class Model:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, labels):
            self.channels = set(features[:, 0])
            trained.append(self.channels)
            assert len(features) == len(labels)

        def predict_proba(self, features):
            target_channels = set(features[:, 0])
            assert self.channels.isdisjoint(target_channels)
            scored.append(target_channels)
            positive = features[:, 1]
            return np.column_stack((1 - positive, positive))

    monkeypatch.setattr(experiment_reranking, "HistGradientBoostingClassifier", Model)
    ranking = Ranking(np.tile([0, 1], (3, 1)), np.tile([0.9, 0.8], (3, 1)))
    features = np.array([[[channel, 0.1], [channel, 0.9]] for channel in range(3)])
    result = experiment_reranking.cross_fitted_ranking(
        ranking, features, [{0}, {1}], np.array(["a", "b"])
    )
    assert {frozenset(group) for group in trained[:2]} == {frozenset({0}), frozenset({1})}
    assert trained[-1] == {0, 1}
    assert scored[-1] == {2}
    assert result.indices.tolist() == [[1, 0], [1, 0], [1, 0]]
