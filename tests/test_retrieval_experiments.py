import numpy as np
import pytest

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


def test_development_selects_cutoff_and_missing_candidates_stay_empty():
    ranking = Ranking(np.array([[0, 1], [0, 1], [-1, -1]]),
                      np.array([[0.9, 0.8], [0.9, 0.8], [-np.inf, -np.inf]]))
    report = evaluate_ranking(ranking, [{0}, {1}, {0}], dev_count=1)
    assert report["selection"] == {"method": "fixed", "parameter": 1}
    assert report["development"]["mean_f2"] == 1.0
    assert report["validation"]["mean_f2"] == 0.0
    assert report["validation"]["zero_prediction_ratio"] == 0.5
    assert report["validation_pool_recall"] == 0.5
