import numpy as np
from src.retrieval.title_bm25 import Ranking
from src.retrieval.learning_to_rank import union_pool, source_features, oracle_f2, probability_cutoff


def test_union_and_features():
    a = Ranking(np.array([[0, 1, -1]]), np.array([[2., 1., -np.inf]]))
    b = Ranking(np.array([[1, 2, -1]]), np.array([[4., 2., -np.inf]]))
    sources = {"a": a, "b": b}
    pool = union_pool(sources, 4)
    assert pool.indices.tolist() == [[1, 0, 2, -1]]
    f = source_features(pool, sources)
    assert np.isfinite(f).all()
    assert f[0, :, -1].tolist() == [2, 1, 1, 0]
    assert oracle_f2(pool, [{1, 2}]) == 1.0


def test_probability_cutoff_validation_labels_do_not_select_parameter():
    ranking = Ranking(np.tile([0, 1, 2], (8, 1)), np.tile([2., 1., 0.], (8, 1)))
    truth = [{0}, {0, 1}] * 4
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    a = probability_cutoff(ranking, truth, 6, groups)
    b = probability_cutoff(ranking, truth[:6] + [{2}, {2}], 6, groups)
    assert a["selection"] == b["selection"]
    assert a["development"] == b["development"]
    assert a["validation"]["zero_prediction_topic_count"] == 0
