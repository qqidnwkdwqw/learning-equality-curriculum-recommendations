import numpy as np
import pytest
from src.retrieval.submission import evaluate_similarity_threshold

def test_threshold_metrics():
    candidates = {
        "topic_ids": ["a", "b"],
        "content_ids": ["x", "y", "z"],
        "topk_indices": np.array([[0, 1, 2], [0, 1, 2]]),
        "topk_scores": np.array([[0.9, 0.8, 0.1], [0.4, 0.3, 0.2]], dtype=np.float32)
    }
    result = evaluate_similarity_threshold(candidates, {"a": ["x"], "b": ["z"]}, ["a", "b"], 0.7)
    assert result["precision"] == pytest.approx(0.25)
    assert result["recall"] == pytest.approx(0.5)
    assert result["mean_f2"] == pytest.approx(5 / 12)
    assert result["zero_prediction_topic_count"] == 1
