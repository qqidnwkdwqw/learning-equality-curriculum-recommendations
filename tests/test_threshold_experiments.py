import numpy as np
import pytest
from src.retrieval.threshold_experiments import metrics, predict_counts, compare


def test_fixed_metrics():
    scores = np.array([[.9, .8, .1], [.7, .5, .3]])
    prefix = np.array([[0, 1, 1, 1], [0, 1, 2, 2]])
    prepared = scores, prefix, np.array([1, 2])
    assert metrics(prepared, np.array([1, 2]))["mean_f2"] == 1
    assert metrics(prepared, np.array([0, 0]))["mean_f2"] == 0


def test_relative_and_gap():
    scores = np.array([[.95, .94, .2], [.65, .4, .39]])
    assert predict_counts(scores, "relative", .05).tolist() == [2, 1]
    assert predict_counts(scores, "gap", 3).tolist() == [2, 1]


def test_validation_does_not_select_parameters():
    scores = np.array([[.95, .9, .1], [.7, .4, .3]])
    dev = scores, np.array([[0, 1, 2, 2], [0, 1, 1, 1]]), np.array([2, 1])
    val = scores, np.array([[0, 0, 0, 1], [0, 0, 1, 1]]), np.array([1, 1])
    a = compare(dev, val, ["en", "en"], ["en", "fr"], min_language_topics=1)
    b = compare(dev, dev, ["en", "en"], ["en", "fr"], min_language_topics=1)
    assert [(x["method"], x["parameter"]) for x in a] == [(x["method"], x["parameter"]) for x in b]
    assert a[-1]["language_thresholds"] == b[-1]["language_thresholds"]
