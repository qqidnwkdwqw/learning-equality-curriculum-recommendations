import numpy as np
import pytest

from src.retrieval.multifield_bm25 import (
    apply_language_fallback,
    field_bm25,
    fuse_field_rankings,
)
from src.retrieval.title_bm25 import Ranking


def test_field_bm25_returns_global_indices_and_respects_language():
    ranking = field_bm25(
        queries=["algebra"],
        documents=["algebra", "algebra linear equation", "algebra"],
        topic_languages=np.array(["en"]),
        content_languages=np.array(["en", "en", "fr"]),
        depth=3,
    )

    assert ranking.indices.shape == (1, 3)
    assert ranking.indices[0, 0] == 0
    assert set(ranking.indices[0][ranking.indices[0] >= 0]) == {0, 1}
    valid_scores = ranking.scores[0][ranking.indices[0] >= 0]
    assert np.all(valid_scores[:-1] >= valid_scores[1:])


def test_field_bm25_keeps_no_match_rows_empty():
    ranking = field_bm25(
        queries=["algebra", "geometry"],
        documents=["algebra", "linear algebra"],
        topic_languages=np.array(["en", "es"]),
        content_languages=np.array(["en", "en"]),
        depth=2,
    )

    assert ranking.indices[0].tolist() == [0, 1]
    assert ranking.indices[1].tolist() == [-1, -1]
    assert np.isneginf(ranking.scores[1]).all()


def test_field_bm25_handles_empty_document_vocabulary():
    ranking = field_bm25(
        queries=["algebra"],
        documents=["", "   "],
        topic_languages=np.array(["en"]),
        content_languages=np.array(["en", "en"]),
        depth=2,
    )

    assert ranking.indices.tolist() == [[-1, -1]]


def test_fuse_field_rankings_normalizes_scores_before_weighting():
    first = Ranking(
        indices=np.array([[0, 1, -1]], dtype=np.int32),
        scores=np.array([[4.0, 2.0, -np.inf]], dtype=np.float32),
    )
    second = Ranking(
        indices=np.array([[1, 2, -1]], dtype=np.int32),
        scores=np.array([[10.0, 5.0, -np.inf]], dtype=np.float32),
    )

    fused = fuse_field_rankings(
        {"title": first, "description": second},
        {"title": 1.0, "description": 1.0},
        depth=3,
    )

    assert fused.indices.tolist() == [[1, 0, 2]]
    assert fused.scores[0].tolist() == pytest.approx([1.5, 1.0, 0.5])


def test_fuse_field_rankings_applies_field_weights():
    first = Ranking(
        indices=np.array([[0, 1]], dtype=np.int32),
        scores=np.array([[1.0, 0.5]], dtype=np.float32),
    )
    second = Ranking(
        indices=np.array([[1, 0]], dtype=np.int32),
        scores=np.array([[1.0, 0.5]], dtype=np.float32),
    )

    fused = fuse_field_rankings(
        {"title": first, "description": second},
        {"title": 2.0, "description": 1.0},
        depth=2,
    )

    assert fused.indices.tolist() == [[0, 1]]
    assert fused.scores[0].tolist() == pytest.approx([2.5, 2.0])


def test_apply_language_fallback_prefers_same_language_then_global():
    ranking = Ranking.empty(rows=2, depth=3)
    result = apply_language_fallback(
        ranking,
        topic_languages=np.array(["en", "fr"]),
        content_languages=np.array(["en", "en"]),
    )

    assert result.indices[:, 0].tolist() == [0, 0]
    assert result.scores[:, 0].tolist() == [0.0, 0.0]


def test_apply_language_fallback_does_not_replace_existing_candidates():
    ranking = Ranking(
        indices=np.array([[1, -1]], dtype=np.int32),
        scores=np.array([[0.8, -np.inf]], dtype=np.float32),
    )
    result = apply_language_fallback(
        ranking,
        topic_languages=np.array(["en"]),
        content_languages=np.array(["en", "en"]),
    )

    assert result.indices.tolist() == [[1, -1]]
    assert result.scores[0, 0] == pytest.approx(0.8)


@pytest.mark.parametrize("depth", [0, -1, True])
def test_field_bm25_rejects_invalid_depth(depth):
    with pytest.raises(ValueError):
        field_bm25([], [], [], [], depth=depth)


def test_fusion_rejects_mismatched_field_names():
    ranking = Ranking.empty(rows=1, depth=1)

    with pytest.raises(ValueError, match="字段名称"):
        fuse_field_rankings(
            {"title": ranking},
            {"description": 1.0},
            depth=1,
        )
