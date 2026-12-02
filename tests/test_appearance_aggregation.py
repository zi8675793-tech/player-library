"""P1 representation policy: medoid stays legacy, quality-weighted mean is opt-in."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.features.appearance import (
    AppearanceExtractor,
    TrackAggregation,
    aggregate_track_vectors,
    current_track_aggregation,
)


def _noise(first: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(35, 220, (160, 80, 3), dtype=np.uint8)
    image[0, 0, 0] = first
    return image


def _extractor() -> AppearanceExtractor:
    first = np.zeros(512, dtype=np.float32)
    second = np.zeros(512, dtype=np.float32)
    first[0] = 1.0
    second[1] = 1.0

    def encode(images):
        one = np.ndim(images) == 3
        batch = [images] if one else images
        stacked = np.stack([first if image[0, 0, 0] < 100 else second for image in batch])
        return stacked[0] if one else stacked

    return AppearanceExtractor(encoder=encode, model_name="unit-test-512")


def test_default_is_legacy_medoid(monkeypatch) -> None:
    monkeypatch.delenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", raising=False)
    monkeypatch.delenv("PLAYER_LIBRARY_DECISION_MODE", raising=False)
    assert current_track_aggregation() is TrackAggregation.MEDOID
    result = _extractor().extract_track([_noise(10, 1), _noise(200, 2)])
    assert np.allclose(result.vector[:2], [1.0, 0.0]) or np.allclose(result.vector[:2], [0.0, 1.0])


def test_mean_mode_returns_normalized_mixture(monkeypatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", "mean")
    result = _extractor().extract_track([_noise(10, 1), _noise(200, 2)])
    assert np.allclose(result.vector[:2], [1 / np.sqrt(2), 1 / np.sqrt(2)], atol=5e-3)
    assert not np.allclose(result.vector[:2], [1.0, 0.0])


def test_unified_mode_turns_on_mean(monkeypatch) -> None:
    monkeypatch.delenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", raising=False)
    monkeypatch.setenv("PLAYER_LIBRARY_DECISION_MODE", "unified")
    assert current_track_aggregation() is TrackAggregation.MEAN


def test_invalid_mode_fails_loudly(monkeypatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", "average")
    with pytest.raises(ValueError, match="PLAYER_LIBRARY_APPEARANCE_AGGREGATION"):
        current_track_aggregation()


def test_zero_weights_fall_back_to_uniform_mean() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = aggregate_track_vectors(vectors, np.zeros(2), TrackAggregation.MEAN)
    assert np.allclose(result, [1 / np.sqrt(2), 1 / np.sqrt(2)], atol=1e-6)


def test_medoid_returns_a_real_frame_vector() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    result = aggregate_track_vectors(vectors, np.ones(3), TrackAggregation.MEDOID)
    assert any(np.allclose(result, row / np.linalg.norm(row)) for row in vectors)


def test_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="one weight per vector"):
        aggregate_track_vectors(np.ones((2, 4)), np.ones(3))


def test_usable_images_still_filtered_by_quality(monkeypatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", "mean")
    flat = np.full((160, 80, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError, match="No usable appearance images"):
        _extractor().extract_track([flat])


def test_extract_track_returns_float32(monkeypatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_AGGREGATION", "mean")
    result = _extractor().extract_track([_noise(10, 3), _noise(200, 4)])
    assert result.vector.dtype == np.float32
    assert result.vector.shape == (512,)
    assert Image.fromarray(_noise(10, 3)).size == (80, 160)
