"""CTC correctness, source preprocessing, and shared project gates for SVTR."""

import numpy as np
import pytest
import torch

from app.features.svtr_jersey import (
    SVTRv2JerseyExtractor,
    decode_ctc_digits,
    preprocess_svtr,
    svtr_bucket,
)


def probabilities(indices):
    result = np.full((len(indices), 95), 0.001, dtype=np.float32)
    result[np.arange(len(indices)), indices] = 0.91
    return result


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ([0, 3, 3, 0, 8, 8, 0], "27"),
        ([1, 0, 1], "00"),
        ([0, 0], ""),
        ([3, 11, 8], ""),
        ([2, 3, 4], ""),
    ],
)
def test_ctc_repeats_blank_and_invalid_characters(indices, expected):
    text, confidence = decode_ctc_digits(probabilities(indices))
    assert text == expected
    assert confidence == pytest.approx(0.91 if expected else 0)


def test_preprocessing_uses_rgb_and_publisher_shapes():
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    assert svtr_bucket(image) == 1
    value = preprocess_svtr(image, 1)
    assert value.shape == (3, 48, 96)
    torch.testing.assert_close(value[0], torch.ones((48, 96)))
    torch.testing.assert_close(value[2], -torch.ones((48, 96)))


def test_shared_quality_gates_and_track_confirmation():
    calls = []

    def predict(rois):
        calls.extend(rois)
        return [("27", 0.96)] * len(rois)

    extractor = SVTRv2JerseyExtractor(batch_predictor=predict)
    bad = np.zeros((128, 64, 3), dtype=np.uint8)
    good = np.random.default_rng(7).integers(60, 190, (128, 64, 3), dtype=np.uint8)
    output = extractor.extract_batch([good, bad, good], batch_size=2)
    assert [p.number for p in output] == [27, None, 27]
    assert len(calls) == 2
    assert extractor.extract_track([good]).number is None
    assert extractor.extract_track([good, good]).number == 27


def test_native_box_crop_and_threshold_are_explicit():
    calls = []

    def predict(rois):
        calls.extend(rois)
        return [("27", 0.79)] * len(rois)

    image = np.random.default_rng(9).integers(60, 190, (200, 100, 3), dtype=np.uint8)
    extractor = SVTRv2JerseyExtractor(batch_predictor=predict, roi_mode="native_box")
    assert extractor.extract(image).number is None
    assert calls[0].shape == (48, 48, 3)
    with pytest.raises(ValueError, match="roi_mode"):
        SVTRv2JerseyExtractor(roi_mode="unknown")


def test_missing_weights_fails_closed(tmp_path):
    extractor = SVTRv2JerseyExtractor(weights_path=tmp_path / "missing.ckpt")
    with pytest.raises(FileNotFoundError):
        extractor._load_batch_predictor()
