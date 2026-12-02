import copy
import json

import numpy as np
import pytest

from app.features.ebqwen_jersey import EBQwenJerseyExtractor
from app.features.ocr_calibration import DEFAULT_CALIBRATION_PATH, ScoreCalibration


def _payload():
    return json.loads(DEFAULT_CALIBRATION_PATH.read_text())


def test_bundled_calibration_is_monotone_length_aware_and_probabilistic():
    calibration = ScoreCalibration.load()
    assert calibration.kind == "platt_per_length"
    assert set(calibration.params) == {1, 2}
    grid = (0.3, 0.5, 0.7, 0.85, 0.95, 0.99)
    for digits in (1, 2):
        values = [calibration.probability(score, digits) for score in grid]
        assert values == sorted(values)
        assert all(0.0 < value < 1.0 for value in values)
    # Two-digit answers are more reliable at the same joint score.
    assert calibration.probability(0.85, 2) > calibration.probability(0.85, 1)
    assert calibration.probability(0.0, 1) == 0.0
    assert calibration.probability(float("nan"), 2) == 0.0
    assert calibration.probability(0.95, 3) == 0.0


def test_bundled_calibration_gates_match_measured_track_rule():
    calibration = ScoreCalibration.load()
    assert calibration.frame_probability == 0.90
    assert calibration.track_probability == 0.90
    assert calibration.min_support_frames == 3


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update(kind="isotonic"),
        lambda payload: payload["params"].update({"1": [-1.0, 0.0]}),
        lambda payload: payload["params"].update({"0": [1.0, 0.0]}),
        lambda payload: payload.pop("gates"),
        lambda payload: payload["gates"].update({"track_probability": 0.0}),
        lambda payload: payload["gates"].update({"min_support_frames": 1}),
    ],
)
def test_calibration_rejects_malformed_tables(mutate):
    payload = copy.deepcopy(_payload())
    mutate(payload)
    with pytest.raises(ValueError):
        ScoreCalibration.from_mapping(payload)


def test_missing_calibration_file_names_the_regeneration_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="fit_ebqwen_calibration"):
        ScoreCalibration.load(tmp_path / "absent.json")


def test_extractor_gates_on_calibrated_probability(monkeypatch, tmp_path):
    extractor = EBQwenJerseyExtractor(directory=tmp_path, device="cpu")
    monkeypatch.setattr(
        "app.features.ebqwen_jersey.prepare_jersey_torso_roi",
        lambda image, **_: image,
    )
    answers = {1: ("27", 0.98), 2: ("15", 0.60), 3: ("9", 0.75)}
    monkeypatch.setattr(
        extractor.backend,
        "predict",
        lambda images: [answers[image.getpixel((0, 0))[0]] for image in images],
    )
    images = [np.full((32, 24, 3), code, dtype=np.uint8) for code in (1, 2, 3)]
    decoded = extractor.extract_batch(images)
    assert [result.number for result in decoded] == [27, None, None]
    probability = extractor.calibration.probability(0.98, 2)
    assert decoded[0].confidence == pytest.approx(probability)
    assert decoded[0].votes == {27: pytest.approx(probability)}
    # Rejected frames keep the raw text for diagnostics but cast no vote.
    assert decoded[1].raw_text == "15" and decoded[1].votes == {}


def test_calibration_record_reports_the_active_gates(tmp_path):
    extractor = EBQwenJerseyExtractor(directory=tmp_path, device="cpu", min_frame_probability=0.95)
    record = extractor.calibration_record()
    assert record["frame_probability"] == 0.95
    assert record["track_probability"] == 0.90
    assert record["min_support_frames"] == 3
