"""Real EBQwen score fixtures fit calibration; synthetic inputs only probe it."""

import json
from dataclasses import fields
from pathlib import Path

import pytest

from app.features.jersey_number import JerseyNumberPrediction
from app.features.number_timeline import NumberReading
from app.features.ocr_track_calibration import (
    TrackCalibration,
    fit_track_calibration,
    load_calibration_tracks,
    risk_coverage_curve,
)

RAW = Path("var/model-adaptation/run-20261129T041632Z/ocr/raw-scores.jsonl")


@pytest.fixture(scope="module")
def fitted():
    # Deliberately no generated or synthetic fitting examples.
    return fit_track_calibration(RAW)


def test_real_fixture_is_grouped_and_synthetic_never_fits(fitted):
    model, report = fitted
    assert report["fit_dataset"] == "validation-subset"
    assert report["fit_tracks"] > 0 and report["calibration_tracks"] > 0
    assert not set(report["fit_ids"]) & set(report["calibration_ids"])
    assert len(report["fit_ids"]) + len(report["calibration_ids"]) == 150
    assert report["external_only_rows"] > 0
    assert model.temperature > 0
    assert report["risk_coverage"]
    assert 0 < model.abstention_threshold <= 1


def test_collapsed_frame_scores_recover_order_from_real_raw_scores(fitted):
    model, _ = fitted
    tracks = load_calibration_tracks(RAW)
    ranked = sorted(
        (
            (model.read_track(t.readings).raw_score, t)
            for t in tracks
            if model.read_track(t.readings).raw_score > 0
        ),
        key=lambda item: item[0],
    )
    low, high = ranked[0][1], ranked[-1][1]

    # Production frame calibration discarded these raw score differences.
    def collapsed(track):
        return [
            NumberReading(r.frame, r.number, 0.0, r.raw_text, raw_score=r.raw_score)
            for r in track.readings
        ]

    a, b = model.read_track(collapsed(low)), model.read_track(collapsed(high))
    assert 0 < a.confidence < b.confidence < 1


def test_abstention_does_not_promote_zero_scores(fitted):
    model, _ = fitted
    result = model.read_track([NumberReading(0, 2, 0.0, raw_score=0.0)] * 3)
    assert result.abstained and result.number is None
    assert result.confidence == 0
    assert result.abstention_threshold == model.abstention_threshold
    assert model.read_track([]).abstained


def test_threshold_and_support_are_enforced(fitted):
    model, _ = fitted
    low = [NumberReading(f, 2, raw_score=0.03) for f in (0, 20, 40)]
    high = [NumberReading(f, 27, raw_score=0.98) for f in (0, 20, 40)]
    assert model.read_track(low).abstained
    assert not model.read_track(high).abstained
    assert model.read_track(high[:1]).abstained
    assert model.read_track([high[0]] * 6).abstained  # one physical frame


def test_serialization_retains_threshold_and_raw_order(fitted, tmp_path):
    model, _ = fitted
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.to_mapping()))
    loaded = TrackCalibration.load(path)
    assert loaded == model
    assert loaded.probability(0.1) < loaded.probability(0.9)


def test_curve_keeps_score_ties_together():
    curve = risk_coverage_curve([0.9, 0.9, 0.3], [True, False, False])
    assert curve[0]["accepted"] == 0 and curve[0]["risk"] is None
    assert curve[1]["accepted"] == 2
    assert curve[1]["coverage"] == pytest.approx(2 / 3)
    assert curve[1]["risk"] == 0.5
    assert curve[-1]["coverage"] == 1.0


def test_frozen_jersey_prediction_fields_unchanged():
    assert [f.name for f in fields(JerseyNumberPrediction)] == [
        "number",
        "confidence",
        "legible",
        "votes",
        "raw_text",
    ]


def test_synthetic_changes_cannot_change_fitted_model_or_threshold(fitted, tmp_path):
    original, _ = fitted
    rows = [json.loads(line) for line in RAW.read_text().splitlines()]
    # Excluding all synthetic frames must leave fitting and calibration identical.
    real_only = tmp_path / "real-only.jsonl"
    real_only.write_text(
        "\n".join(json.dumps(r) for r in rows if r["dataset"] == "validation-subset")
    )
    model, report = fit_track_calibration(real_only)
    assert model == original
    assert report["external_only_rows"] == 0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 0.0, 1.1])
def test_invalid_raw_scores_abstain_without_counting_support(fitted, score):
    model, _ = fitted
    result = model.read_track([NumberReading(f, 27, raw_score=score) for f in (0, 20, 40)])
    assert result.abstained and result.support == 0


def test_low_support_stays_outside_risk_coverage_denominator():
    curve = risk_coverage_curve([0.99, 0.8], [False, True], eligible=[False, True])
    assert curve[-1]["coverage"] == 0.5
    assert curve[-1]["risk"] == 0.0


def test_remote_inference_export_preserves_inputs_and_freezes_candidates(monkeypatch, tmp_path):
    import hashlib
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    import app.features.ocr_track_calibration as module
    from app.features.jersey_number import JerseyDigitEvidence

    class Backend:
        def __init__(self, directory, device):
            pass

        def predict(self, images):
            # Six full-crop reads, then independent central rechecks per side.
            numbers = [23] * 3 + [35] * 3 if len(images) == 6 else [23] * len(images)
            return [JerseyDigitEvidence(str(n), 0.98, (0.99, 0.99)) for n in numbers]

    monkeypatch.setattr(module, "EBQwenDigitBackend", Backend)
    monkeypatch.setattr(module, "select_legible_keyframes", lambda frames, **kw: list(frames))
    monkeypatch.setattr(module, "prepare_jersey_torso_roi", lambda image: image)
    source = tmp_path / "source/game"
    crops = source / "crops/1/samples"
    crops.mkdir(parents=True)
    for frame in (0, 20, 40, 60, 80, 100):
        Image.fromarray(np.full((48, 32, 3), 90, np.uint8)).save(crops / f"T00001-F{frame:06d}.png")
    original = json.dumps({"track_splits": [{"track_id": 1, "change_points": []}]})
    (source / "input-1.json").write_text(original)
    model = TrackCalibration(temperature=1, bias=2, abstention_threshold=0.6)
    model_path = tmp_path / "calibration.json"
    model_path.write_text(json.dumps(model.to_mapping()))
    out = tmp_path / "new-output"
    module._infer_games(
        SimpleNamespace(
            calibration=model_path,
            weights_dir=tmp_path,
            device="cpu",
            out=out,
            games_root=source.parent,
        )
    )
    assert (source / "input-1.json").read_text() == original
    payload = json.loads((out / "games/game/input-1.json").read_text())
    (point,) = payload["track_splits"][0]["change_points"]
    assert (point["left_number"], point["right_number"]) == (23, 35)
    assert point["right_number_source"] == 0  # failed independent central check
    hashes = json.loads((out / "frozen-hashes.json").read_text())["outputs"]
    for name, digest in hashes.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    cached = json.loads((out / "readings/game_1_1.json").read_text())
    assert cached["track_reading"]["abstention_threshold"] == 0.6
