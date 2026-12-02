"""Tests for anchor-based calibration transfer scoring."""

import json

from app.features.ocr_calibration import ScoreCalibration
from scripts.collect_ebqwen_raw_scores import _load_video_anchors
from scripts.score_anchor_calibration import digits_of, evaluate_rows, read_anchors


def _row(sample, text, score, mode="native"):
    return {
        "dataset": "lal",
        "id": f"lal/{sample}",
        "roi_mode": mode,
        "status": "ok",
        "text": text,
        "score": score,
    }


def test_digits_of_matches_production_grammar():
    assert digits_of("0") == 1
    assert digits_of("7") == 1
    assert digits_of("27") == 2
    assert digits_of("07") == 0
    assert digits_of("100") == 0
    assert digits_of("") == 0
    assert digits_of(None) == 0


def test_evaluate_rows_counts_raw_and_calibrated_admission():
    rows = [
        _row("a", "23", 0.85),
        _row("b", "5", 0.80),
        _row("c", "30", 0.98),
        _row("d", "10", 0.99),
        _row("a", "23", 0.85, mode="torso"),
    ]
    truth = {("lal", "a"): 23, ("lal", "b"): 5, ("lal", "c"): 27, ("lal", "d"): None}
    report = evaluate_rows(rows, truth, ScoreCalibration.load())["lal"]
    assert report["raw"]["coverage"] == 0.6667
    assert report["raw"]["precision"] == 0.5
    assert report["calibrated"]["coverage"] == 0.6667
    assert report["calibrated"]["precision"] == 0.5
    assert report["calibrated"]["negative_admission"] == 1.0
    assert report["per_digits"]["2"]["cal_admitted"] == 2


def test_torso_mode_is_scored_separately():
    rows = [_row("a", "23", 0.85), _row("a", "", 0.0, mode="torso")]
    truth = {("lal", "a"): 23}
    native = evaluate_rows(rows, truth, ScoreCalibration.load())["lal"]
    torso = evaluate_rows(rows, truth, ScoreCalibration.load(), roi_mode="torso")["lal"]
    assert native["calibrated"]["admitted"] == 1
    assert torso["calibrated"]["admitted"] == 0


def test_unknown_samples_are_ignored():
    report = evaluate_rows(
        [_row("missing", "23", 0.99)], {("lal", "a"): 23}, ScoreCalibration.load()
    )
    assert report == {}


def test_read_anchors_treats_non_numbers_as_negatives(tmp_path):
    path = tmp_path / "anchors.json"
    path.write_text(
        json.dumps(
            [
                {"sample_id": "s1", "jersey_number": "23"},
                {"sample_id": "s2", "jersey_number": None},
                {"sample_id": "s3", "jersey_number": "nan"},
            ]
        )
    )
    truth = read_anchors([f"okc={path}"])
    assert truth[("okc", "s1")] == 23
    assert truth[("okc", "s2")] is None
    assert truth[("okc", "s3")] is None


def test_video_anchor_loader_keeps_only_machine_geometry(tmp_path):
    anchors = tmp_path / "anchors.json"
    anchors.write_text(
        json.dumps(
            [
                {
                    "sample_id": "s1",
                    "filename": "4_home_team.mp4",
                    "frame_idx": "428",
                    "bbox_xyxy": "[663.5, 397.5, 883.75, 579.125]",
                    "jersey_number": "23",
                }
            ]
        )
    )
    rows = _load_video_anchors(anchors, "lal", tmp_path / "video")
    assert rows[0]["id"] == "lal/s1"
    assert rows[0]["video"].endswith("4_home_team.mp4")
    assert rows[0]["frame_idx"] == 428
    assert rows[0]["bbox_xyxy"] == [663.5, 397.5, 883.75, 579.125]
    assert "truth" not in rows[0]
