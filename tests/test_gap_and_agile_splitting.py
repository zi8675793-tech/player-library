"""Unit and regression tests for spatio-temporal gap splitting and agile change-point detection.

Covers:
1. Spatio-temporal gap-based hard splitting on position jumps (>= 30 frames).
2. Spatio-temporal gap negative guard: identical position & compatible appearance kept intact.
3. Lowered detection window for medium/short tracks (60~120 frames).
4. Whole-track segmented OCR timeline flips.
5. Real regression targets from quality audit:
   - 1_3_0 (player to referee, positive split)
   - 10_3_0 (Lakers 17 to 77, positive split)
   - 139_17_333 (Lakers to Timberwolves, positive split)
   - 60_7_171 (Lakers 28 across 58-frame gap, negative guard / must not split)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from app.features.appearance import AppearanceEmbedding, AppearanceExtractor
from app.features.jersey_number import JerseyNumberExtractor, JerseyNumberPrediction
from app.features.split import (
    detect_gap_change_points,
    detect_track_change_points,
    split_track_observations,
)


def _make_crop(color_bgr: tuple[int, int, int], size: int = 100) -> np.ndarray:
    crop = np.zeros((size, size, 3), dtype=np.uint8)
    crop[:] = color_bgr
    noise = np.random.randint(-10, 10, (size, size, 3))
    return np.clip(crop.astype(int) + noise, 0, 255).astype(np.uint8)


def test_gap_splits_on_spatial_jump():
    """A track with a 35-frame gap and a 300px spatial jump must be split."""
    rows = [
        {"frame_idx": 10, "timestamp_s": 10 / 60.0, "bbox_xyxy": [100.0, 100.0, 150.0, 250.0]},
        {"frame_idx": 20, "timestamp_s": 20 / 60.0, "bbox_xyxy": [102.0, 100.0, 152.0, 250.0]},
        # Gap of 39 frames (20 to 60)
        {"frame_idx": 60, "timestamp_s": 60 / 60.0, "bbox_xyxy": [500.0, 400.0, 550.0, 550.0]},
        {"frame_idx": 70, "timestamp_s": 70 / 60.0, "bbox_xyxy": [502.0, 400.0, 552.0, 550.0]},
    ]
    cps = detect_gap_change_points(rows, min_gap_frames=30)
    assert len(cps) == 1
    cp = cps[0]
    assert cp.left_frame == 20
    assert cp.right_frame == 60
    assert "gap_split" in cp.reason
    assert cp.physical_kind == "gap"
    assert cp.physical_gap_frames == 39
    assert cp.physical_distance_px == pytest.approx(498.4014, rel=1e-3)

    subs = split_track_observations(rows, cps)
    assert len(subs) == 2
    assert [r["frame_idx"] for r in subs[0]] == [10, 20]
    assert [r["frame_idx"] for r in subs[1]] == [60, 70]


def test_gap_kept_intact_when_spatially_and_visually_consistent():
    """A track with a 40-frame gap where the person stays stationary must NOT be split."""
    rows = [
        {"frame_idx": 10, "timestamp_s": 10 / 60.0, "bbox_xyxy": [100.0, 100.0, 150.0, 250.0]},
        {"frame_idx": 20, "timestamp_s": 20 / 60.0, "bbox_xyxy": [101.0, 100.0, 151.0, 250.0]},
        # Gap of 44 frames (20 to 65), but identical position
        {"frame_idx": 65, "timestamp_s": 65 / 60.0, "bbox_xyxy": [102.0, 101.0, 152.0, 251.0]},
        {"frame_idx": 75, "timestamp_s": 75 / 60.0, "bbox_xyxy": [103.0, 101.0, 153.0, 251.0]},
    ]
    yellow = (20, 210, 240)
    crops = [
        (20, _make_crop(yellow), 0.9),
        (65, _make_crop(yellow), 0.9),
    ]
    mock_extractor = MagicMock(spec=AppearanceExtractor)
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    mock_extractor.extract.return_value = AppearanceEmbedding(
        vector=v, quality_score=0.9, model_name="test"
    )

    cps = detect_gap_change_points(
        rows,
        crops=crops,
        min_gap_frames=30,
        appearance_extractor=mock_extractor,
    )
    assert cps == []


def test_short_track_detection_window_under_300_frames():
    """Tracks under 300 frames (e.g. 90 frames) now trigger change-point detection."""
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 1.0

    mock_extractor = MagicMock(spec=AppearanceExtractor)
    mock_extractor.extract.side_effect = [
        AppearanceEmbedding(vector=v1, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v1, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v2, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v2, quality_score=0.9, model_name="test"),
    ]

    dark_green = (80, 95, 65)
    bright_yellow = (20, 210, 240)
    crops = [
        (10, _make_crop(dark_green), 0.9),
        (30, _make_crop(dark_green), 0.9),
        (60, _make_crop(bright_yellow), 0.9),
        (80, _make_crop(bright_yellow), 0.9),
    ]

    # total span is 70 frames (< 300 frames)
    cps = detect_track_change_points(
        crops,
        min_track_duration=60,
        min_subsegment_duration=15,
        appearance_extractor=mock_extractor,
    )
    assert len(cps) == 1
    assert cps[0].left_frame == 30
    assert cps[0].right_frame == 60


def test_whole_track_segmented_ocr_switch_detected():
    """An OCR number switch supported across regions of the track triggers a split."""
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 1.0

    mock_app = MagicMock(spec=AppearanceExtractor)
    mock_app.extract.side_effect = [
        AppearanceEmbedding(vector=v1, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v1, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v2, quality_score=0.9, model_name="test"),
        AppearanceEmbedding(vector=v2, quality_score=0.9, model_name="test"),
    ]

    mock_ocr = MagicMock(spec=JerseyNumberExtractor)
    mock_ocr.extract.side_effect = [
        JerseyNumberPrediction(17, 0.95, True, {17: 0.95}, "17"),
        JerseyNumberPrediction(None, 0.0, True, {}, None),
        JerseyNumberPrediction(None, 0.0, True, {}, None),
        JerseyNumberPrediction(77, 0.95, True, {77: 0.95}, "77"),
        # central-source rechecks for the two sides of the accepted cut
        JerseyNumberPrediction(17, 0.95, True, {17: 0.95}, "17"),
        JerseyNumberPrediction(77, 0.95, True, {77: 0.95}, "77"),
    ]

    green = (80, 95, 65)
    crops = [
        (10, _make_crop(green), 0.9),
        (40, _make_crop(green), 0.9),
        (80, _make_crop(green), 0.9),
        (120, _make_crop(green), 0.9),
    ]

    cps = detect_track_change_points(
        crops,
        min_track_duration=60,
        min_subsegment_duration=20,
        appearance_extractor=mock_app,
        jersey_extractor=mock_ocr,
    )
    assert len(cps) == 1
    assert cps[0].left_number == 17
    assert cps[0].right_number == 77


# Real dataset path
DATA_LAL_MIN = Path("../data_lal_min/track")
CROPS_BASE = Path("var/lal-min-build/run-20261123T122424Z/crops")


def _has_real_data() -> bool:
    return (DATA_LAL_MIN / "1" / "tracks.jsonl").is_file() and (
        CROPS_BASE / "1" / "samples"
    ).is_dir()


@pytest.mark.skipif(not _has_real_data(), reason="LAL-MIN real dataset not available in workspace")
def test_mandatory_real_targets_splitting_regression():
    """Verify the 4 mandatory regression targets on real basketball data."""
    app_ext = AppearanceExtractor()
    ocr_ext = JerseyNumberExtractor()

    targets = [
        (1, 3, "1_3_0", True),
        (10, 3, "10_3_0", True),
        (139, 17, "139_17_333", True),
        (60, 7, "60_7_171", False),
    ]

    for clip, track_id, name, expected_split in targets:
        track_path = DATA_LAL_MIN / str(clip) / "tracks.jsonl"
        rows = []
        with track_path.open() as f:
            for line in f:
                r = json.loads(line)
                if r["track_id"] == track_id:
                    rows.append(r)
        rows.sort(key=lambda r: r["frame_idx"])

        sample_dir = CROPS_BASE / str(clip) / "samples"
        files = sorted(sample_dir.glob(f"T{track_id:05d}-*.png"))
        crops = []
        for f in files:
            f_idx = int(f.name.split("-F")[1].split(".")[0])
            crops.append((f_idx, cv2.imread(str(f)), 0.9))

        cps = detect_track_change_points(
            crops,
            rows=rows,
            min_track_duration=60,
            min_subsegment_duration=20,
            appearance_extractor=app_ext,
            jersey_extractor=ocr_ext,
        )

        has_split = len(cps) > 0
        if expected_split:
            assert has_split, f"Target {name} was expected to split, but got 0 change points!"
        else:
            assert not has_split, (
                f"Target {name} was expected NOT to split (negative guard), but got {len(cps)} change points: {[cp.reason for cp in cps]}!"
            )
