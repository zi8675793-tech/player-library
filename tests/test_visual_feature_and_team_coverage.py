"""Unit tests for visual feature extraction, team color robustness, and typical shot coverage.

Covers Task 3 requirements:
1. Subject team color extraction and mask:
   - Eliminating dark jersey sliding to unknown in HSV space.
   - Robustness to upper body / other person yellow jersey contamination (Clip 12 T7 F614).
   - High precision referee detection with realistic saturation and stripes (Clip 73 T14 F389).
2. Strict independence of single vs double digits (2, 3, 5, 7 vs 23, 27, 77).
3. Teleport tracking jump change-point detection (Clip 74 T14 F403).
4. Brief occlusion negative guard (Clip 100 T1 F224/F544 kept intact).
5. Unknown team recovery under high-confidence appearance affinity.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from app.features.appearance import AppearanceEmbedding, AppearanceExtractor
from app.features.dual_stream import (
    DualStreamFeature,
    TrackletSegment,
    TrackObservation,
)
from app.features.jersey_number import JerseyNumberExtractor, JerseyNumberPrediction
from app.features.role_team import classify_role_from_crop
from app.features.split import (
    _digits_compatible,
    detect_gap_change_points,
    detect_track_change_points,
    split_track_observations,
)
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
    _is_digit_compatible,
)
from scripts.legacy_lal_min_role_team import classify_team_from_crop


def _make_solid_crop(color_bgr: tuple[int, int, int], h: int = 100, w: int = 60) -> np.ndarray:
    crop = np.zeros((h, w, 3), dtype=np.uint8)
    crop[:] = color_bgr
    return crop


def test_digits_compatible_strict_independence():
    """Single digits (2, 3, 5, 7) and double digits (23, 27, 77) must strictly conflict."""
    # split module
    assert _digits_compatible(2, 2) is True
    assert _digits_compatible(23, 23) is True
    assert _digits_compatible(2, None) is True
    assert _digits_compatible(None, 23) is True
    assert _digits_compatible(2, 23) is False
    assert _digits_compatible(2, 27) is False
    assert _digits_compatible(3, 30) is False
    assert _digits_compatible(5, 15) is False
    assert _digits_compatible(7, 77) is False

    # matching module
    assert _is_digit_compatible(2, 2) is True
    assert _is_digit_compatible(2, 23) is False
    assert _is_digit_compatible(2, 27) is False
    assert _is_digit_compatible(7, 77) is False


def test_referee_detection_on_realistic_saturation_f389():
    """Referee shirt with vertical stripes and black trousers must be recognized even if S ~ 76."""
    h, w = 240, 95
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Upper body / torso (y: 36..120): vertical black and white stripes with slight warm tint (S ~ 76)
    for x in range(w):
        val = 200 if (x // 5) % 2 == 0 else 30
        img[36:120, x] = [val, val + 15, val + 30]  # BGR with slight tint, S in [60..85]

    # Lower body (y: 132..228): dark pants (black, V < 50, S < 40)
    img[132:228, :] = [30, 30, 30]

    pred = classify_role_from_crop(img)
    assert pred.role == "referee"
    assert pred.confidence >= 0.70


def test_team_color_dark_navy_timberwolves():
    """Timberwolves dark navy jersey (V ~ 40, S ~ 50, deep dark fabric) must be classified as MIN."""
    h, w = 200, 80
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Dark navy blue: BGR ~ (60, 30, 25) -> HSV: H ~ 105, S ~ 150, V ~ 60
    img[36:120, 16:64] = [60, 30, 25]

    pred = classify_team_from_crop(img)
    assert pred.team == "MIN"
    assert pred.confidence >= 0.50


def test_team_color_rejects_upper_yellow_contamination_f614():
    """A crop where another person's yellow jersey contaminates the upper area must NOT be classified as LAL."""
    h, w = 200, 80
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Top region (y: 36..80): Yellow contamination from extraneous person (BGR: 20, 210, 240 -> LAL gold)
    img[36:80, 16:64] = [20, 210, 240]
    # Lower torso / subject (y: 80..150): Subject's own dark navy Timberwolves jersey
    img[80:150, 16:64] = [60, 30, 25]

    pred = classify_team_from_crop(img)
    # Must NOT be classified as LAL
    assert pred.team != "LAL"


def test_teleport_jump_split_on_clip74_t14_f403():
    """A sudden teleportation (590px jump across 5 frames with 0 IoU) must be detected as a change point."""
    rows = [
        {"frame_idx": 403, "timestamp_s": 403 / 60.0, "bbox_xyxy": [0.0, 567.0, 69.5, 822.0]},
        # 5 frames later (gap=4), jump across the court:
        {"frame_idx": 408, "timestamp_s": 408 / 60.0, "bbox_xyxy": [418.0, 213.0, 498.0, 355.0]},
        {"frame_idx": 409, "timestamp_s": 409 / 60.0, "bbox_xyxy": [499.0, 236.0, 563.0, 419.0]},
    ]
    cps = detect_gap_change_points(rows, min_gap_frames=30)
    assert len(cps) == 1
    assert cps[0].left_frame == 403
    assert cps[0].right_frame == 408

    subs = split_track_observations(rows, cps)
    assert len(subs) == 2
    assert [r["frame_idx"] for r in subs[0]] == [403]
    assert [r["frame_idx"] for r in subs[1]] == [408, 409]


def test_occlusion_guard_clip100_t1_not_split():
    """A brief single-frame occlusion where an opposing number appears once must NOT split the whole track."""
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    mock_app = MagicMock(spec=AppearanceExtractor)
    mock_app.extract.return_value = AppearanceEmbedding(
        vector=v, quality_score=0.9, model_name="test"
    )

    mock_ocr = MagicMock(spec=JerseyNumberExtractor)
    # 4 frames: frame 10 (none), frame 40 (occlusion 15, 1 frame only), frame 80 (none), frame 120 (main 17, 1 frame only)
    mock_ocr.extract.side_effect = [
        JerseyNumberPrediction(None, 0.0, True, {}, None),
        JerseyNumberPrediction(15, 0.93, True, {15: 0.93}, "15"),
        JerseyNumberPrediction(None, 0.0, True, {}, None),
        JerseyNumberPrediction(17, 0.97, True, {17: 0.97}, "17"),
    ]

    green = (80, 95, 65)
    crops = [
        (10, _make_solid_crop(green), 0.9),
        (40, _make_solid_crop(green), 0.9),
        (80, _make_solid_crop(green), 0.9),
        (120, _make_solid_crop(green), 0.9),
    ]

    cps = detect_track_change_points(
        crops,
        min_track_duration=60,
        min_subsegment_duration=20,
        appearance_extractor=mock_app,
        jersey_extractor=mock_ocr,
    )
    # Must NOT split because single-frame 15 is a transient occlusion spike without >= 2 supports
    assert len(cps) == 0


def test_same_color_single_vs_double_digit_switch_splits():
    """A track that switches from single digit 2 to double digit 23 must be split."""
    crops = [(f * 40, _make_solid_crop((80, 95, 65)), 0.9) for f in range(8)]
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1.0
    mock_app = MagicMock(spec=AppearanceExtractor)
    mock_app.extract.return_value = AppearanceEmbedding(
        vector=v, quality_score=0.9, model_name="test"
    )

    mock_ocr = MagicMock(spec=JerseyNumberExtractor)
    # First half votes 2 (4 frames), second half votes 23 (4 frames)
    mock_ocr.extract.side_effect = [
        JerseyNumberPrediction(2, 0.95, True, {2: 0.95}, "2"),
        JerseyNumberPrediction(2, 0.95, True, {2: 0.95}, "2"),
        JerseyNumberPrediction(2, 0.95, True, {2: 0.95}, "2"),
        JerseyNumberPrediction(2, 0.95, True, {2: 0.95}, "2"),
        JerseyNumberPrediction(23, 0.95, True, {23: 0.95}, "23"),
        JerseyNumberPrediction(23, 0.95, True, {23: 0.95}, "23"),
        JerseyNumberPrediction(23, 0.95, True, {23: 0.95}, "23"),
        JerseyNumberPrediction(23, 0.95, True, {23: 0.95}, "23"),
        # central-source rechecks for the accepted cut
        JerseyNumberPrediction(2, 0.95, True, {2: 0.95}, "2"),
        JerseyNumberPrediction(23, 0.95, True, {23: 0.95}, "23"),
    ]

    cps = detect_track_change_points(
        crops,
        min_track_duration=60,
        min_subsegment_duration=20,
        appearance_extractor=mock_app,
        jersey_extractor=mock_ocr,
    )
    assert len(cps) >= 1
    assert cps[0].left_number == 2
    assert cps[0].right_number == 23


def test_unknown_team_high_confidence_recovery_with_supporting_evidence():
    """An unknown team candidate with high-confidence appearance and supporting OCR is recovered."""
    import math

    def make_seg(vid: str, tid: int, sf: int, ef: int) -> TrackletSegment:
        ob = [
            TrackObservation(
                video_id=vid,
                local_track_id=tid,
                frame_idx=f,
                timestamp_s=f / 60.0,
                bbox_xyxy=(10.0, 10.0, 50.0, 100.0),
                crop_path=None,
                confidence=0.9,
            )
            for f in range(sf, ef + 1, 10)
        ]
        return TrackletSegment(
            segment_id=f"{vid}_{tid}_{sf}",
            video_id=vid,
            local_track_id=tid,
            start_frame=sf,
            end_frame=ef,
            start_time_s=sf / 60.0,
            end_time_s=ef / 60.0,
            observation_count=len(ob),
            observations=tuple(ob),
        )

    def make_feat(seg: TrackletSegment, num: int | None, dist: float) -> DualStreamFeature:
        v = np.zeros(512, dtype=np.float32)
        v[0] = float(1.0 - dist)
        v[1] = float(math.sqrt(max(0.0, 1.0 - (1.0 - dist) ** 2)))
        emb = AppearanceEmbedding(vector=v, quality_score=0.95, model_name="sports-reid-v1")
        j = None if num is None else JerseyNumberPrediction(num, 0.95, True, {num: 0.95}, str(num))
        return DualStreamFeature(segment_id=seg.segment_id, jersey=j, appearance=emb)

    seg_known = make_seg("v1", 1, 0, 50)
    feat_known = make_feat(seg_known, 27, 0.0)
    proto = PlayerPrototype("proto_min_27", "pl_min_27", "generic", feat_known, 0.95, 1)
    prof_known = PlayerProfile(
        player_id="pl_min_27",
        display_name="森林狼27号",
        confirmed_jersey_number=27,
        prototypes=(proto,),
        status="active",
        created_at_revision=1,
    )

    # Candidate has unknown team, distance 0.12 (high confidence <= 0.18), and matching OCR 27
    seg_unk = make_seg("v2", 2, 0, 50)
    feat_unk = make_feat(seg_unk, 27, 0.12)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [feat_unk],
        [prof_known],
        segments=[seg_known, seg_unk],
        batch_id="b1",
        from_revision=1,
        teams={seg_known.segment_id: "MIN", seg_unk.segment_id: "unknown"},
    )
    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id == prof_known.player_id


# Real typical shot regressions
DATA_LAL_MIN = Path("../data_lal_min/track")
CROPS_BASE = Path("var/lal-min-build/run-20261123T122424Z/crops")


def _has_real_crops() -> bool:
    return (CROPS_BASE / "12" / "samples").is_dir() and (
        DATA_LAL_MIN / "74" / "tracks.jsonl"
    ).is_file()


@pytest.mark.skipif(not _has_real_crops(), reason="Real crops not present")
def test_real_clip12_t7_f614_not_polluted_by_yellow():
    """Clip 12 T7 F614 (Timberwolves 27) must NOT be classified as LAL."""
    img_path = CROPS_BASE / "12" / "samples" / "T00007-F000614.png"
    img = cv2.imread(str(img_path))
    assert img is not None
    pred = classify_team_from_crop(img)
    assert pred.team != "LAL", (
        f"F614 was polluted by yellow jersey and classified as LAL: {pred.details}"
    )


@pytest.mark.skipif(not _has_real_crops(), reason="Real crops not present")
def test_real_clip73_t14_referee_identified():
    """Clip 73 T14 F389 (Referee) must be identified as referee."""
    img_path = CROPS_BASE / "73" / "samples" / "T00014-F000388.png"
    if not img_path.is_file():
        img_path = list((CROPS_BASE / "73" / "samples").glob("T00014-F0003*.png"))[0]
    img = cv2.imread(str(img_path))
    assert img is not None
    pred = classify_role_from_crop(img)
    assert pred.role == "referee", f"Clip 73 T14 was not recognized as referee: {pred.details}"


@pytest.mark.skipif(not _has_real_crops(), reason="Real crops not present")
def test_real_clip74_t14_f403_switch_detected():
    """Clip 74 T14 F403 tracker jump from MIN 11 to referee 54 must be split."""
    rows = []
    with open(DATA_LAL_MIN / "74" / "tracks.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["track_id"] == 14:
                rows.append(r)
    rows.sort(key=lambda r: r["frame_idx"])

    cps = detect_gap_change_points(rows, min_gap_frames=30)
    assert len(cps) >= 1
    assert any(cp.left_frame == 403 for cp in cps), f"F403 switch not found in {cps}"


@pytest.mark.skipif(not _has_real_crops(), reason="Real crops not present")
def test_real_clip100_t1_negative_guard():
    """Clip 100 T1 (Lakers 17 briefly occluded by 15) must NOT be split."""
    rows = []
    with open(DATA_LAL_MIN / "100" / "tracks.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["track_id"] == 1:
                rows.append(r)
    rows.sort(key=lambda r: r["frame_idx"])

    sample_dir = CROPS_BASE / "100" / "samples"
    files = sorted(sample_dir.glob("T00001-*.png"))
    crops = []
    for f in files:
        f_idx = int(f.name.split("-F")[1].split(".")[0])
        crops.append((f_idx, cv2.imread(str(f)), 0.9))

    app_ext = AppearanceExtractor()
    ocr_ext = JerseyNumberExtractor()

    cps = detect_track_change_points(
        crops,
        rows=rows,
        min_track_duration=60,
        min_subsegment_duration=20,
        appearance_extractor=app_ext,
        jersey_extractor=ocr_ext,
    )
    assert len(cps) == 0, f"Clip 100 T1 was mistakenly split: {[cp.reason for cp in cps]}"
