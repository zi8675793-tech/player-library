"""Unit and local integration tests for same-clip short-track stitching and OCR recheck."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import run_real_batches as pipeline
from app.features.appearance import AppearanceExtractor
from app.features.dual_stream import DualStreamExtractor
from app.features.jersey_number import JerseyNumberExtractor
from app.features.stitch import plan_short_track_stitches


def _row(
    track_id: int,
    frame_idx: int,
    bbox: tuple[float, float, float, float],
    *,
    fps: float = 60.0,
    video_id: str = "1",
) -> dict:
    return {
        "video_id": video_id,
        "track_id": track_id,
        "frame_idx": frame_idx,
        "timestamp_s": frame_idx / fps,
        "bbox_xyxy": list(bbox),
        "det_score": 0.95,
    }


def test_short_track_stitching_recovers_unique_gap_and_trailing_fragments():
    # Long track 1 moves smoothly at dx=+4 px/frame, missing frame 5 and trailing frame 12.
    long_rows = [
        _row(1, f, (100.0 + 4.0 * f, 200.0, 160.0 + 4.0 * f, 380.0))
        for f in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
    ]
    # Short track 2 fills bracketed gap at frame 5; short track 3 is trailing at frame 12.
    short_gap = [_row(2, 5, (120.0, 200.0, 180.0, 380.0))]
    short_trail = [_row(3, 12, (148.0, 200.0, 208.0, 380.0))]
    # Distant bystander track 4 cannot interfere.
    other_rows = [_row(4, f, (700.0, 200.0, 760.0, 380.0)) for f in range(13)]

    plan = plan_short_track_stitches({1: long_rows, 2: short_gap, 3: short_trail, 4: other_rows})
    assert {(c.short_track_id, c.target_track_id) for c in plan.candidates} == {(2, 1), (3, 1)}
    assert not plan.skipped


def test_short_track_stitching_rejects_overlap_multi_candidate_scale_and_collision():
    long_a = [_row(1, f, (100.0, 200.0, 160.0, 380.0)) for f in (0, 1, 2, 3, 4, 8, 9, 10)]
    long_b = [_row(2, f, (400.0, 200.0, 460.0, 380.0)) for f in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
    # Nearby bystander overlapping frame 5 of short track 10 (IoU > 0.25)
    long_overlap = [_row(3, f, (105.0, 205.0, 165.0, 385.0)) for f in (5, 6, 7, 8, 9, 10)]
    short_overlap = [_row(10, 5, (100.0, 200.0, 160.0, 380.0))]

    plan_overlap = plan_short_track_stitches({1: long_a, 3: long_overlap, 10: short_overlap})
    assert not plan_overlap.candidates
    assert plan_overlap.skipped[0]["stitch_status"] == "overlap_ambiguity"

    # Two competing long tracks near short track 11 -> multiple_candidates
    long_c = [_row(4, f, (430.0, 200.0, 490.0, 380.0)) for f in (0, 1, 2, 3, 4, 8, 9, 10)]
    short_ambig = [_row(11, 6, (415.0, 200.0, 475.0, 380.0))]
    plan_multi = plan_short_track_stitches({2: long_b[:5] + long_b[8:], 4: long_c, 11: short_ambig})
    assert not plan_multi.candidates
    assert plan_multi.skipped[0]["stitch_status"] == "multiple_candidates"

    # Scale mismatch (height 300 vs 180 -> ratio 1.67 > 1.25) -> rejected
    short_scale = [_row(12, 6, (100.0, 140.0, 160.0, 440.0))]
    plan_scale = plan_short_track_stitches({1: long_a, 12: short_scale})
    assert not plan_scale.candidates

    # Two short tracks claiming the same frame on long_a -> frame_collision
    short_c1 = [_row(13, 6, (100.0, 200.0, 160.0, 380.0))]
    short_c2 = [_row(14, 6, (102.0, 200.0, 162.0, 380.0))]
    # Put them slightly offset so they don't trigger same-frame overlap (>0.25) with each other
    short_c2 = [_row(14, 6, (132.0, 200.0, 192.0, 380.0))]
    plan_coll = plan_short_track_stitches({1: long_a, 13: short_c1, 14: short_c2})
    assert not plan_coll.candidates
    assert {s["track_id"] for s in plan_coll.skipped} == {13, 14}


class _ScriptedOCRReader:
    def __init__(self, frame_map: dict[int, str]):
        self.frame_map = frame_map

    def readtext(self, image: np.ndarray, **kwargs):
        # Decode tagged frame index stored in (R=tens, G=ones) of torso center patch.
        h, w = image.shape[:2]
        patch = image[int(h * 0.28) : int(h * 0.48), int(w * 0.25) : int(w * 0.60), :]
        tens = int(round((float(np.median(patch[:, :, 0])) - 30.0) / 20.0))
        ones = int(round((float(np.median(patch[:, :, 1])) - 30.0) / 20.0))
        tag = tens * 10 + ones
        text = self.frame_map.get(tag)
        if not text:
            return []
        box = [[w * 0.3, h * 0.2], [w * 0.7, h * 0.2], [w * 0.7, h * 0.6], [w * 0.3, h * 0.6]]
        return [(box, text, 0.96)]


def test_load_clip_stitches_short_track_runs_ocr_recheck_and_ingests(tmp_path: Path, monkeypatch):
    clip = "99"
    fps = 60.0
    frame_count = 40
    width, height = 320, 240

    inputs_dir = tmp_path / "inputs"
    (inputs_dir / "track" / clip).mkdir(parents=True)
    (inputs_dir / "video").mkdir(parents=True)
    run_dir = tmp_path / "run"
    crops_dir = run_dir / "crops"
    run_dir.mkdir()
    crops_dir.mkdir()

    video_path = inputs_dir / "video" / f"{clip}.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.default_rng(7)
    base_texture = rng.integers(70, 170, (height, width, 3), dtype=np.uint8)
    # Give initial bucket-representative frames (0, 4, 8, ..., 36) sharpest edges so they
    # win initial per-bucket selection, while unsampled mid-bucket frames (2, 6, 14, 18, 22)
    # also pass quality > 0 and get picked by OCR recheck with >= 2-frame spacing.
    for f in range(frame_count):
        if f % 4 == 0:
            frame = base_texture.copy()
        elif f in (2, 6, 14, 18, 22):
            frame = cv2.GaussianBlur(base_texture, (3, 3), 0.7)
        else:
            frame = cv2.GaussianBlur(base_texture, (5, 5), 1.2)
        # Encode frame tag in (B=120, G=ones, R=tens) inside torso center.
        frame[72:90, 66:90, 0] = 120
        frame[72:90, 66:90, 1] = 30 + (f % 10) * 20
        frame[72:90, 66:90, 2] = 30 + (f // 10) * 20
        writer.write(frame)
    writer.release()

    # Track 1 has frames 0..9 and 11..39 (gap at frame 10 filled by short track 2).
    # Track 4 is an overlapping short track at frame 15 that must NOT stitch.
    rows = []
    for f in range(frame_count):
        if f != 10:
            rows.append(_row(1, f, (40.0, 20.0, 120.0, 200.0), fps=fps, video_id=clip))
    rows.append(_row(2, 10, (41.0, 20.0, 121.0, 200.0), fps=fps, video_id=clip))
    for f in (8, 9, 10, 11, 12):
        rows.append(_row(5, f, (200.0, 20.0, 280.0, 200.0), fps=fps, video_id=clip))
    rows.append(_row(4, 15, (205.0, 22.0, 285.0, 202.0), fps=fps, video_id=clip))
    for f in (13, 14, 15, 16, 17):
        rows.append(_row(6, f, (200.0, 20.0, 280.0, 200.0), fps=fps, video_id=clip))

    (inputs_dir / "track" / clip / "tracks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (inputs_dir / "track" / clip / "video_meta.json").write_text(
        json.dumps({"fps": fps, "frame_count": frame_count, "width": width, "height": height}),
        encoding="utf-8",
    )

    # Initial bucket picks (0, 4) read occluded "0"; unsampled recheck frames read "10".
    reader = _ScriptedOCRReader({0: "0", 4: "0", 2: "10", 6: "10", 14: "10", 18: "10", 22: "10"})
    ocr = JerseyNumberExtractor(reader=reader)
    app_ext = AppearanceExtractor(
        encoder=lambda rgb: np.ones(512, dtype=np.float32),
        model_name="unit-test-stitch-v1",
    )

    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=app_ext,
        jersey_extractor=ocr,
    )

    assert len(manifest["stitched_short_tracks"]) == 1
    assert manifest["stitched_short_tracks"][0]["short_track_id"] == 2
    assert manifest["stitched_short_tracks"][0]["target_track_id"] == 1
    assert any(s["track_id"] == 4 for s in manifest["skipped_tracks"])

    seg1 = next(s for s in segments if s.local_track_id == 1)
    assert seg1.observation_count == frame_count
    assert any(obs.frame_idx == 10 for obs in seg1.observations)
    assert manifest["ocr_recheck_segments"]

    # Verify segments can be extracted by DualStreamExtractor (ingest_lal_min_162 contract).
    dual = DualStreamExtractor(crops_dir, jersey_extractor=ocr, appearance_extractor=app_ext)
    feat1 = dual.extract(seg1)
    assert feat1.jersey is not None
    assert feat1.jersey.number == 10
