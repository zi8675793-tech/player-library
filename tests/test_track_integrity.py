"""Mechanism and pipeline-integration tests for the opt-in R3 oscillation deferral."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import run_real_batches as pipeline
from app.features.appearance import AppearanceExtractor
from app.features.jersey_number import JerseyNumberExtractor
from app.features.track_integrity import (
    GLYPH_CONFUSABLE_PAIRS,
    detect_identity_oscillation,
)


def _reads(pairs: list[tuple[int, int, float]]) -> list[tuple[int, int | None, float]]:
    return [(frame, number, conf) for frame, number, conf in pairs]


def test_two_full_alternations_trigger():
    reads = _reads([(0, 5, 0.9), (30, 15, 0.9), (60, 5, 0.9), (90, 15, 0.9), (120, 5, 0.9)])
    evidence = detect_identity_oscillation(reads)
    assert evidence is not None
    assert evidence["pair"] == [5, 15]
    assert evidence["transitions"] == 4
    assert evidence["glyph_confusable"] is False


def test_single_clean_switch_does_not_trigger():
    # R2 territory: one transition, however many reads on each side.
    reads = _reads(
        [(0, 2, 0.9), (20, 2, 0.9), (40, 2, 0.9), (60, 77, 0.9), (80, 77, 0.9), (100, 77, 0.9)]
    )
    assert detect_identity_oscillation(reads) is None


def test_one_occurrence_each_does_not_trigger():
    reads = _reads([(0, 5, 0.9), (30, 15, 0.9), (60, 5, 0.9)])
    assert detect_identity_oscillation(reads) is None


def test_reads_below_default_conf_min_are_ignored():
    # Same alternation as the positive case but at 0.82 < 0.85 default.
    reads = _reads([(0, 5, 0.82), (30, 15, 0.82), (60, 5, 0.82), (90, 15, 0.82)])
    assert detect_identity_oscillation(reads) is None
    assert detect_identity_oscillation(reads, conf_min=0.80) is not None


def test_same_number_never_triggers():
    reads = _reads([(f * 20, 23, 0.95) for f in range(10)])
    assert detect_identity_oscillation(reads) is None


def test_glyph_confusable_pair_excluded_by_default():
    reads = _reads([(0, 2, 0.95), (30, 7, 0.95), (60, 2, 0.95), (90, 7, 0.95)])
    assert frozenset((2, 7)) in GLYPH_CONFUSABLE_PAIRS
    assert detect_identity_oscillation(reads) is None
    evidence = detect_identity_oscillation(reads, exclude_glyph_confusable=False)
    assert evidence is not None and evidence["glyph_confusable"] is True


def test_three_numbers_pick_most_transitions_pair():
    reads = _reads(
        [
            (0, 5, 0.9),
            (20, 15, 0.9),
            (40, 5, 0.9),
            (60, 15, 0.9),
            (80, 5, 0.9),
            (100, 23, 0.9),
            (120, 23, 0.9),
        ]
    )
    evidence = detect_identity_oscillation(reads)
    assert evidence is not None
    assert evidence["pair"] == [5, 15]
    assert evidence["transitions"] == 4


def test_unreadable_crops_do_not_break_alternation():
    reads: list[tuple[int, int | None, float]] = [
        (0, 5, 0.9),
        (10, None, 0.0),
        (20, 15, 0.9),
        (30, None, 0.0),
        (40, 5, 0.9),
        (50, 15, 0.9),
    ]
    evidence = detect_identity_oscillation(reads)
    assert evidence is not None and evidence["transitions"] == 3


def test_empty_and_short_inputs_pass():
    assert detect_identity_oscillation([]) is None
    assert detect_identity_oscillation(_reads([(0, 5, 0.9)])) is None


class _ScriptedOCRReader:
    """Reads a frame tag encoded in the torso patch (R=tens, G=ones)."""

    def __init__(self, frame_map: dict[int, str]):
        self.frame_map = frame_map

    def readtext(self, image: np.ndarray, **kwargs):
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


def _row(track_id: int, frame_idx: int, bbox, *, fps: float, video_id: str) -> dict:
    return {
        "video_id": video_id,
        "track_id": track_id,
        "frame_idx": frame_idx,
        "timestamp_s": frame_idx / fps,
        "bbox_xyxy": list(bbox),
        "det_score": 0.95,
    }


def _build_oscillating_clip(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    """One 100-frame track whose OCR alternates 5 -> 15 -> 5 -> 15."""
    clip = "97"
    fps = 30.0
    frame_count = 100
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
    rng = np.random.default_rng(11)
    base_texture = rng.integers(70, 170, (height, width, 3), dtype=np.uint8)
    for f in range(frame_count):
        frame = base_texture.copy() if f % 4 == 0 else cv2.GaussianBlur(base_texture, (5, 5), 1.2)
        # Frame tag: tens=f//10, ones=f%10 (same encoding as the stitch tests).
        frame[72:90, 66:90, 0] = 120
        frame[72:90, 66:90, 1] = 30 + (f % 10) * 20
        frame[72:90, 66:90, 2] = 30 + (f // 10) * 20
        writer.write(frame)
    writer.release()

    rows = [
        _row(1, f, (40.0, 20.0, 120.0, 200.0), fps=fps, video_id=clip) for f in range(frame_count)
    ]
    (inputs_dir / "track" / clip / "tracks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (inputs_dir / "track" / clip / "video_meta.json").write_text(
        json.dumps({"fps": fps, "frame_count": frame_count, "width": width, "height": height}),
        encoding="utf-8",
    )
    return inputs_dir, run_dir, crops_dir, clip


def _oscillating_reader() -> _ScriptedOCRReader:
    # Bucket representatives are multiples of 4; alternate 5/15 every ~24 frames
    # so the dense detection timeline shows >= 2 transitions with >= 2 reads each.
    frame_map = {}
    for f in range(100):
        block = f // 24  # 0,1,2,3
        frame_map[f] = "5" if block % 2 == 0 else "15"
    return _ScriptedOCRReader(frame_map)


def test_load_clip_default_off_is_unchanged(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_oscillating_clip(tmp_path)
    ocr = JerseyNumberExtractor(reader=_oscillating_reader())
    app_ext = AppearanceExtractor(
        encoder=lambda rgb: np.ones(512, dtype=np.float32),
        model_name="unit-test-oscillation-v1",
    )
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip, run_dir, crops_dir, appearance_extractor=app_ext, jersey_extractor=ocr
    )
    assert segments, "default path must keep producing segments"
    assert any(s.local_track_id == 1 for s in segments)
    assert "oscillation_deferred_tracks" not in manifest
    assert not any(
        s.get("reason") == "oscillating_identity_deferred" for s in manifest["skipped_tracks"]
    )


def test_load_clip_flag_on_defers_oscillating_track(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_oscillating_clip(tmp_path)
    ocr = JerseyNumberExtractor(reader=_oscillating_reader())
    app_ext = AppearanceExtractor(
        encoder=lambda rgb: np.ones(512, dtype=np.float32),
        model_name="unit-test-oscillation-v1",
    )
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=app_ext,
        jersey_extractor=ocr,
        defer_identity_oscillation=True,
    )
    assert not any(s.local_track_id == 1 for s in segments)
    deferred = manifest["oscillation_deferred_tracks"]
    assert len(deferred) == 1
    assert deferred[0]["track_id"] == 1
    assert deferred[0]["pair"] == [5, 15]
    assert deferred[0]["transitions"] >= 2
    entry = next(
        s for s in manifest["skipped_tracks"] if s.get("reason") == "oscillating_identity_deferred"
    )
    assert entry["track_id"] == 1
    assert entry["observation_count"] == 100
