"""Unit and entry-point tests for the GTA-style single-track splitter adapter.

The mechanism tests use synthetic embeddings; the entry-point tests run the
real ``load_clip`` wiring on a tiny generated clip.  No labels are read.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import run_real_batches as pipeline
from app.features.appearance import AppearanceExtractor
from app.features.gta_split import find_gta_suspects, resolve_gta_suspect, split_track_gta
from app.features.jersey_number import JerseyNumberExtractor
from app.features.split import split_track_observations

_DIM = 512


def _basis() -> tuple[np.ndarray, np.ndarray]:
    first = np.zeros(_DIM, dtype=np.float64)
    second = np.zeros(_DIM, dtype=np.float64)
    first[0] = 1.0
    second[1] = 1.0
    return first, second


def _appearance_extractor() -> AppearanceExtractor:
    first, second = _basis()

    def encoder(rgb: np.ndarray) -> np.ndarray:
        patch = rgb[10:16, 10:16]
        return second if float(patch[..., 0].mean()) > float(patch[..., 2].mean()) else first

    return AppearanceExtractor(encoder=encoder, model_name="unit-test-gta-appearance")


class _TagOCR:
    """Reads a jersey number from a solid BGR tag at the crop's top-left."""

    def extract(self, rgb: np.ndarray, **_kwargs):
        number = int(round(float(np.median(rgb[2:6, 2:6, 0]))))
        if number <= 0:
            return _Prediction(None, 0.0)
        return _Prediction(number, 0.95)


class _Prediction:
    def __init__(self, number, confidence):
        self.number = number
        self.confidence = confidence


def _crop(*, side: str, number: int | None = None, size: int = 40) -> np.ndarray:
    crop = np.full((size, size, 3), 100, dtype=np.uint8)
    color = (255, 0, 0) if side == "left" else (0, 0, 255)
    crop[10:16, 10:16] = color
    if number is not None:
        crop[2:6, 2:6] = (0, 0, number)
    return crop


def _crops(spec: list[tuple[int, str, int | None]]) -> list[tuple[int, np.ndarray, float]]:
    return [(frame, _crop(side=side, number=number), 0.9) for frame, side, number in spec]


def _rows(frames: range) -> list[dict]:
    return [
        {
            "frame_idx": frame,
            "timestamp_s": frame / 60.0,
            "bbox_xyxy": [40.0, 20.0, 120.0, 200.0],
            "det_score": 0.95,
        }
        for frame in frames
    ]


def test_verified_ocr_switch_splits_with_isolated_transition():
    spec = [
        (frame, "left" if frame < 30 else "right", 27 if frame < 30 else 15) for frame in range(60)
    ]
    suspects = find_gta_suspects(
        _crops(spec),
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )
    assert len(suspects) == 1 and suspects[0].switch_count == 1

    plan = resolve_gta_suspect(
        suspects[0],
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )
    assert plan.verdict == "verified_ocr"
    assert plan.deferred is False
    assert plan.left.dominant_number == 27
    assert plan.right.dominant_number == 15
    assert plan.change_point is not None
    assert plan.transition_start < plan.transition_end

    subsegments = split_track_observations(_rows(range(60)), [plan.change_point])
    assert len(subsegments) == 3
    assert [row["frame_idx"] for row in subsegments[1]] == [29, 30]


def test_same_number_does_not_veto_strong_appearance_switch():
    spec = [(frame, "left" if frame < 30 else "right", 27) for frame in range(60)]
    suspect = find_gta_suspects(
        _crops(spec),
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )[0]
    plan = resolve_gta_suspect(
        suspect,
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )
    assert plan.verdict == "verified_appearance"
    assert plan.change_point is not None
    assert "gta_same_number_overridden" in plan.reason


def test_recursive_multi_switch_splits_each_boundary():
    spec = []
    for frame in range(90):
        if frame < 30:
            side, number = "left", 27
        elif frame < 60:
            side, number = "right", 15
        else:
            side, number = "left", 9
        spec.append((frame, side, number))
    plans = split_track_gta(
        _crops(spec),
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(90),
    )
    verified = [plan for plan in plans if plan.change_point is not None and not plan.deferred]
    assert len(verified) == 2
    assert {plan.left.dominant_number for plan in verified} >= {27, 15}
    assert all(plan.verdict in {"verified_ocr", "verified_appearance"} for plan in verified)


def test_ping_pong_track_is_deferred():
    spec = []
    for frame in range(60):
        block = frame // 20  # left, right, left
        spec.append((frame, "left" if block != 1 else "right", 27))
    suspects = find_gta_suspects(
        _crops(spec),
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )
    assert len(suspects) == 1
    assert suspects[0].switch_count >= 2
    plan = resolve_gta_suspect(
        suspects[0],
        appearance_extractor=_appearance_extractor(),
        jersey_extractor=_TagOCR(),
        track_frames=range(60),
    )
    assert plan.verdict == "deferred_oscillation"
    assert plan.deferred is True
    assert plan.change_point is None


def test_uniform_track_has_no_suspect():
    spec = [(frame, "left", 27) for frame in range(60)]
    assert (
        find_gta_suspects(
            _crops(spec),
            appearance_extractor=_appearance_extractor(),
            jersey_extractor=_TagOCR(),
            track_frames=range(60),
        )
        == []
    )


def test_too_few_crops_per_cluster_is_noise_only():
    spec = [
        (frame, "left" if frame < 2 else "right", 27 if frame < 2 else 15) for frame in range(4)
    ]
    assert (
        find_gta_suspects(
            _crops(spec),
            appearance_extractor=_appearance_extractor(),
            jersey_extractor=_TagOCR(),
            track_frames=range(4),
        )
        == []
    )


class _NoTextReader:
    def readtext(self, image: np.ndarray, **_kwargs):
        return []


def _build_split_clip(tmp_path: Path, *, blocks: tuple[str, ...]) -> tuple[Path, Path, Path, str]:
    """One generated track whose appearance changes across ``blocks``."""
    clip = "96"
    fps = 30.0
    frame_count = 120
    width, height = 320, 240
    inputs_dir = tmp_path / "inputs"
    (inputs_dir / "track" / clip).mkdir(parents=True)
    (inputs_dir / "video").mkdir(parents=True)
    run_dir = tmp_path / "run"
    crops_dir = run_dir / "crops"
    run_dir.mkdir()
    crops_dir.mkdir()

    rng = np.random.default_rng(7)
    base = rng.integers(60, 180, (height, width, 3), dtype=np.uint8)
    video_path = inputs_dir / "video" / f"{clip}.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    block_size = frame_count // len(blocks)
    for frame_index in range(frame_count):
        frame = base.copy()
        block = min(len(blocks) - 1, frame_index // block_size)
        color = (255, 0, 0) if blocks[block] == "left" else (0, 0, 255)
        frame[100:120, 60:90] = color
        writer.write(frame)
    writer.release()

    rows = [
        {
            "video_id": clip,
            "track_id": 1,
            "frame_idx": frame,
            "timestamp_s": frame / fps,
            "bbox_xyxy": [40.0, 20.0, 120.0, 200.0],
            "det_score": 0.95,
        }
        for frame in range(frame_count)
    ]
    (inputs_dir / "track" / clip / "tracks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    (inputs_dir / "track" / clip / "video_meta.json").write_text(
        json.dumps({"fps": fps, "frame_count": frame_count, "width": width, "height": height}),
        encoding="utf-8",
    )
    return inputs_dir, run_dir, crops_dir, clip


def _clip_appearance_extractor() -> AppearanceExtractor:
    first, second = _basis()
    mixture = 0.64 * first + float(np.sqrt(1.0 - 0.64**2)) * second

    def encoder(rgb: np.ndarray) -> np.ndarray:
        patch = rgb[80:100, 20:50]
        return mixture if float(patch[..., 0].mean()) > float(patch[..., 2].mean()) else first

    return AppearanceExtractor(encoder=encoder, model_name="unit-test-gta-clip")


def test_load_clip_explicit_off_keeps_single_segment(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_split_clip(tmp_path, blocks=("left", "right"))
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
        gta_split=False,
    )
    assert len(segments) == 1
    assert manifest["track_splits"] == []
    assert "gta_split" not in manifest


def test_load_clip_default_is_enabled(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_split_clip(tmp_path, blocks=("left", "right"))
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
    )
    assert len([segment for segment in segments if segment.local_track_id == 1]) >= 2
    assert manifest["gta_split"][0]["plan"].verdict == "verified_appearance"


def test_load_clip_flag_on_adds_verified_split(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_split_clip(tmp_path, blocks=("left", "right"))
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
        gta_split=True,
    )
    track_segments = [segment for segment in segments if segment.local_track_id == 1]
    assert len(track_segments) >= 2
    assert manifest["gta_split"]
    plan = manifest["gta_split"][0]["plan"]
    assert plan.verdict == "verified_appearance"
    assert manifest["transition_segments"]
    assert any(
        "gta_appearance_switch" in cp.reason for cp in manifest["track_splits"][0]["change_points"]
    )


def test_load_clip_flag_on_recursively_splits_ping_pong_track(tmp_path: Path, monkeypatch):
    inputs_dir, run_dir, crops_dir, clip = _build_split_clip(
        tmp_path, blocks=("left", "right", "left", "right")
    )
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
        gta_split=True,
    )
    track_segments = [segment for segment in segments if segment.local_track_id == 1]
    assert len(track_segments) >= 3
    assert not [
        item
        for item in manifest["skipped_tracks"]
        if item.get("reason") == "gta_ambiguous_switch_deferred"
    ]
    assert len(manifest["gta_split"][0]["plans"]) >= 2


def test_merge_keeps_existing_cut_and_rejects_duplicate():
    from app.features.gta_split import merge_gta_change_point

    existing = [_change_point(288, 289, "teleport_split")]
    assert merge_gta_change_point(existing, _change_point(78, 81, "gta_appearance_switch")) is True
    assert [(cp.transition_start, cp.transition_end) for cp in existing] == [(78, 81), (288, 289)]
    assert merge_gta_change_point(existing, _change_point(80, 83, "gta_appearance_switch")) is False
    assert [(cp.transition_start, cp.transition_end) for cp in existing] == [(78, 81), (288, 289)]


def _change_point(start: int, end: int, reason: str):
    from app.features.split import ChangePoint

    return ChangePoint(
        left_frame=start,
        right_frame=end,
        transition_start=start,
        transition_end=end,
        d_step=0.3,
        d_sat=0.0,
        chi2=0.0,
        d_cross=0.3,
        margin=0.2,
        reason=reason,
    )


def test_unusable_refine_crop_is_skipped_not_fatal():
    from app.features.gta_split import _encode_crops

    class _BadOnSecond(AppearanceExtractor):
        def __init__(self):
            super().__init__(encoder=lambda rgb: np.ones(_DIM), model_name="unit-test-bad-crop")
            self.calls = 0

        def extract(self, rgb, **_kwargs):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("No usable appearance image")
            return super().extract(rgb, **_kwargs)

    crops = [
        (0, _crop(side="left"), 1.0),
        (1, _crop(side="right"), 1.0),
        (2, _crop(side="left"), 1.0),
    ]
    samples = _encode_crops(
        crops,
        appearance_extractor=_BadOnSecond(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
    )
    assert [sample.frame for sample in samples] == [0, 2]
