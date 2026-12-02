"""CPU tests: deterministic evidence and the real SAMURAI adapter's API boundary."""

from pathlib import Path

import numpy as np
import pytest

from app.features.dual_stream import TrackletSegment, TrackObservation
from app.features.track_drift import (
    FrameCrop,
    SamuraiDriftScorer,
    StubDriftScorer,
)


def segment(frames=(10, 11, 12)):
    observations = tuple(TrackObservation("clip", 6, f, f / 30, (2, 2, 6, 8), 0.9) for f in frames)
    return TrackletSegment(
        f"clip_6_{frames[0]}",
        "clip",
        6,
        frames[0],
        frames[-1],
        frames[0] / 30,
        frames[-1] / 30,
        len(frames),
        observations,
    )


def test_stub_preserves_frame_order_and_rejects_incomplete_inputs():
    seg = segment()
    crops = {f: np.zeros((6, 4, 3), np.uint8) for f in (12, 10, 11)}
    assert StubDriftScorer({12: 1, 10: 0, 11: 0.5}).score(seg, crops) == (0, 0.5, 1)
    with pytest.raises(ValueError, match="frame"):
        StubDriftScorer([0, 0, 0]).score(seg, {10: crops[10]})


@pytest.mark.parametrize("scores", [[0, 1], [0, float("nan"), 1], [-0.1, 0, 1], [0, 0, 1.1]])
def test_stub_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        StubDriftScorer(scores).score(
            segment(), {f: np.zeros((6, 4, 3), np.uint8) for f in (10, 11, 12)}
        )


class Predictor:
    samurai_mode = True

    def __init__(self):
        self.prompts = []
        self.states = []

    def init_state(self, video_path, **kwargs):
        from PIL import Image

        paths = sorted(Path(video_path).glob("*.jpg"))
        state = [np.asarray(Image.open(path)) for path in paths]
        self.states.append(state)
        return state

    def add_new_points_or_box(self, state, *, box, frame_idx, obj_id):
        assert frame_idx == 0
        self.prompts.append(tuple(box))

    def propagate_in_video(self, state):
        for i, rgb in enumerate(state):
            mask = np.zeros(rgb.shape[:2], np.float32)
            # A mask that exactly fills the box, then empty termination.
            if i == 0:
                mask[2:8, 2:6] = 1
            yield i, [1], mask[None, None]


def test_samurai_is_lazy_uses_two_fresh_forward_windows_and_full_frame_geometry():
    predictor = Predictor()
    calls = []

    def factory(*args, **kwargs):
        calls.append(args)
        return predictor

    scorer = SamuraiDriftScorer("unused.pt", predictor_factory=factory)
    assert calls == []
    crops = {f: FrameCrop(np.zeros((10, 10, 3), np.uint8), (2, 2, 6, 8)) for f in (10, 11, 12)}
    assert scorer.score(segment(), crops) == (1, 0, 1)
    assert len(calls) == 1
    assert len(predictor.states) == 2
    assert predictor.prompts == [(2, 2, 6, 8)] * 2
    assert set(scorer.last_masks) == {10, 11, 12}
    scorer.score(segment(), crops)
    assert len(calls) == 1


def test_samurai_crop_paths_are_placed_in_original_box_coordinates(tmp_path):
    from PIL import Image

    path = tmp_path / "crop.png"
    Image.fromarray(np.zeros((6, 4, 3), np.uint8)).save(path)
    scorer = SamuraiDriftScorer("unused.pt", predictor_factory=lambda *a, **k: Predictor())
    assert scorer.score(segment((10,)), {10: path}) == (0,)
    assert scorer.last_masks[10].shape == (8, 6)


def test_samurai_load_failure_is_explicit_and_no_stub_fallback():
    def broken(*a, **k):
        raise ImportError("SAMURAI is absent")

    scorer = SamuraiDriftScorer("missing.pt", predictor_factory=broken)
    with pytest.raises(RuntimeError, match="load") as exc:
        scorer.score(segment((10,)), {10: np.zeros((6, 4, 3), np.uint8)})
    assert isinstance(exc.value.__cause__, ImportError)


def test_samurai_rejects_plain_sam2_and_missing_propagation():
    predictor = Predictor()
    predictor.samurai_mode = False
    scorer = SamuraiDriftScorer("unused", predictor_factory=lambda *a, **k: predictor)
    with pytest.raises(RuntimeError, match="SAMURAI mode"):
        scorer.score(segment((10,)), {10: np.zeros((6, 4, 3), np.uint8)})
    predictor.samurai_mode = True
    predictor.propagate_in_video = lambda state: iter(())
    with pytest.raises(RuntimeError, match="inference"):
        scorer.score(segment((10,)), {10: np.zeros((6, 4, 3), np.uint8)})


def test_remote_cli_scores_only_selected_boundary_windows_and_keeps_db_read_only(
    tmp_path, monkeypatch
):
    import json
    import sqlite3
    import sys
    from dataclasses import asdict

    import cv2

    import app.features.track_drift as drift

    selected = segment((10, 11, 12, 13, 14))
    db_path = tmp_path / "frozen.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE dual_stream_segments (match_id TEXT, segment_id TEXT, segment_json TEXT)"
        )
        conn.execute(
            "INSERT INTO dual_stream_segments VALUES (?, ?, ?)",
            ("match", selected.segment_id, json.dumps(asdict(selected))),
        )
    original_bytes = db_path.read_bytes()
    video_root = tmp_path / "video"
    video_root.mkdir()
    writer = cv2.VideoWriter(
        str(video_root / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (16, 16)
    )
    for _ in range(15):
        writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    checkpoint = tmp_path / "stub.pt"
    checkpoint.write_bytes(b"not a real model")
    calls = []

    class Scorer:
        def __init__(self, *args, **kwargs):
            self.anchor_frame = None

        def score(self, seg, crops):
            calls.append([o.frame_idx for o in seg.observations])
            self.last_masks = {f: np.zeros((16, 16), bool) for f in crops}
            self.last_boxes = {o.frame_idx: o.bbox_xyxy for o in seg.observations}
            return tuple(0.9 for _ in seg.observations)

    monkeypatch.setattr(drift, "SamuraiDriftScorer", Scorer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "track_drift",
            "--db",
            str(db_path),
            "--match-id",
            "match",
            "--video-root",
            str(video_root),
            "--segments",
            selected.segment_id,
            "--window-frames",
            "2",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(tmp_path / "run"),
        ],
    )
    drift._remote_main()
    assert calls == [[10, 11], [13, 14]]
    output = json.loads((tmp_path / "run" / "drift-scores.json").read_text())
    assert output["schema"] == "samurai-drift-v1" and output["labels_read"] is False
    assert [item["frame_idx"] for item in output["segments"][0]["frames"]] == [10, 11, 13, 14]
    assert db_path.read_bytes() == original_bytes
    assert (tmp_path / "run" / "handoff.txt").exists()
    with pytest.raises(FileExistsError):
        drift._remote_main()
