"""Tests for the R3 trigger-review tooling (frame plan + strip composer)."""

from __future__ import annotations

import numpy as np

from scripts.build_r3_review import CROP_HEIGHT, FOOTER, HEADER, compose_strip
from scripts.plan_r3_review import MAX_FRAMES, pick_frames


def _track(reads: list[tuple[int, int | None, float]], start: int, end: int) -> dict:
    return {
        "start_frame": start,
        "end_frame": end,
        "reads": [
            {"frame": frame, "number": number, "confidence": conf} for frame, number, conf in reads
        ],
    }


def test_pick_frames_keeps_both_numbers_and_bounds() -> None:
    track = _track(
        [(10, 3, 0.81), (20, 5, 0.92), (30, 3, 0.88), (40, 5, 0.85), (50, 3, 0.79)],
        start=0,
        end=60,
    )
    frames = pick_frames(track, [3, 5])
    numbers = {item["number"] for item in frames if item["number"] is not None}
    assert numbers == {3, 5}
    assert len(frames) <= MAX_FRAMES
    assert frames[0]["frame"] == 0
    assert frames[-1]["frame"] == 60


def test_pick_frames_prefers_strongest_read_per_number() -> None:
    track = _track([(5, 7, 0.80), (9, 7, 0.95), (15, 2, 0.90), (22, 2, 0.84)], start=0, end=30)
    frames = pick_frames(track, [2, 7])
    assert 9 in [f["frame"] for f in frames]
    assert 15 in [f["frame"] for f in frames]


def test_pick_frames_ignores_unreadable_reads() -> None:
    track = _track([(5, None, 0.10), (9, 4, 0.90)], start=0, end=20)
    frames = pick_frames(track, [4, 9])
    assert [f["frame"] for f in frames] == [0, 9, 20]


def test_compose_strip_geometry_and_missing_crop() -> None:
    entry = {
        "clip": "9",
        "track": 1,
        "pair": [3, 5],
        "transitions": 2,
        "d_cross": 0.05,
        "frames": [
            {"frame": 1, "number": 3, "conf": 0.9},
            {"frame": 2, "number": 5, "conf": 0.8},
            {"frame": 3, "number": None, "conf": None},
        ],
    }
    crops = {
        1: np.zeros((100, 40, 3), dtype=np.uint8),
        2: np.full((200, 80, 3), 120, dtype=np.uint8),
    }
    strip = compose_strip(crops, entry)
    assert strip.shape[0] == HEADER + CROP_HEIGHT + FOOTER
    assert strip.shape[1] > 0
