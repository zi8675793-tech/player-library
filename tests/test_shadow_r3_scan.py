"""Unit tests for the R3 oscillating-track shadow predicate."""

from __future__ import annotations

from scripts.shadow_r3_scan import r3_verdict, sample_frames


def _reads(pairs: list[tuple[int, int | None, float]]) -> list[dict]:
    return [{"frame": f, "number": n, "confidence": c} for f, n, c in pairs]


def test_two_full_alternations_trigger() -> None:
    verdict = r3_verdict(_reads([(0, 15, 0.9), (20, 27, 0.9), (40, 15, 0.9), (60, 27, 0.9)]))
    assert verdict["triggered"] is True
    assert verdict["best"]["pair"] == [15, 27]
    assert verdict["best"]["transitions"] == 3


def test_single_flip_does_not_trigger() -> None:
    verdict = r3_verdict(_reads([(0, 15, 0.9), (20, 15, 0.9), (40, 27, 0.9), (60, 27, 0.9)]))
    assert verdict["triggered"] is False


def test_one_read_each_does_not_trigger() -> None:
    verdict = r3_verdict(_reads([(0, 15, 0.9), (20, 27, 0.9)]))
    assert verdict["triggered"] is False


def test_low_confidence_reads_are_ignored() -> None:
    verdict = r3_verdict(
        _reads([(0, 15, 0.9), (20, 27, 0.5), (40, 15, 0.9), (60, 27, 0.5), (80, 15, 0.9)])
    )
    assert verdict["triggered"] is False
    assert verdict["strong_reads"] == 3


def test_one_number_never_alternates() -> None:
    verdict = r3_verdict(_reads([(0, 15, 0.9), (20, 15, 0.9), (40, 15, 0.9)]))
    assert verdict["triggered"] is False
    assert verdict["distinct_strong_numbers"] == 1


def test_strict_arm_requires_high_confidence() -> None:
    reads = _reads([(0, 15, 0.86), (20, 27, 0.86), (40, 15, 0.82), (60, 27, 0.82)])
    strict = r3_verdict(reads, conf_min=0.85, min_transitions=3)
    assert strict["triggered"] is False
    assert r3_verdict(reads)["triggered"] is True


def test_three_way_loop_picks_most_transitions() -> None:
    reads = _reads(
        [(0, 15, 0.9), (20, 27, 0.9), (40, 15, 0.9), (60, 30, 0.9), (80, 15, 0.9), (100, 27, 0.9)]
    )
    verdict = r3_verdict(reads)
    assert verdict["triggered"] is True
    assert verdict["best"]["transitions"] >= 3


def test_sample_frames_never_invents_rows() -> None:
    rows = {0, 5, 12, 30, 47, 60, 75, 90, 100}
    frames = sample_frames(0, 100, rows, max_samples=6, min_step=12)
    assert set(frames) <= rows
    assert frames[0] == 0 and frames[-1] == 100
    assert len(frames) <= 6


def test_sample_frames_respects_min_step_on_short_tracks() -> None:
    rows = set(range(0, 61, 2))
    frames = sample_frames(0, 60, rows, max_samples=41, min_step=12)
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    assert gaps and min(gaps) >= 12
