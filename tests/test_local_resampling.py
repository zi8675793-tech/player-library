"""Tests for bounded, deterministic gap-driven sampling."""

from app.features.local_resampling import select_gap_samples


def _candidate(frame, quality=1.0):
    return quality, frame, None, None, 0


def test_fills_gaps_once_with_fixed_budget_and_machine_candidates():
    pool = [_candidate(i) for i in range(101)]
    chosen, triggers = select_gap_samples([0, 100], pool, max_extra=3, midpoint_radius=0)
    assert [item[1] for item in chosen] == [50, 25, 75]
    assert [(t["left"], t["right"]) for t in triggers] == [(0, 100), (0, 50), (50, 100)]
    assert select_gap_samples([0, 100], list(reversed(pool)), max_extra=3, midpoint_radius=0) == (
        chosen,
        triggers,
    )


def test_short_gap_empty_pool_and_quality_guard():
    assert select_gap_samples([0, 23], [_candidate(12)]) == ([], [])
    assert select_gap_samples([0, 100], [_candidate(50, 0)]) == ([], [])
    assert select_gap_samples([0, 100], [_candidate(50)], max_extra=0) == ([], [])


def test_uses_only_existing_intermediate_frames_and_prefers_quality_near_midpoint():
    chosen, _ = select_gap_samples(
        [0, 100],
        [_candidate(-1), _candidate(49, 0.8), _candidate(52, 0.9), _candidate(101)],
        max_extra=1,
    )
    assert [item[1] for item in chosen] == [52]
