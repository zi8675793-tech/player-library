"""L2 witness counting: same-clip disjoint blocks are independent witnesses."""

from __future__ import annotations

from dataclasses import dataclass

from app.identity.witness import independent_witness_count


@dataclass(frozen=True)
class _Seg:
    video_id: str
    start_time_s: float
    end_time_s: float


def _seg(video: str, start: float, end: float) -> _Seg:
    return _Seg(video, start, end)


def test_one_segment_is_one_witness():
    assert independent_witness_count([_seg("a", 0.0, 10.0)]) == 1


def test_cross_clip_segments_are_separate_witnesses():
    assert independent_witness_count([_seg("a", 0.0, 5.0), _seg("b", 0.0, 5.0)]) == 2


def test_same_clip_overlap_is_still_one_witness():
    assert independent_witness_count([_seg("a", 0.0, 5.0), _seg("a", 1.0, 6.0)]) == 1


def test_same_clip_disjoint_blocks_are_two_witnesses():
    assert independent_witness_count([_seg("a", 0.0, 5.0), _seg("a", 8.0, 12.0)]) == 2


def test_gap_below_threshold_does_not_create_a_new_witness():
    assert independent_witness_count([_seg("a", 0.0, 5.0), _seg("a", 6.0, 9.0)]) == 1


def test_mixed_clip_blocks_are_counted_per_clip():
    segments = [
        _seg("a", 0.0, 5.0),
        _seg("a", 8.0, 12.0),
        _seg("b", 0.0, 5.0),
    ]
    assert independent_witness_count(segments) == 3
