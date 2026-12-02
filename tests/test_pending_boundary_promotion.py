"""Pending splits must become isolated boundaries, not be silently dropped."""

from app.features.split import ChangePoint, split_track_observations
from run_real_batches import (
    PENDING_BOUNDARY_BUFFER_FRAMES,
    _buffer_pending_change_point,
    _coalesce_change_points,
)


def _change_point(start: int, end: int, reason: str = "insufficient_confirmation") -> ChangePoint:
    return ChangePoint(
        left_frame=start - 1,
        right_frame=end,
        transition_start=start,
        transition_end=end,
        d_step=0.5,
        d_sat=0.5,
        chi2=10.0,
        d_cross=0.6,
        margin=0.3,
        reason=reason,
    )


def _rows(start: int, end: int) -> list[dict]:
    return [{"frame_idx": frame} for frame in range(start, end + 1)]


def test_buffer_pending_change_point_keeps_a_pending_band():
    cp = _change_point(100, 102)
    buffered = _buffer_pending_change_point(cp, track_start_frame=0, track_end_frame=200)
    assert buffered.transition_start == 100 - PENDING_BOUNDARY_BUFFER_FRAMES
    assert buffered.transition_end == 102 + PENDING_BOUNDARY_BUFFER_FRAMES
    assert buffered.reason.startswith("pending_boundary:")


def test_buffer_pending_change_point_clamps_to_track():
    cp = _change_point(4, 5)
    buffered = _buffer_pending_change_point(cp, track_start_frame=0, track_end_frame=10)
    assert buffered.transition_start == 0
    assert buffered.transition_end == 10


def test_coalesce_overlapping_boundaries_into_one_band():
    first = _buffer_pending_change_point(
        _change_point(100, 110), track_start_frame=0, track_end_frame=300
    )
    second = _buffer_pending_change_point(
        _change_point(120, 130), track_start_frame=0, track_end_frame=300
    )
    merged = _coalesce_change_points([first, second])
    assert len(merged) == 1
    assert merged[0].transition_start == first.transition_start
    assert merged[0].transition_end == second.transition_end


def test_split_keeps_pending_band_as_its_own_segment():
    cp = _buffer_pending_change_point(
        _change_point(100, 102),
        track_start_frame=0,
        track_end_frame=200,
    )
    subs = split_track_observations(_rows(0, 200), [cp])
    assert len(subs) == 3
    assert subs[0][-1]["frame_idx"] == cp.transition_start
    assert subs[1][0]["frame_idx"] > cp.transition_start
    assert subs[1][-1]["frame_idx"] < cp.transition_end
    assert subs[2][0]["frame_idx"] >= cp.transition_end
