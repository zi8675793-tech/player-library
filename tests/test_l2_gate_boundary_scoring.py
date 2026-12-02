"""L2 gate scoring: boundary-touching change points are not interior switches."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_l2_physical_gate.py"
_spec = importlib.util.spec_from_file_location("eval_l2_physical_gate", _SCRIPT)
assert _spec and _spec.loader
_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gate)
partition_change_points = _gate.partition_change_points
scoring_change_points = _gate.scoring_change_points


def _cp(start: int, end: int) -> dict[str, int]:
    return {"transition_start": start, "transition_end": end}


def test_change_point_at_segment_start_is_boundary() -> None:
    # 52_1_168: CP 156-168 ends exactly at segment start 168.
    overlapping, interior, boundary = partition_change_points(
        [_cp(156, 168)], start=168, end=299, margin=15
    )
    assert len(overlapping) == 1
    assert interior == []
    assert boundary == [_cp(156, 168)]


def test_change_point_at_segment_end_is_boundary() -> None:
    # 123_1_11: CP 50-52 starts exactly at segment end 50.
    _, interior, boundary = partition_change_points([_cp(50, 52)], start=11, end=50, margin=15)
    assert interior == []
    assert boundary == [_cp(50, 52)]


def test_interior_change_point_stays_scorable() -> None:
    # 17_9_0 would need a CP well inside 0-299.
    _, interior, boundary = partition_change_points([_cp(147, 182)], start=0, end=299, margin=15)
    assert interior == [_cp(147, 182)]
    assert boundary == []


def test_zero_margin_scores_every_overlap() -> None:
    _, interior, boundary = partition_change_points([_cp(156, 168)], start=168, end=299, margin=0)
    assert interior == [_cp(156, 168)]
    assert boundary == []


def test_positive_keeps_boundary_change_point() -> None:
    boundary_cp = _cp(39, 40)
    overlapping, interior, _ = partition_change_points([boundary_cp], start=40, end=137, margin=15)
    assert interior == []
    assert scoring_change_points("positive", overlapping, interior) == [boundary_cp]


def test_negative_drops_boundary_change_point() -> None:
    boundary_cp = _cp(211, 215)
    overlapping, interior, _ = partition_change_points([boundary_cp], start=0, end=211, margin=15)
    assert interior == []
    assert scoring_change_points("negative", overlapping, interior) == []
