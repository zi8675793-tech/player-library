"""Unit tests for the read-only shadow change-point diagnostic."""

from __future__ import annotations

import numpy as np

from scripts.shadow_change_points import evaluate_candidate


def _record(
    frame: int, vec: np.ndarray, sat: float, number: int | None = None, conf: float = 0.0
) -> dict:
    hist = np.full(16, 0.5, dtype=np.float32)
    return {
        "frame": frame,
        "emb": vec.astype(np.float32),
        "sat": sat,
        "hist": hist,
        "quality": 0.9,
        "number": number,
        "confidence": conf,
    }


def _unit(*values: float) -> np.ndarray:
    vec = np.asarray(values, dtype=np.float32)
    return vec / float(np.linalg.norm(vec))


def _shifted_records() -> list[dict]:
    left = [_unit(1.0, 0.0) for _ in range(4)]
    right = [_unit(0.0, 1.0) for _ in range(4)]
    sats = [40.0] * 4 + [120.0] * 4
    return [_record(100 + 5 * i, left[i] if i < 4 else right[i - 4], sats[i]) for i in range(8)]


def test_appearance_shift_fires_on_clean_boundary() -> None:
    records = _shifted_records()
    result = evaluate_candidate(
        records,
        3,
        track_start=100,
        track_end=135,
        eff_subsegment=15,
        obs_left=4,
        obs_right=4,
    )
    assert result["triggers"]["appearance_shift"]["fired"] is True
    assert result["triggers"]["global_sat_shift"]["fired"] is True
    assert result["gate_skipped"] is False
    assert result["d_cross"] > 0.9


def test_same_confirmed_ocr_closes_the_gate_without_saturation_override() -> None:
    records = _shifted_records()
    for rec in records:
        rec["number"] = 15
        rec["confidence"] = 0.95
        rec["sat"] = 60.0
    result = evaluate_candidate(
        records,
        3,
        track_start=100,
        track_end=135,
        eff_subsegment=15,
        obs_left=4,
        obs_right=4,
    )
    assert result["same_confirmed_ocr"] is True
    assert result["gate_open"] is False
    assert result["triggers"]["appearance_shift"]["fired"] is False
    assert result["triggers"]["global_sat_shift"]["fired"] is False


def test_saturation_override_reopens_gate_despite_same_ocr() -> None:
    records = _shifted_records()
    for rec in records:
        rec["number"] = 15
        rec["confidence"] = 0.95
    result = evaluate_candidate(
        records,
        3,
        track_start=100,
        track_end=135,
        eff_subsegment=15,
        obs_left=4,
        obs_right=4,
    )
    assert result["same_confirmed_ocr"] is True
    assert result["d_sat_win"] >= 65.0
    assert result["gate_open"] is True


def test_failed_conditions_are_reported_for_weak_step() -> None:
    records = _shifted_records()
    records[3]["emb"] = records[3]["emb"] * 0.5 + records[4]["emb"] * 0.5
    records[3]["emb"] = records[3]["emb"] / float(np.linalg.norm(records[3]["emb"]))
    records[4]["emb"] = records[4]["emb"] * 0.5 + records[3]["emb"] * 0.5
    records[4]["emb"] = records[4]["emb"] / float(np.linalg.norm(records[4]["emb"]))
    result = evaluate_candidate(
        records,
        3,
        track_start=100,
        track_end=135,
        eff_subsegment=15,
        obs_left=4,
        obs_right=4,
    )
    assert result["triggers"]["appearance_shift"]["fired"] is False
    assert "d_step" in result["triggers"]["appearance_shift"]["failed"]


def test_gate_skip_flags_edge_candidates() -> None:
    records = _shifted_records()
    result = evaluate_candidate(
        records,
        0,
        track_start=100,
        track_end=135,
        eff_subsegment=15,
        obs_left=1,
        obs_right=7,
    )
    assert result["gate_skipped"] is True
