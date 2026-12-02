"""Tests for Module 3: paired McNemar blind audit, boundary sampling, and kappa."""

from __future__ import annotations

import pytest

from app.evaluation.blind_audit import (
    build_paired_audit_plan,
    cohens_kappa,
    mcnemar_exact,
    score_blind_verdicts,
    select_observation_positions,
)


def test_boundary_dense_sampling_covers_head_and_tail_closely() -> None:
    positions = select_observation_positions(100, boundary_dense=True)
    assert positions[0] == 0
    assert positions[-1] == 99
    assert len([p for p in positions if p <= 10]) >= 3
    assert len([p for p in positions if p >= 89]) >= 3


def test_mcnemar_exact_and_cohens_kappa() -> None:
    res = mcnemar_exact(n01=3, n10=0)
    assert res["n_discordant"] == 3
    assert res["p_value_exact"] == pytest.approx(0.25, abs=1e-6)

    kap = cohens_kappa(
        ["clean", "clean", "identity_switch", "double_bbox"],
        ["clean", "clean", "identity_switch", "clean"],
    )
    assert kap["agreement"] == 0.75
    assert 0.4 < kap["kappa"] < 0.7


def test_paired_plan_stratifies_rules_and_blinds_slots() -> None:
    rows_a = [
        {
            "segment_id": f"3_{i}_0",
            "clip": "3",
            "track": i,
            "player_id": f"p{i}",
            "player_name": f"{i}",
            "jersey_number": i,
            "start_frame": 0,
            "end_frame": 50,
            "frames": set(range(50)),
            "duration_s": 1.0,
            "n_obs": 50,
            "l2_rule": "unsplit",
        }
        for i in range(4)
    ]
    rows_b = [
        {**rows_a[0], "l2_rule": "role_separation"},
        {**rows_a[1], "l2_rule": "number_timeline"},
        {**rows_a[2], "l2_rule": "physical_gap"},
        {**rows_a[3], "l2_rule": "unsplit"},
    ]
    plan, key = build_paired_audit_plan(
        rows_a, rows_b, arm_a="baseline", arm_b="l2g", target_n=4, seed=42, dual_rater_fraction=0.25
    )
    assert len(plan) == 4
    assert {item["rule_bucket"] for item in plan} == {
        "role_separation",
        "number_timeline",
        "physical_gap",
        "unsplit",
    }
    assert sum(1 for item in plan if item["dual_rater"]) == 1
    assert len(key) == 4


def test_score_blind_verdicts_separates_double_bbox_from_identity_error() -> None:
    base = {"s1": "clean", "s2": "double_bbox", "s3": "clean"}
    cand = {"s1": "identity_switch", "s2": "double_bbox", "s3": "clean"}
    r2 = {"s1": "identity_switch", "s2": "double_bbox", "s3": "clean"}
    out = score_blind_verdicts(
        arm_a_verdicts=base,
        arm_b_verdicts=cand,
        arm_a_name="baseline",
        arm_b_name="l2g",
        rater2_verdicts=r2,
    )
    assert out["arms"]["baseline"]["identity_error_rate"] == 0.0
    assert out["arms"]["baseline"]["upstream_double_bbox_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["arms"]["l2g"]["identity_error_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["paired_comparison"]["identity_error"]["n01_a_clean_b_err"] == 1
    assert out["paired_comparison"]["identity_error"]["n10_a_err_b_clean"] == 0
    assert out["dual_rater_kappa"]["four_class"]["kappa"] == 1.0
