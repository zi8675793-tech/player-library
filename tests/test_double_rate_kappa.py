"""Analytic agreement examples and reproducible blind double-rating handoff."""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from scripts.build_double_rate_sheet import build_double_rate_sheet, select_double_rate_segments
from scripts.score_blind_audit import cohens_kappa, main, score_payload

VERDICTS = ("clean", "identity_switch", "track_lost", "double_bbox")


def _matrix_payloads(matrix, categories=VERDICTS):
    first, second = [], []
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            for _ in range(count):
                key = {"arm": "baseline", "segment_id": f"segment_{len(first)}"}
                first.append({**key, "verdict": categories[i]})
                second.append({**key, "verdict": categories[j]})
    return {"rows": first}, {"rows": second}


def test_four_class_hand_calculated_matrix():
    # N=12, diagonal=8, margins=(4,3,2,3) on both axes.
    # Four-class: Po=2/3, Pe=38/144 => kappa=29/53.
    # Identity gate collapses to [[6,1],[1,4]]: Pe=74/144 => kappa=23/35.
    first, second = _matrix_payloads([[3, 1, 0, 0], [0, 2, 1, 0], [0, 0, 1, 1], [1, 0, 0, 2]])
    report = score_payload(first, rater2_payload=second)["dual_rater_kappa"]
    four, binary = report["four_class"], report["binary_identity_error"]
    assert report["overlap_n"] == 12
    assert four["kappa"] == round(29 / 53, 4)
    assert four["expected_agreement"] == round(38 / 144, 4)
    assert four["agreement"] == round(2 / 3, 4)
    assert four["agreement_percent"] == round(100 * 2 / 3, 4)
    assert binary["kappa"] == round(23 / 35, 4)
    assert binary["agreement_percent"] == round(100 * 10 / 12, 4)


def test_binary_hand_calculated_matrix():
    # [[3,1],[2,4]]: N=10, Po=7/10, Pe=(4*5+6*5)/100=1/2, kappa=2/5.
    first, second = _matrix_payloads([[3, 1], [2, 4]], VERDICTS[:2])
    report = score_payload(first, rater2_payload=second)["dual_rater_kappa"]
    for name in ("four_class", "binary_identity_error"):
        assert report[name]["n"] == 10
        assert report[name]["kappa"] == 0.4
        assert report[name]["agreement"] == 0.7
        assert report[name]["agreement_percent"] == 70.0
        assert report[name]["expected_agreement"] == 0.5


def test_kappa_degenerate_and_negative_agreement():
    assert cohens_kappa([], [])["kappa"] is None
    constant = cohens_kappa(["clean"] * 3, ["clean"] * 3)
    assert constant["agreement_percent"] == 100.0
    assert constant["kappa"] is None  # Pe=1: undefined, not perfect reliability.
    assert cohens_kappa(["a", "b"], ["b", "a"])["kappa"] == -1.0
    with pytest.raises(ValueError, match="length"):
        cohens_kappa(["clean"], [])


def test_two_arms_with_same_segment_id_are_separate_rating_items():
    first = {
        "rows": [
            {"arm": "baseline", "segment_id": "s", "verdict": "clean"},
            {"arm": "l2g", "segment_id": "s", "verdict": "identity_switch"},
        ]
    }
    second = {
        "rows": [
            {"arm": "baseline", "segment_id": "s", "verdict": "clean"},
            {"arm": "l2g", "segment_id": "s", "verdict": "double_bbox"},
        ]
    }
    report = score_payload(first, rater2_payload=second)
    assert report["schema"] == "blind-audit-score-v1"
    assert report["dual_rater_kappa"]["overlap_n"] == 2
    assert report["dual_rater_kappa"]["four_class"]["agreement_percent"] == 50.0
    assert report["paired_comparison"]["n_pairs"] == 1
    assert report["arms"]["l2g"]["identity_error_count"] == 1
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        score_payload(first, rater2_payload={"s": "clean"})


def _key():
    return [
        {
            "pair_id": "pair_001",
            "slot_1_arm": "baseline",
            "slot_2_arm": "l2g",
            "slot_1_segment_id": "same",
            "slot_2_segment_id": "same",
        }
    ]


def test_paired_wide_and_double_slot_template_align_without_unblinding_rater2():
    first = {
        "rows": [
            {"pair_id": "pair_001", "slot_1_verdict": "clean", "slot_2_verdict": "identity_switch"}
        ]
    }
    second = {
        "rows": [
            {
                "pair_id": "pair_001",
                "slot": "slot_2",
                "segment_id": "same",
                "rater_1_verdict": None,
                "rater_2_verdict": "track_lost",
            },
            {
                "pair_id": "pair_001",
                "slot": "slot_1",
                "segment_id": "same",
                "rater_1_verdict": None,
                "rater_2_verdict": "clean",
            },
        ]
    }
    report = score_payload(first, blinding_key=_key(), rater2_payload=second)
    assert report["dual_rater_kappa"]["overlap_n"] == 2
    assert report["dual_rater_kappa"]["four_class"]["agreement_percent"] == 50.0
    assert report["dual_rater_kappa"]["binary_identity_error"]["kappa"] == 1.0
    assert report["paired_comparison"]["identity_error"]["n01_a_clean_b_err"] == 1


def test_blank_ratings_are_pending_and_never_clean():
    payload = {
        "rows": [
            {
                "pair_id": "pair_001",
                "slot": "slot_1",
                "rater_1_verdict": "clean",
                "rater_2_verdict": "",
            },
            {
                "pair_id": "pair_001",
                "slot": "slot_2",
                "rater_1_verdict": None,
                "rater_2_verdict": "track_lost",
            },
        ]
    }
    report = score_payload(payload, blinding_key=_key(), rater2_payload=payload)
    assert report["arms"]["baseline"]["n"] == 1
    assert report["arms"]["l2g"]["n"] == 0
    assert report["paired_comparison"]["n_pairs"] == 0
    assert report["dual_rater_kappa"]["overlap_n"] == 0
    assert report["dual_rater_kappa"]["four_class"]["agreement_percent"] is None


@pytest.mark.parametrize("verdict", ["cleen", "None", 0, False])
def test_invalid_verdicts_are_rejected(verdict):
    with pytest.raises(ValueError, match="verdict"):
        score_payload({"rows": [{"arm": "baseline", "segment_id": "s", "verdict": verdict}]})


def test_duplicate_ratings_and_mismatched_plans_are_rejected():
    row = {"arm": "baseline", "segment_id": "s", "verdict": "clean"}
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        score_payload({"rows": [row, row]})
    with pytest.raises(ValueError, match="plan_sha256"):
        score_payload(
            {"plan_sha256": "a", "rows": [row]}, rater2_payload={"plan_sha256": "b", "rows": [row]}
        )


def test_legacy_cli_keeps_schema_and_optional_rater2(tmp_path, monkeypatch):
    first, second = _matrix_payloads([[3, 1], [2, 4]], VERDICTS[:2])
    for name, payload in (("r1", first), ("r2", second)):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    out = tmp_path / "report.json"
    argv = ["score_blind_audit.py", "--verdicts", str(tmp_path / "r1.json"), "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    assert main() == 0
    before = json.loads(out.read_text())
    assert before["dual_rater_kappa"] is None
    monkeypatch.setattr("sys.argv", [*argv, "--rater2", str(tmp_path / "r2.json")])
    assert main() == 0
    after = json.loads(out.read_text())
    assert after["dual_rater_kappa"]["four_class"]["kappa"] == 0.4
    assert {k: v for k, v in after.items() if k != "dual_rater_kappa"} == {
        k: v for k, v in before.items() if k != "dual_rater_kappa"
    }


def _paired_plan(n=79):
    return [
        {
            "pair_id": f"pair_{i:03d}",
            "clip": "3",
            "track": i,
            "rule_bucket": "unknown",
            "dual_rater": False,
            "slot_1": {"segment_id": f"3_{i}_0"},
            "slot_2": {"segment_id": f"3_{i}_0"},
        }
        for i in range(1, n + 1)
    ]


@pytest.mark.parametrize("pairs", [30, 79, 151])
def test_fixed_seed_sample_is_reproducible_and_respects_floor(pairs):
    source = _paired_plan(pairs)
    frozen = json.dumps(source)
    selected = select_double_rate_segments(source)
    assert selected == select_double_rate_segments(list(reversed(source)))
    if 2 * pairs > len(selected):
        assert selected != select_double_rate_segments(source, seed=123)
    assert len(selected) == max(60, math.ceil(2 * pairs * 0.2))
    assert len({(r["pair_id"], r["slot"]) for r in selected}) == len(selected)
    assert json.dumps(source) == frozen


def test_small_or_duplicate_sampling_population_is_rejected():
    with pytest.raises(ValueError, match="60"):
        select_double_rate_segments(_paired_plan(29))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        select_double_rate_segments(_paired_plan() + [_paired_plan()[0]])


def test_artifacts_are_byte_reproducible_hash_bound_and_blank(tmp_path):
    source = tmp_path / "paired-sample-plan.json"
    source.write_text(json.dumps(_paired_plan()))
    before = source.read_bytes()
    first, second = tmp_path / "run-one", tmp_path / "run-two"
    build_double_rate_sheet(source, first)
    build_double_rate_sheet(source, second)
    for filename in (
        "double-rate-plan.json",
        "double-rate-plan.sha256",
        "contact-sheets.csv",
        "verdicts-template.json",
    ):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    plan = json.loads((first / "double-rate-plan.json").read_text())
    digest = hashlib.sha256((first / "double-rate-plan.json").read_bytes()).hexdigest()
    assert (first / "double-rate-plan.sha256").read_text().split()[0] == digest
    assert plan["source_plan"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert plan["sampling"]["population_segments"] == 158
    assert plan["sampling"]["selected_segments"] == 60
    assert plan["missing_contact_sheets"] == 60
    template = json.loads((first / "verdicts-template.json").read_text())
    assert template["plan_sha256"] == digest
    assert len(template["rows"]) == 60
    assert all(
        r["rater_1_verdict"] is None and r["rater_2_verdict"] is None for r in template["rows"]
    )
    assert all("arm" not in r for r in plan["rows"])
    assert source.read_bytes() == before
    # Completed fixture data exercises the exact generated format without human scoring.
    for i, row in enumerate(template["rows"]):
        row["rater_1_verdict"] = row["rater_2_verdict"] = VERDICTS[i % 4]
    keys = [
        {
            "pair_id": r["pair_id"],
            "slot_1_arm": "baseline",
            "slot_2_arm": "l2g",
            "slot_1_segment_id": r["slot_1"]["segment_id"],
            "slot_2_segment_id": r["slot_2"]["segment_id"],
        }
        for r in _paired_plan()
    ]
    report = score_payload(template, blinding_key=keys, rater2_payload=template)
    assert report["dual_rater_kappa"]["overlap_n"] == 60
    assert report["dual_rater_kappa"]["four_class"]["kappa"] == 1.0
    with pytest.raises(FileExistsError):
        build_double_rate_sheet(source, first)
