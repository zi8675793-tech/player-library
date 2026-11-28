"""Regression gate: dual verdicts for a matching-only candidate vs the frozen baseline.

Reads the label-free replay/scoring artifacts produced by ``replay_frozen_gallery``
and ``score_replay_arms`` (MuPNIT) plus the golden test10 A/B scores, verifies their
freeze fingerprints, and reports two independent verdicts:

* ``no_regression`` — the candidate does not regress against the frozen baseline
  on the protected metrics (correct coverage, mixing, worst-game mixing, fragments).
* ``absolute_trial_line`` — the candidate meets the project's pre-registered trial
  thresholds (test10 27/15 bottom lines, MuPNIT coverage/mixing floors).

A missing artifact or a fingerprint mismatch yields ``unverified`` and blocks
promotion; the gate never silently passes on incomplete evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.evaluation.mupnit import file_sha

# Pre-registered protected metrics and trial lines (remediation plan, 2026-11-28).
MUPNIT_CORRECT_COVERAGE_FLOOR = 0.6773
MUPNIT_MIXING_RATE_CEILING = 0.0252
TEST10_27_COVERAGE_PASS = 57
TEST10_27_EXPOSURE_PASS = 50.0
TEST10_15_COVERAGE_PASS = 36
COVERAGE_REGRESSION_TOLERANCE = 0.0005


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _mupnit_block(scores: Path, arm: str) -> dict[str, Any]:
    summary = _read(scores / "summary.json")
    agg = summary["aggregate"][f"{arm}/0.5/all_profiles"]
    worst = summary["metrics"][f"{arm}/0021600457/0.5/all_profiles"]
    return {
        "correct_archive_coverage": agg["correct_archive_coverage"],
        "majority_contamination_rate": agg["majority_contamination_rate"],
        "majority_contaminating_observations": agg["majority_contaminating_observations"],
        "sustained_mixed_profiles": agg["sustained_mixed_profiles"],
        "extra_profiles_for_known_identities": agg["extra_profiles_for_known_identities"],
        "worst_game_correct_coverage": worst["correct_archive_coverage"],
        "worst_game_contamination_rate": worst["majority_contamination_rate"],
        "worst_game_contaminating_observations": worst["majority_contaminating_observations"],
    }


def _test10_block(t3: Path, arm: str) -> dict[str, Any]:
    b = _read(t3 / f"{arm}-B" / "summary.json")["protocol_B"]
    return {
        "target27_correct": b["correct_samples"],
        "target27_exposure_seconds": b["observed_exposure_seconds"],
        "target15_correct": b["player_15_metrics"]["correct_samples"],
        "known_other_observations": b["known_other_observations"],
        "physical_conflicts": b["physical_conflicts"],
        "fragmentation_count": b["fragmentation_count"],
    }


def evaluate(run: Path, baseline_arm: str, candidate_arm: str) -> dict[str, Any]:
    reasons: list[str] = []
    blocks: dict[str, Any] = {}

    scores = run / "scores3"
    freeze_path = run / "prepared3" / "machine-freeze.json"
    if not freeze_path.exists() or not (scores / "summary.json").exists():
        return {"verdict": "unverified", "reasons": ["missing MuPNIT freeze or scores"]}
    freeze = _read(freeze_path)
    if freeze.get("labels_read") is not False:
        return {
            "verdict": "unverified",
            "reasons": ["MuPNIT freeze does not declare labels_read=false"],
        }
    try:
        from app.evaluation.mupnit import verify_files

        verify_files(run / "prepared3", freeze["files"])
    except Exception as exc:  # noqa: BLE001 - report any fingerprint failure as unverified
        return {"verdict": "unverified", "reasons": [f"MuPNIT fingerprint mismatch: {exc}"]}

    try:
        base_mu = _mupnit_block(scores, baseline_arm)
        cand_mu = _mupnit_block(scores, candidate_arm)
        base_t10 = _test10_block(run / "t3" / "test10", baseline_arm)
        cand_t10 = _test10_block(run / "t3" / "test10", candidate_arm)
    except (KeyError, FileNotFoundError) as exc:
        return {"verdict": "unverified", "reasons": [f"missing score artifact: {exc}"]}
    blocks = {
        "mupnit": {"baseline": base_mu, "candidate": cand_mu},
        "test10": {"baseline": base_t10, "candidate": cand_t10},
    }

    # Verdict 1: no regression vs the frozen baseline on protected metrics.
    no_regression = True
    if (
        cand_mu["correct_archive_coverage"]
        < base_mu["correct_archive_coverage"] - COVERAGE_REGRESSION_TOLERANCE
    ):
        no_regression = False
        reasons.append("MuPNIT correct coverage regressed vs baseline")
    if (
        cand_mu["majority_contaminating_observations"]
        > base_mu["majority_contaminating_observations"]
    ):
        no_regression = False
        reasons.append("MuPNIT mixing observations increased vs baseline")
    if (
        cand_mu["worst_game_contaminating_observations"]
        > base_mu["worst_game_contaminating_observations"]
    ):
        no_regression = False
        reasons.append("worst-game mixing increased vs baseline")
    if (
        cand_mu["extra_profiles_for_known_identities"]
        > base_mu["extra_profiles_for_known_identities"]
    ):
        no_regression = False
        reasons.append("extra fragments increased vs baseline")
    if cand_t10["target27_correct"] < base_t10["target27_correct"]:
        no_regression = False
        reasons.append("test10 27 correct samples regressed vs baseline")
    if cand_t10["target15_correct"] < base_t10["target15_correct"]:
        no_regression = False
        reasons.append("test10 15 correct samples regressed vs baseline")
    if cand_t10["known_other_observations"] > base_t10["known_other_observations"]:
        no_regression = False
        reasons.append("test10 known pollution increased vs baseline")

    # Verdict 2: absolute pre-registered trial line.
    absolute = True
    if cand_t10["target27_correct"] < TEST10_27_COVERAGE_PASS:
        absolute = False
        reasons.append(f"test10 27 below trial line {TEST10_27_COVERAGE_PASS}/70")
    if cand_t10["target27_exposure_seconds"] < TEST10_27_EXPOSURE_PASS:
        absolute = False
        reasons.append(f"test10 27 exposure below {TEST10_27_EXPOSURE_PASS}s")
    if cand_t10["target15_correct"] < TEST10_15_COVERAGE_PASS:
        absolute = False
        reasons.append(f"test10 15 below trial line {TEST10_15_COVERAGE_PASS}/48")
    if cand_t10["known_other_observations"] != 0 or cand_t10["physical_conflicts"] != 0:
        absolute = False
        reasons.append("test10 known pollution or physical conflicts non-zero")
    if cand_mu["correct_archive_coverage"] < MUPNIT_CORRECT_COVERAGE_FLOOR:
        absolute = False
        reasons.append(f"MuPNIT correct coverage below floor {MUPNIT_CORRECT_COVERAGE_FLOOR}")
    if cand_mu["majority_contamination_rate"] > MUPNIT_MIXING_RATE_CEILING:
        absolute = False
        reasons.append(f"MuPNIT mixing rate above ceiling {MUPNIT_MIXING_RATE_CEILING}")

    return {
        "verdict": "verified",
        "baseline_arm": baseline_arm,
        "candidate_arm": candidate_arm,
        "no_regression": no_regression,
        "absolute_trial_line": absolute,
        "promotion_allowed": no_regression and absolute,
        "reasons": reasons,
        "blocks": blocks,
        "mupnit_machine_freeze_sha256": file_sha(freeze_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Remediation run directory")
    parser.add_argument("--baseline-arm", default="baseline")
    parser.add_argument("--candidate-arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.run.resolve(), args.baseline_arm, args.candidate_arm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("verdict", "no_regression", "absolute_trial_line", "promotion_allowed")
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
