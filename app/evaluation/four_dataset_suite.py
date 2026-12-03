"""Unified four-dataset evaluation aggregator and report generator.

Aggregates verified evaluation outputs across:
1. test10 (GT-join purity, optional 70-denom benchmark, optional paired blind audit)
2. 162-clip local corpus (GT-join purity, corpus coverage, hard conflicts)
3. 224-clip cross-game corpus (GT-join purity, corpus completeness check, hard conflicts)
4. MuPNIT 5 games (per-game + pooled box-level scoring, plus two-stage L2 gate)

Missing or partial datasets are explicitly marked BLOCKED or PENDING rather than
interpolated or omitted silently.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_purity_card(
    name: str,
    purity_report: dict[str, Any] | None,
    *,
    expected_clips: int | None = None,
    observed_clips: int | None = None,
    coverage_target: float | None = None,
    extra_notes: list[str] | None = None,
) -> dict[str, Any]:
    notes = list(extra_notes or [])
    if purity_report is None:
        return {
            "dataset": name,
            "status": "PENDING",
            "reason": "no evaluation report provided",
            "notes": notes,
        }

    corpus = purity_report.get("corpus") or {}
    seg = purity_report.get("labeled_segment_level") or {}
    obs = purity_report.get("labeled_observation_level") or {}
    conflicts = purity_report.get("hard_conflicts") or {}
    conflict_counts = conflicts.get("counts") if isinstance(conflicts, dict) else None
    all_conflicts_ok = conflicts.get("all_passed") if isinstance(conflicts, dict) else None

    status = "PASS"
    reason = "complete"
    if (
        expected_clips is not None
        and observed_clips is not None
        and observed_clips < expected_clips
    ):
        status = "BLOCKED"
        reason = f"incomplete clips ({observed_clips}/{expected_clips})"
    elif all_conflicts_ok is False:
        status = "FAIL"
        reason = "hard conflicts > 0"
    elif coverage_target is not None:
        obs_cov = corpus.get("observation_assignment_rate")
        seg_cov = corpus.get("segment_assignment_rate")
        metric = obs_cov if obs_cov is not None else seg_cov
        if metric is not None and metric < coverage_target:
            notes.append(f"coverage {metric:.1%} < target {coverage_target:.1%}")

    return {
        "dataset": name,
        "status": status,
        "reason": reason,
        "corpus": {
            "match_id": corpus.get("match_id"),
            "segments": corpus.get("segments"),
            "assigned_segments": corpus.get("assigned_segments"),
            "segment_assignment_rate": corpus.get("segment_assignment_rate"),
            "observations": corpus.get("observations"),
            "assigned_observations": corpus.get("assigned_observations"),
            "observation_assignment_rate": corpus.get("observation_assignment_rate"),
            "active_profiles": corpus.get("active_profiles"),
            "database_sha256": corpus.get("database_sha256"),
        },
        "recall_and_coverage": {
            "labeled_tracks": seg.get("labeled_tracks"),
            "labeled_seg_coverage": seg.get("labeled_coverage"),
            "labeled_obs_coverage": obs.get("labeled_obs_coverage"),
            "one_to_one_seg_recall": seg.get("one_to_one_recall_against_labeled"),
            "one_to_one_obs_recall": obs.get("one_to_one_obs_recall_against_labeled"),
        },
        "accuracy_and_purity": {
            "seg_purity": seg.get("purity"),
            "obs_purity": obs.get("purity"),
            "one_to_one_seg_accuracy": seg.get("one_to_one_accuracy"),
            "one_to_one_obs_accuracy": obs.get("one_to_one_accuracy"),
            "strict_mixed_profiles": seg.get("strict_mixed_profiles"),
            "extra_profiles": seg.get("extra_profiles"),
            "mixed_pairs_seg": seg.get("mixed_pairs"),
            "split_pairs_seg": seg.get("split_pairs"),
        },
        "hard_conflicts": {
            "all_passed": all_conflicts_ok,
            "counts": conflict_counts,
        },
        "notes": notes,
    }


def _evaluate_mupnit_card(
    mupnit_summary: dict[str, Any] | None,
    *,
    run_name: str,
    threshold: float = 0.5,
    policy: str = "all_profiles",
) -> dict[str, Any]:
    if mupnit_summary is None:
        return {
            "dataset": "mupnit_5games",
            "status": "PENDING",
            "reason": "mupnit suite score summary not provided",
        }
    pooled_key = f"{run_name}/pooled/{threshold}/{policy}"
    pooled = (mupnit_summary.get("pooled") or {}).get(pooled_key)
    if pooled is None:
        return {
            "dataset": "mupnit_5games",
            "status": "PENDING",
            "reason": f"run {run_name!r} absent in mupnit summary",
        }
    per_game: dict[str, Any] = {}
    games = mupnit_summary.get("games") or []
    metrics = mupnit_summary.get("metrics") or {}
    hard_conflicts = mupnit_summary.get("hard_conflicts") or {}
    conflicts_ok = True
    for game in games:
        m = metrics.get(f"{run_name}/{game}/{threshold}/{policy}") or {}
        hc = hard_conflicts.get(f"{run_name}/{game}")
        if isinstance(hc, dict) and hc.get("all_passed") is False:
            conflicts_ok = False
        per_game[game] = {
            "truth_observations": m.get("truth_observations"),
            "archive_coverage": m.get("archive_coverage"),
            "correct_archive_coverage": m.get("correct_archive_coverage"),
            "archive_precision": m.get("archive_precision"),
            "majority_contamination_rate": m.get("majority_contamination_rate"),
            "strict_mixed_profiles": m.get("strict_mixed_profiles"),
            "fragmented_gt_identities": m.get("fragmented_gt_identities"),
            "extra_profiles_for_known_identities": m.get("extra_profiles_for_known_identities"),
            "hard_conflicts_passed": hc.get("all_passed") if isinstance(hc, dict) else None,
        }

    status = (
        "PASS"
        if conflicts_ok and len(per_game) == 5
        else ("FAIL" if not conflicts_ok else "BLOCKED")
    )
    return {
        "dataset": "mupnit_5games",
        "run": run_name,
        "iou_threshold": threshold,
        "policy": policy,
        "status": status,
        "reason": "complete (5 games)"
        if len(per_game) == 5
        else f"partial ({len(per_game)}/5 games)",
        "machine_freeze_sha256": mupnit_summary.get("machine_freeze_sha256"),
        "pooled": pooled,
        "per_game": per_game,
    }


def build_four_dataset_report(
    *,
    title: str,
    test10_purity: dict[str, Any] | None = None,
    test10_benchmark70: dict[str, Any] | None = None,
    test10_blind_audit: dict[str, Any] | None = None,
    test10_no_leak_weights: bool = False,
    lal_purity: dict[str, Any] | None = None,
    lal_observed_clips: int | None = None,
    okc_purity: dict[str, Any] | None = None,
    okc_observed_clips: int | None = None,
    mupnit_summary: dict[str, Any] | None = None,
    mupnit_run_name: str = "l2g",
    l2_gate_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the unified four-dataset report dictionary."""
    test10_notes = []
    if not test10_no_leak_weights:
        test10_notes.append(
            "test10 entered ReID fine-tuning; 70-denominator formal score requires no-leak weights"
        )
    test10_card = _evaluate_purity_card(
        "test10",
        test10_purity,
        expected_clips=10,
        observed_clips=10 if test10_purity else None,
        extra_notes=test10_notes,
    )
    if test10_benchmark70 is not None:
        test10_card["benchmark_70"] = test10_benchmark70
    if test10_blind_audit is not None:
        test10_card["paired_blind_audit"] = test10_blind_audit

    lal_card = _evaluate_purity_card(
        "lal_min_162",
        lal_purity,
        expected_clips=162,
        observed_clips=lal_observed_clips,
    )
    okc_card = _evaluate_purity_card(
        "okc_den_224",
        okc_purity,
        expected_clips=224,
        observed_clips=okc_observed_clips,
    )
    mupnit_card = _evaluate_mupnit_card(mupnit_summary, run_name=mupnit_run_name)

    gate_card = None
    if l2_gate_summary is not None:
        gate_card = {
            "positive_n": l2_gate_summary.get("positive_n"),
            "negative_n": l2_gate_summary.get("negative_n"),
            "excluded_segments": l2_gate_summary.get("excluded_segments", []),
            "policy_sha256": l2_gate_summary.get("policy_sha256"),
            "stage1_candidate_generation": l2_gate_summary.get("stage1_candidate_generation"),
            "stage2_arbitration": {
                k: v
                for k, v in (l2_gate_summary.get("stage2_arbitration") or {}).items()
                if k != "arbiter_misses"
            },
            "arbiter_miss_ids": [
                m.get("segment_id")
                for m in (l2_gate_summary.get("stage2_arbitration") or {}).get("arbiter_misses", [])
            ],
            "positive_rules": l2_gate_summary.get("positive_rules"),
        }

    cards = {
        "test10": test10_card,
        "lal_min_162": lal_card,
        "okc_den_224": okc_card,
        "mupnit_5games": mupnit_card,
    }
    complete_count = sum(1 for c in cards.values() if c["status"] == "PASS")
    return {
        "schema": "four-dataset-report-v1",
        "title": title,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ready_datasets": complete_count,
        "total_datasets": 4,
        "all_four_ready": complete_count == 4,
        "datasets": cards,
        "l2_two_stage_gate": gate_card,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "—"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of the four-dataset evaluation report."""
    lines = [
        f"# {report['title']}",
        "",
        f"- Generated UTC: `{report['generated_at_utc']}`",
        f"- Ready datasets: **{report['ready_datasets']}/{report['total_datasets']}** (`all_four_ready={report['all_four_ready']}`)",
        "",
        "## 1. Four-Dataset Matrix",
        "",
        "| Dataset | Status | Corpus Coverage (Seg / Obs) | GT Recall (1-to-1 Obs) | GT Purity / Precision (Obs) | Hard Conflicts | Reason / Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    ds = report["datasets"]
    for key in ("test10", "lal_min_162", "okc_den_224"):
        card = ds[key]
        if card["status"] == "PENDING":
            lines.append(f"| {key} | PENDING | — | — | — | — | {card['reason']} |")
            continue
        corp = card["corpus"]
        rec = card["recall_and_coverage"]
        acc = card["accuracy_and_purity"]
        hc = card["hard_conflicts"]
        cov_str = f"{_fmt_pct(corp.get('segment_assignment_rate'))} / {_fmt_pct(corp.get('observation_assignment_rate'))}"
        hc_str = (
            "PASS (0)"
            if hc.get("all_passed")
            else ("FAIL" if hc.get("all_passed") is False else "—")
        )
        lines.append(
            f"| {key} | {card['status']} | {cov_str} | "
            f"{_fmt_pct(rec.get('one_to_one_obs_recall'))} | "
            f"{_fmt_pct(acc.get('obs_purity'))} (1-to-1 {_fmt_pct(acc.get('one_to_one_obs_accuracy'))}) | "
            f"{hc_str} | {card['reason']} |"
        )

    mup = ds["mupnit_5games"]
    if mup["status"] == "PENDING":
        lines.append(f"| mupnit_5games | PENDING | — | — | — | — | {mup['reason']} |")
    else:
        p = mup["pooled"]
        lines.append(
            f"| mupnit_5games (`{mup['run']}`) | {mup['status']} | "
            f"{_fmt_pct(p.get('archive_coverage'))} (obs) | "
            f"{_fmt_pct(p.get('correct_archive_coverage'))} | "
            f"{_fmt_pct(p.get('archive_precision'))} (contam {_fmt_pct(p.get('majority_contamination_rate'))}) | "
            f"{'PASS' if mup['status'] == 'PASS' else mup['status']} | {mup['reason']} |"
        )

    if mup.get("per_game"):
        lines.extend(
            [
                "",
                "## 2. MuPNIT Per-Game Breakdown (Separated)",
                "",
                "| Game | Truth Obs | Correct Coverage (Recall) | Archive Precision | Contamination | Strict Mixed Profiles | Fragmented IDs |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for game, gm in sorted(mup["per_game"].items()):
            lines.append(
                f"| {game} | {gm['truth_observations']} | "
                f"{_fmt_pct(gm['correct_archive_coverage'])} | "
                f"{_fmt_pct(gm['archive_precision'])} | "
                f"{_fmt_pct(gm['majority_contamination_rate'])} | "
                f"{gm['strict_mixed_profiles']} | {gm['fragmented_gt_identities']} |"
            )

    gate = report.get("l2_two_stage_gate")
    if gate:
        s1 = gate["stage1_candidate_generation"]
        s2 = gate["stage2_arbitration"]
        lines.extend(
            [
                "",
                "## 3. L2 Two-Stage Switch Recall Gate",
                "",
                f"- Scope: `{gate['positive_n']}` positives / `{gate['negative_n']}` negatives (excluded={gate['excluded_segments']})",
                f"- **Stage 1 (Candidate Generation)**: `{s1['candidate_tp']}/{gate['positive_n']}` ({_fmt_pct(s1['candidate_recall'])}), FP=`{s1['candidate_fp']}`, zero-candidate misses=`{s1['zero_candidate_misses']}`",
                f"- **Stage 2 (SwitchArbiter)**: `{s2['tp']}/{s1['candidate_tp']}` ({_fmt_pct(s2['arbiter_conditional_recall'])}), end-to-end=`{s2['tp']}/{gate['positive_n']}` ({_fmt_pct(s2['end_to_end_recall'])}), FP=`{s2['fp']}`, arbiter misses=`{gate['arbiter_miss_ids']}`",
            ]
        )

    blind = ds["test10"].get("paired_blind_audit")
    if blind:
        lines.extend(["", "## 4. Blind Visual Audit (Identity Error vs Upstream Double-BBox)", ""])
        for arm_name, arm_stats in blind.get("arms", {}).items():
            lines.append(
                f"- **{arm_name}** (n={arm_stats['n']}): identity_precision=`{_fmt_pct(arm_stats['identity_precision'])}` "
                f"(id_err=`{arm_stats['identity_error_count']}/{arm_stats['n']}`={_fmt_pct(arm_stats['identity_error_rate'])}, 95% CI `{arm_stats['identity_error_wilson_95ci']}`), "
                f"upstream `double_bbox`=`{arm_stats['upstream_double_bbox_count']}/{arm_stats['n']}` ({_fmt_pct(arm_stats['upstream_double_bbox_rate'])})"
            )
        pc = blind.get("paired_comparison", {}).get("identity_error") or {}
        if pc:
            lines.append(
                f"- **Paired McNemar (identity_error)**: pairs=`{blind['paired_comparison']['n_pairs']}`, "
                f"discordant=`{pc['n01_a_clean_b_err']}:{pc['n10_a_err_b_clean']}`, exact p=`{pc['p_value_exact']}`"
            )
        if blind.get("dual_rater_kappa"):
            lines.append(f"- **Dual-rater kappa**: `{json.dumps(blind['dual_rater_kappa'])}`")

    return "\n".join(lines) + "\n"
