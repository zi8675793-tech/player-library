#!/usr/bin/env python
"""Offline L2 gate: apply the real SwitchArbiter to the frozen 16-positive set.

Labels are used only after the decision, for scoring.  No inference, no model
forward pass.  The 16/55 manifest is the frozen list; the published GTA gate
uses the 51 usable clean segments, which is a negative-only subset.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.features.switch_arbiter import SwitchArbiter, split_candidate_from_change_point  # noqa: E402

_TELEPORT = re.compile(r"teleport_split:frames=(\d+),dist=([\d.]+),iou=([\d.]+),vel=([\d.]+)")
_GAP = re.compile(r"gap_split:frames=(\d+),dist=([\d.]+),iou=([\d.]+),d_cos=([\d.]+)")


def _parse_physical(reason: str) -> dict[str, Any]:
    match = _TELEPORT.search(reason)
    if match:
        gap, distance, iou, _ = (float(value) for value in match.groups())
        return {
            "physical_kind": "teleport",
            "physical_gap_frames": int(gap),
            "physical_distance_px": distance,
            "physical_iou": iou,
        }
    match = _GAP.search(reason)
    if match:
        gap, distance, iou, _ = (float(value) for value in match.groups())
        return {
            "physical_kind": "gap",
            "physical_gap_frames": int(gap),
            "physical_distance_px": distance,
            "physical_iou": iou,
        }
    return {}


def partition_change_points(
    change_points: list[dict[str, Any]], start: int, end: int, margin: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split change points into overlapping, interior, and boundary-touching.

    A change point that merely touches a segment boundary is the split that
    created that boundary, not a switch inside the segment.
    """
    overlapping = [
        cp
        for cp in change_points
        if cp["transition_end"] >= start and cp["transition_start"] <= end
    ]
    if margin <= 0:
        interior = list(overlapping)
    else:
        interior = [
            cp
            for cp in overlapping
            if cp["transition_start"] >= start + margin and cp["transition_end"] <= end - margin
        ]
    boundary = [cp for cp in overlapping if cp not in interior]
    return overlapping, interior, boundary


def scoring_change_points(
    label: str, overlapping: list[dict[str, Any]], interior: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Positives are boundary switches; negatives are penalised only inside.

    A positive segment is bounded by the switch that defines it, so the change
    point may touch its start or end.  A negative segment is supposed to have
    no switch, so only a change point fully inside it is a false split; one
    that merely touches a boundary belongs to the adjacent segment.
    """
    return overlapping if label == "positive" else interior


def _as_change_point(cp: dict[str, Any]) -> SimpleNamespace:
    reason = str(cp.get("reason", "") or "")
    support = cp.get("ocr_support")
    if support is None:
        support = int(float(cp.get("ocr_purity", 0.0) or 0.0))
    return SimpleNamespace(
        transition_start=int(cp.get("transition_start", 0)),
        transition_end=int(cp.get("transition_end", 0)),
        d_cross=float(cp.get("d_cross", 0.0) or 0.0),
        left_number=cp.get("left_number"),
        ocr_support=int(support),
        right_number=cp.get("right_number"),
        left_number_source=cp.get("left_number_source"),
        right_number_source=cp.get("right_number_source"),
        reason=reason,
        left_role=cp.get("left_role"),
        right_role=cp.get("right_role"),
        left_team=cp.get("left_team"),
        right_team=cp.get("right_team"),
        **_parse_physical(reason),
    )


def _load_excluded_segments(exclude_segments: list[str], audit_jsons: list[str]) -> set[str]:
    excluded = {s.strip() for s in exclude_segments if s.strip()}
    for path_str in audit_jsons:
        payload = json.loads(Path(path_str).read_text(encoding="utf-8"))
        decision = payload.get("audit_decision") or payload
        item = payload.get("item") or payload
        if (
            decision.get("action") == "exclude_from_negative_set"
            or decision.get("status") == "invalid_as_negative"
        ):
            if item.get("segment_id"):
                excluded.add(str(item["segment_id"]))
        for sid in payload.get("excluded_segments", []):
            excluded.add(str(sid))
    return excluded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--games-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--boundary-margin",
        type=int,
        default=0,
        help="ignore change points within this many frames of a segment boundary; 0 scores all overlaps",
    )
    parser.add_argument(
        "--exclude-segment",
        action="append",
        default=[],
        help="Exclude audited invalid negative segment_id (repeatable), e.g. 40_8_0",
    )
    parser.add_argument(
        "--audit-exclusion-json",
        action="append",
        default=[],
        help="Audit JSON marking invalid negative segments to exclude (repeatable)",
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    excluded = _load_excluded_segments(args.exclude_segment, args.audit_exclusion_json)
    games_root = Path(args.games_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arbiter = SwitchArbiter()
    rows: list[dict[str, Any]] = []

    for label, items in (("positive", manifest["positives"]), ("negative", manifest["negatives"])):
        for item in items:
            if label == "negative" and item["segment_id"] in excluded:
                continue
            video, track, start = (int(part) for part in item["segment_id"].split("_"))
            end = int(item["end"])
            payload = json.loads(
                (games_root / item["game"] / f"input-{video}.json").read_text(encoding="utf-8")
            )
            track_entry = next(
                (entry for entry in payload.get("track_splits", []) if entry["track_id"] == track),
                None,
            )
            change_points = [] if track_entry is None else track_entry.get("change_points", [])
            overlapping, interior, boundary = partition_change_points(
                change_points, start, end, args.boundary_margin
            )
            scorable = scoring_change_points(label, overlapping, interior)
            decisions = [
                arbiter.decide(
                    split_candidate_from_change_point(
                        _as_change_point(cp), video_id=str(video), track_id=track
                    )
                )
                for cp in scorable
            ]
            accepted = [decision for decision in decisions if decision.outcome == "accepted"]
            pending_or_rejected = [
                decision for decision in decisions if decision.outcome != "accepted"
            ]
            rows.append(
                {
                    "label": label,
                    "game": item["game"],
                    "segment_id": item["segment_id"],
                    "start": start,
                    "end": end,
                    "overlapping_cp_count": len(overlapping),
                    "interior_cp_count": len(interior),
                    "boundary_cp_count": len(boundary),
                    "scorable_cp_count": len(scorable),
                    "accepted_cp_count": len(accepted),
                    "accepted_rules": "|".join(decision.rule for decision in accepted),
                    "pending_rules": "|".join(decision.rule for decision in pending_or_rejected),
                    "decision_outcomes": "|".join(decision.outcome for decision in decisions),
                    "candidate_reasons": "|".join(str(cp.get("reason", "")) for cp in scorable),
                }
            )
            print(
                json.dumps(
                    {
                        "case": item["segment_id"],
                        "label": label,
                        "scorable_candidates": len(scorable),
                        "accepted": len(accepted),
                        "rules": [decision.rule for decision in accepted],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    positives = [row for row in rows if row["label"] == "positive"]
    negatives = [row for row in rows if row["label"] == "negative"]
    candidate_tp = sum(row["scorable_cp_count"] > 0 for row in positives)
    candidate_fp = sum(row["scorable_cp_count"] > 0 for row in negatives)
    tp = sum(row["accepted_cp_count"] > 0 for row in positives)
    fp = sum(row["accepted_cp_count"] > 0 for row in negatives)

    def has_physical(row: dict[str, Any]) -> bool:
        return any(rule.startswith("physical_") for rule in row["accepted_rules"].split("|"))

    physical_tp = sum(has_physical(row) for row in positives)
    physical_fp = sum(has_physical(row) for row in negatives)
    per_game: dict[str, Any] = {}
    for game in sorted({row["game"] for row in rows}):
        g_pos = [row for row in positives if row["game"] == game]
        g_neg = [row for row in negatives if row["game"] == game]
        g_cand_tp = sum(row["scorable_cp_count"] > 0 for row in g_pos)
        g_tp = sum(row["accepted_cp_count"] > 0 for row in g_pos)
        g_fp = sum(row["accepted_cp_count"] > 0 for row in g_neg)
        per_game[game] = {
            "positive_n": len(g_pos),
            "negative_n": len(g_neg),
            "candidate_tp": g_cand_tp,
            "tp": g_tp,
            "fp": g_fp,
        }

    pending_rule_counts = Counter(
        rule for row in positives for rule in row["pending_rules"].split("|") if rule
    )
    summary = {
        "purpose": "offline two-stage L2 gate (candidate generation + SwitchArbiter); labels only used for scoring",
        "boundary_margin": args.boundary_margin,
        "excluded_segments": sorted(excluded),
        "policy": arbiter.policy.to_dict(),
        "policy_sha256": arbiter.policy.sha256(),
        "positive_n": len(positives),
        "negative_n": len(negatives),
        "stage1_candidate_generation": {
            "candidate_tp": candidate_tp,
            "candidate_fp": candidate_fp,
            "candidate_recall": candidate_tp / len(positives) if positives else 0.0,
            "candidate_fpr": candidate_fp / len(negatives) if negatives else 0.0,
            "zero_candidate_misses": [
                row["segment_id"] for row in positives if row["scorable_cp_count"] == 0
            ],
        },
        "stage2_arbitration": {
            "tp": tp,
            "fp": fp,
            "arbiter_conditional_recall": tp / candidate_tp if candidate_tp else 0.0,
            "arbiter_conditional_fpr": fp / candidate_fp if candidate_fp else 0.0,
            "end_to_end_recall": tp / len(positives) if positives else 0.0,
            "end_to_end_fpr": fp / len(negatives) if negatives else 0.0,
            "arbiter_misses": [
                row
                for row in positives
                if row["scorable_cp_count"] > 0 and row["accepted_cp_count"] == 0
            ],
            "pending_rules_on_positives": dict(pending_rule_counts),
        },
        "tp": tp,
        "fp": fp,
        "recall": tp / len(positives) if positives else 0.0,
        "fpr": fp / len(negatives) if negatives else 0.0,
        "physical_tp": physical_tp,
        "physical_fp": physical_fp,
        "physical_recall": physical_tp / len(positives) if positives else 0.0,
        "physical_fpr": physical_fp / len(negatives) if negatives else 0.0,
        "positive_rules": {
            rule: sum(rule in row["accepted_rules"].split("|") for row in positives)
            for rule in sorted(
                {r for row in positives for r in row["accepted_rules"].split("|") if r}
            )
        },
        "per_game": per_game,
        "false_positives": [row for row in negatives if row["accepted_cp_count"] > 0],
        "misses": [row for row in positives if row["accepted_cp_count"] == 0],
        "cases": rows,
    }
    (out / "gate.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "stage": "complete",
                "tp": tp,
                "positive_n": len(positives),
                "fp": fp,
                "negative_n": len(negatives),
                "physical_tp": physical_tp,
                "physical_fp": physical_fp,
                "policy_sha256": summary["policy_sha256"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
