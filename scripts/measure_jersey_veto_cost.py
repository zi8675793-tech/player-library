"""Replay a hard control and multiple jersey penalties, then score in isolation.

Example (creates a new directory; never modifies either source gallery)::

    uv run python scripts/measure_jersey_veto_cost.py run \
        --penalty 0.30 0.45 0.60 \
        --out var/jersey-veto-cost/run-<timestamp>/comparison

The replay phase delegates to replay_frozen_gallery.main with a scoped matcher
subclass that replaces only the two opt-in terminal jersey scores. The penalty is
the returned distance, not an addition to an appearance distance. Production
matching and its default False flag are untouched. No labels are opened until a
separate score process verifies every frozen output. Triggered segments, finite
candidates and changed final assignments are deliberately reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.identity.matching import IncrementalMatcher  # noqa: E402
from scripts import replay_frozen_gallery as replay  # noqa: E402

DEFAULT_PENALTIES = (0.30, 0.45, 0.60)
GALLERIES = ("baseline", "l2g2")


def penalty_value(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("penalty must be finite and nonnegative")
    return result


def arm_name(gallery: str, penalty: float | None) -> str:
    return f"{gallery}-hard" if penalty is None else f"{gallery}-penalty-{penalty!s}"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recording_matcher(*, soft_jersey_veto: bool, penalty: float, events: dict, calls: Counter):
    """Return a per-arm subclass; never change the production class or globals."""

    class RecordingMatcher(IncrementalMatcher):
        def __init__(self, **kwargs):
            super().__init__(**kwargs, soft_jersey_veto=soft_jersey_veto)

        def _player_score_details(self, query, player, engine, *positional, **kwargs):
            distance, reason, evidence = super()._player_score_details(
                query, player, engine, *positional, **kwargs
            )
            if evidence.get("soft_veto"):
                distance = penalty
                evidence = {**evidence, "penalty": penalty}
            calls["total"] += 1
            if reason == "jersey_conflict":
                calls[
                    "finite_jersey_conflict" if math.isfinite(distance) else "hard_jersey_conflict"
                ] += 1
                history = {p.feature.segment_id for p in player.prototypes}
                history.update(engine.player_to_segments.get(player.player_id, ()))
                history.discard(query.segment_id)
                key = (query.segment_id, player.player_id, tuple(sorted(history)))
                events[key] = {
                    "segment_id": query.segment_id,
                    "player_id": player.player_id,
                    "profile_segment_ids": sorted(history),
                    "distance": distance if math.isfinite(distance) else None,
                    "blocked_by": reason,
                    "evidence": {
                        k: None if isinstance(v, float) and not math.isfinite(v) else v
                        for k, v in evidence.items()
                    },
                }
            return distance, reason, evidence

    return RecordingMatcher


def replay_arm(args: argparse.Namespace) -> int:
    """Label-free inference with all jersey veto triggers, including hard ones."""
    events: dict[tuple, dict[str, Any]] = {}
    calls: Counter[str] = Counter()
    matcher_class = recording_matcher(
        soft_jersey_veto=args.soft_jersey_veto,
        penalty=args.penalty,
        events=events,
        calls=calls,
    )
    argv = [
        str(Path(replay.__file__)),
        "--gallery",
        str(args.gallery),
        "--match-id",
        args.match_id,
        "--out",
        str(args.out),
        "--require-team-for-jersey-discount",
    ]
    with (
        patch.object(replay, "IncrementalMatcher", matcher_class),
        patch.object(sys, "argv", argv),
    ):
        result = replay.main()
    if result:
        return result

    # These checks use only machine geometry, numbers, roles and team evidence.
    from app.storage.database import connect
    from app.storage.dual_stream import read_dual_stream_snapshot
    from scripts.eval_lal_min_162_task4 import run_hard_machine_checks

    with closing(connect(args.out / "player-library.sqlite3")) as db:
        snapshot = read_dual_stream_snapshot(db, args.match_id)
        checks = run_hard_machine_checks(
            snapshot, dict(snapshot.roles), dict(snapshot.teams), set(snapshot.transition_segments)
        )
    replay.write_json(args.out / "machine-checks.json", checks)
    with (args.out / "soft-veto-scores.jsonl").open("x") as stream:
        for key in sorted(events):
            stream.write(json.dumps(events[key], sort_keys=True, allow_nan=False) + "\n")
    replay.write_json(
        args.out / "veto-experiment.json",
        {
            "soft_jersey_veto": args.soft_jersey_veto,
            "finite_penalty": args.penalty if args.soft_jersey_veto else None,
            "penalty_semantics": "replacement terminal distance; no appearance addition",
            "require_team_for_jersey_discount": True,
            "score_calls": dict(calls),
            "score_evidence_location": "soft-veto-scores.jsonl",
            "labels_read": False,
            "experiment_script_sha256": replay.sha256(Path(__file__)),
        },
    )
    names = (
        "predictions.jsonl",
        "summary.json",
        "config.json",
        "player-library.sqlite3",
        "machine-checks.json",
        "soft-veto-scores.jsonl",
        "veto-experiment.json",
    )
    replay.write_json(
        args.out / "artifact-hashes.json", {name: replay.sha256(args.out / name) for name in names}
    )
    config = read_json(args.out / "config.json")
    thresholds = config["frozen_config"]
    if (thresholds["distance_threshold"], thresholds["high_confidence_distance"]) != (0.25, 0.18):
        raise ValueError("Expected frozen admission thresholds 0.25 / 0.18")
    source_db = args.gallery / "player-library.sqlite3"
    if replay.sha256(source_db) != config["evidence"]["gallery_db_sha256"]:
        raise ValueError("Source gallery changed during replay")
    return 0


def verify_frozen(path: Path) -> None:
    hashes = read_json(path / "artifact-hashes.json")
    required = {
        "predictions.jsonl",
        "summary.json",
        "config.json",
        "player-library.sqlite3",
        "machine-checks.json",
        "soft-veto-scores.jsonl",
        "veto-experiment.json",
    }
    if not required <= hashes.keys():
        raise ValueError(f"Incomplete frozen arm: {path}")
    for name in required:
        if replay.sha256(path / name) != hashes[name]:
            raise ValueError(f"Frozen artifact changed: {path / name}")


def profile_members(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    members: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["player_id"]:
            members[row["player_id"]].add(row["segment_id"])
    return members


def gt_comparison(sid: str, peers: set[str], identities: dict[str, str]) -> dict[str, Any]:
    """Compare to labeled peer segments, excluding the query and abstaining on ties."""
    counts = Counter(identities[p] for p in peers - {sid} if p in identities)
    top = counts.most_common()
    reference = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None
    identity = identities.get(sid)
    return {
        "segment_id": sid,
        "query_gt": identity,
        "peer_gt_counts": dict(counts),
        "reference_gt": reference,
        "gt_conflict": identity != reference if identity and reference else None,
    }


def score_arms(args: argparse.Namespace) -> int:
    # The manifest fixes the entire matrix before the first replay or label read.
    if replay.sha256(args.out / "matrix.json") != (args.out / "matrix.sha256").read_text().strip():
        raise ValueError("Matrix manifest changed")
    matrix = read_json(args.out / "matrix.json")
    penalties = matrix["penalties"]
    for spec in matrix["arms"]:
        directory = args.out / spec["name"]
        verify_frozen(directory)
        experiment = read_json(directory / "veto-experiment.json")
        if experiment["finite_penalty"] != spec["penalty"]:
            raise ValueError(f"Arm penalty mismatch: {directory}")
        config = read_json(directory / "config.json")
        if config["evidence"]["gallery_db_sha256"] != matrix["source_sha256"][spec["gallery"]]:
            raise ValueError(f"Frozen source mismatch: {directory}")
        if any(
            config["frozen_config"][key] != matrix["thresholds"][key]
            for key in matrix["thresholds"]
        ):
            raise ValueError(f"Frozen threshold mismatch: {directory}")
    from app.evaluation.dataset_purity import load_track_labels, score_dataset_purity

    labels, hygiene = load_track_labels(extra_labels=[args.labels])
    if not labels:
        raise ValueError("No usable track labels; refusing a zero-denominator GT report")
    table = []
    details: dict[str, Any] = {}
    for gallery in GALLERIES:
        hard_rows = read_rows(args.out / f"{gallery}-hard" / "predictions.jsonl")
        hard_by_sid = {r["segment_id"]: r for r in hard_rows}
        hard_members = profile_members(hard_rows)
        for penalty in (None, *penalties):
            arm = arm_name(gallery, penalty)
            directory = args.out / arm
            rows = read_rows(directory / "predictions.jsonl")
            if {r["segment_id"] for r in rows} != hard_by_sid.keys():
                raise ValueError("A/B segment sets differ")
            checks = read_json(directory / "machine-checks.json")
            purity = score_dataset_purity(rows, labels, label_meta=hygiene, hard_conflicts=checks)
            identities = {
                r["segment_id"]: labels[(str(r["clip_id"]), int(r["track_id"]))]
                for r in rows
                if (str(r["clip_id"]), int(r["track_id"])) in labels
            }
            members = profile_members(rows)
            changed = []
            newly_assigned = []
            for row in rows:
                sid, pid = row["segment_id"], row["player_id"]
                previous = hard_by_sid[sid]["player_id"]
                if pid and not previous:
                    newly_assigned.append(sid)
                if pid and (not previous or members[pid] - {sid} != hard_members[previous] - {sid}):
                    changed.append(gt_comparison(sid, members[pid], identities))
            events = read_rows(directory / "soft-veto-scores.jsonl")
            finite_events = [
                e for e in events if e["distance"] is not None and e["evidence"].get("soft_veto")
            ]
            triggered_sids = {e["segment_id"] for e in events}
            finite_sids = {e["segment_id"] for e in finite_events}
            released = [item for item in changed if item["segment_id"] in finite_sids]
            candidate_gt = [
                {
                    **gt_comparison(e["segment_id"], set(e["profile_segment_ids"]), identities),
                    "player_id": e["player_id"],
                }
                for e in finite_events
            ]
            segment_stats = purity["labeled_segment_level"]
            conflict_counts = {
                kind: len(checks[f"{kind}_conflicts"])
                for kind in ("physical", "number", "role", "team")
            }
            table.append(
                {
                    "gallery": gallery,
                    "arm": arm,
                    "penalty": penalty,
                    "soft_jersey_veto": penalty is not None,
                    "segments": len(rows),
                    "assigned_segments": purity["corpus"]["assigned_segments"],
                    "profiles": purity["corpus"]["active_profiles"],
                    "fragmented_gt_ids": sum(
                        v["profiles"] > 1 for v in segment_stats["per_identity"].values()
                    ),
                    "extra_profiles": segment_stats["extra_profiles"],
                    "hard_conflicts": sum(conflict_counts.values()),
                    "hard_conflicts_by_kind": conflict_counts,
                    "mixed_pairs": segment_stats["mixed_pairs"],
                    "labeled_assigned": segment_stats["labeled_assigned"],
                    "purity": segment_stats["purity"],
                    "finite_veto_candidate_segments": len(finite_sids),
                    "jersey_veto_triggered_segments": len(triggered_sids),
                    "unique_veto_comparisons": len(events),
                    "veto_score_calls": read_json(directory / "veto-experiment.json")[
                        "score_calls"
                    ],
                    "newly_assigned_segments": len(newly_assigned),
                    "changed_assigned_segments": len(changed),
                    "soft_veto_released_segments": len(released),
                    "soft_veto_released_gt_evaluable": sum(
                        i["gt_conflict"] is not None for i in released
                    ),
                    "soft_veto_released_gt_conflicts": sum(
                        i["gt_conflict"] is True for i in released
                    ),
                }
            )
            details[arm] = {
                "purity": purity,
                "jersey_veto_triggered_segment_ids": sorted(triggered_sids),
                "finite_veto_candidate_segment_ids": sorted(finite_sids),
                "newly_assigned_segment_ids": newly_assigned,
                "changed_assigned_segments": changed,
                "soft_veto_released": released,
                "finite_candidate_gt_comparisons": candidate_gt,
                "finite_candidate_comparisons": len(candidate_gt),
                "finite_candidate_gt_evaluable": sum(
                    i["gt_conflict"] is not None for i in candidate_gt
                ),
                "finite_candidate_gt_conflicts": sum(
                    i["gt_conflict"] is True for i in candidate_gt
                ),
            }
    controls = {row["gallery"]: row for row in table if row["penalty"] is None}
    soft_table = [row for row in table if row["penalty"] is not None]
    for row in table:
        control = controls[row["gallery"]]
        for metric in (
            "assigned_segments",
            "profiles",
            "fragmented_gt_ids",
            "extra_profiles",
            "mixed_pairs",
        ):
            row[f"{metric}_delta_vs_hard"] = row[metric] - control[metric]
    no_releases = all(row["soft_veto_released_segments"] == 0 for row in soft_table)
    conclusion = (
        "硬否决当前代价≈0,1-b 继续压后"
        if no_releases
        else "存在放行；结合逐段 GT 冲突、碎档和归属变化判断硬否决净收益。"
    )
    report = {
        "schema": "jersey-veto-cost-v2",
        "penalties": penalties,
        "thresholds": matrix["thresholds"],
        "labels_read": True,
        "labels_sha256": replay.sha256(args.labels),
        "label_hygiene": hygiene,
        "hard_controls": list(controls.values()),
        "table": soft_table,
        "details": details,
        "gt_scope": "Unflagged, single-identity track labels; no segment/frame purity claim.",
        "release_definition": "Changed assigned membership vs hard arm, with a recorded finite veto candidate.",
        "trigger_definition": "Distinct query segments with any jersey_conflict score; finite candidates cover only the two opt-in veto returns.",
        "fragmentation_definition": "extra_profiles = sum(max(0, profiles_per_labeled_identity - 1)); deltas compare each source to its own hard control.",
        "gt_conflict_definition": "Released segment GT differs from the unique majority GT of its final profile peers, excluding itself; unlabeled/tied cases abstain.",
        "zero_release_caveat": "Requested penalties all exceed 0.25 / 0.18. Zero release measures the requested arms' current operational cost, not whether removing or weakening vetoes below admission thresholds is beneficial.",
        "conclusion": conclusion,
    }
    with (args.out / "report.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "| gallery | penalty | triggered / finite segments | released | released GT conflicts / evaluable | extra profiles (Δhard) | hard conflicts | assigned / segments | profiles (Δhard) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in soft_table:
        lines.append(
            f"| {row['gallery']} | {row['penalty']:.2f} "
            f"| {row['jersey_veto_triggered_segments']} / {row['finite_veto_candidate_segments']} "
            f"| {row['soft_veto_released_segments']} | {row['soft_veto_released_gt_conflicts']} / "
            f"{row['soft_veto_released_gt_evaluable']} "
            f"| {row['extra_profiles']} ({row['extra_profiles_delta_vs_hard']:+d}) "
            f"| {row['hard_conflicts']} | {row['assigned_segments']} / {row['segments']} "
            f"| {row['profiles']} ({row['profiles_delta_vs_hard']:+d}) |"
        )
    lines.extend(
        ["", report["conclusion"], "", report["gt_scope"], "", report["zero_release_caveat"], ""]
    )
    with (args.out / "report.md").open("x") as stream:
        stream.write("\n".join(lines))
    replay.write_json(
        args.out / "report-hashes.json",
        {name: replay.sha256(args.out / name) for name in ("report.json", "report.md")},
    )
    print("\n".join(lines))
    return 0


def run_matrix(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=False)
    penalties = list(dict.fromkeys(args.penalty or DEFAULT_PENALTIES))
    sources = {"baseline": args.baseline.resolve(), "l2g2": args.l2g2.resolve()}
    matrix = {
        "penalties": penalties,
        "thresholds": {"distance_threshold": 0.25, "high_confidence_distance": 0.18},
        "source_sha256": {
            name: replay.sha256(source / "player-library.sqlite3")
            for name, source in sources.items()
        },
        "arms": [
            {"name": arm_name(gallery, penalty), "gallery": gallery, "penalty": penalty}
            for gallery in GALLERIES
            for penalty in (None, *penalties)
        ],
    }
    replay.write_json(args.out / "matrix.json", matrix)
    (args.out / "matrix.sha256").write_text(replay.sha256(args.out / "matrix.json") + "\n")
    script = str(Path(__file__).resolve())
    for gallery, source in sources.items():
        for penalty in (None, *penalties):
            arm = arm_name(gallery, penalty)
            command = [
                sys.executable,
                script,
                "replay",
                "--gallery",
                str(source.resolve()),
                "--out",
                str((args.out / arm).resolve()),
                "--match-id",
                args.match_id,
            ]
            if penalty is not None:
                command.extend(["--soft-jersey-veto", "--penalty", str(penalty)])
            with (args.out / f"{arm}.log").open("x") as stream:
                subprocess.run(
                    command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True
                )
            print(f"Frozen {arm}", flush=True)
    subprocess.run(
        [
            sys.executable,
            script,
            "score",
            "--out",
            str(args.out.resolve()),
            "--labels",
            str(args.labels.resolve()),
        ],
        cwd=ROOT,
        check=True,
    )
    for gallery, source in sources.items():
        if replay.sha256(source / "player-library.sqlite3") != matrix["source_sha256"][gallery]:
            raise ValueError(f"Source gallery changed: {source}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="Run hard controls and independent penalty processes, then score"
    )
    run.add_argument(
        "--baseline", type=Path, default=ROOT / "var/l2-20261202/remote-task4/baseline"
    )
    run.add_argument("--l2g2", type=Path, default=ROOT / "var/l2-20261202/remote-task4/l2g2")
    run.add_argument("--match-id", default="20250501_LAL_MIN")
    run.add_argument("--labels", type=Path, default=ROOT / "var/calibration/labels-test10.json")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--penalty",
        type=penalty_value,
        nargs="+",
        action="extend",
        help="Replacement jersey distances (repeatable); default: 0.30 0.45 0.60",
    )
    run.set_defaults(action=run_matrix)
    arm = sub.add_parser("replay", help="Label-free frozen replay")
    arm.add_argument("--gallery", type=Path, required=True)
    arm.add_argument("--match-id", required=True)
    arm.add_argument("--out", type=Path, required=True)
    arm.add_argument("--soft-jersey-veto", action="store_true")
    arm.add_argument("--penalty", type=penalty_value, default=6.0)
    arm.set_defaults(action=replay_arm)
    score = sub.add_parser("score", help="Verify every frozen arm before loading labels")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.set_defaults(action=score_arms)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
