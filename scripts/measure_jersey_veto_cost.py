"""Replay hard/soft jersey vetoes, freeze all four outputs, then score in isolation.

Example (creates a new directory; never modifies either source gallery)::

    uv run python scripts/measure_jersey_veto_cost.py run \
        --out var/jersey-veto-cost/run-<timestamp>/comparison

The replay phase delegates to replay_frozen_gallery.main with a scoped matcher
subclass that only supplies the opt-in flag and records score evidence. No labels
are opened until a separate score process verifies every frozen output. A finite
6.0 is still outside the matcher's legal [0, 2] admission thresholds: candidate
releases and actual newly assigned segments are deliberately reported separately.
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

ARMS = ("baseline-hard", "baseline-soft", "l2g2-hard", "l2g2-soft")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_arm(args: argparse.Namespace) -> int:
    """Label-free inference, with score-level soft_veto evidence saved verbatim."""
    events: dict[tuple, dict[str, Any]] = {}
    calls: Counter[str] = Counter()

    class RecordingMatcher(IncrementalMatcher):
        def __init__(self, **kwargs):
            super().__init__(**kwargs, soft_jersey_veto=args.soft_jersey_veto)

        def _player_score_details(self, query, player, engine, *positional, **kwargs):
            distance, reason, evidence = super()._player_score_details(
                query, player, engine, *positional, **kwargs
            )
            calls["total"] += 1
            if reason == "jersey_conflict":
                calls[
                    "finite_jersey_conflict" if math.isfinite(distance) else "hard_jersey_conflict"
                ] += 1
            if evidence.get("soft_veto"):
                history = {p.feature.segment_id for p in player.prototypes}
                history.update(engine.player_to_segments.get(player.player_id, ()))
                history.discard(query.segment_id)
                key = (query.segment_id, player.player_id, tuple(sorted(history)))
                events[key] = {
                    "segment_id": query.segment_id,
                    "player_id": player.player_id,
                    "profile_segment_ids": sorted(history),
                    "distance": distance,
                    "blocked_by": reason,
                    "evidence": {
                        k: None if isinstance(v, float) and not math.isfinite(v) else v
                        for k, v in evidence.items()
                    },
                }
            return distance, reason, evidence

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
        patch.object(replay, "IncrementalMatcher", RecordingMatcher),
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
            "finite_penalty": 6.0,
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
    # Verify *all four* predictions before the first label file is opened.
    for arm in ARMS:
        verify_frozen(args.out / arm)
    from app.evaluation.dataset_purity import load_track_labels, score_dataset_purity

    labels, hygiene = load_track_labels(extra_labels=[args.labels])
    if not labels:
        raise ValueError("No usable track labels; refusing a zero-denominator GT report")
    table = []
    details: dict[str, Any] = {}
    for gallery in ("baseline", "l2g2"):
        hard_rows = read_rows(args.out / f"{gallery}-hard" / "predictions.jsonl")
        hard_by_sid = {r["segment_id"]: r for r in hard_rows}
        hard_members = profile_members(hard_rows)
        for switch in ("hard", "soft"):
            arm = f"{gallery}-{switch}"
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
            finite_sids = {e["segment_id"] for e in events}
            released = [item for item in changed if item["segment_id"] in finite_sids]
            candidate_gt = [
                {
                    **gt_comparison(e["segment_id"], set(e["profile_segment_ids"]), identities),
                    "player_id": e["player_id"],
                }
                for e in events
            ]
            segment_stats = purity["labeled_segment_level"]
            conflict_counts = {
                kind: len(checks[f"{kind}_conflicts"])
                for kind in ("physical", "number", "role", "team")
            }
            table.append(
                {
                    "gallery": gallery,
                    "soft_jersey_veto": switch == "soft",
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
                    "newly_assigned_segments": len(newly_assigned),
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
    report = {
        "schema": "jersey-veto-cost-v1",
        "labels_read": True,
        "labels_sha256": replay.sha256(args.labels),
        "label_hygiene": hygiene,
        "table": table,
        "details": details,
        "gt_scope": "Unflagged, single-identity track labels; no segment/frame purity claim.",
        "release_definition": "Changed assigned membership vs hard arm, with a recorded finite veto candidate.",
        "conclusion": "6.0 exceeds every legal distance threshold: this experiment cannot determine whether hard vetoes are a net gain or loss.",
    }
    with (args.out / "report.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "| gallery | soft | assigned/segments | profiles | fragmented GT | extra profiles | hard conflicts | finite candidate segments | new assignments | released GT conflicts/evaluable/released |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        lines.append(
            f"| {row['gallery']} | {row['soft_jersey_veto']} | {row['assigned_segments']}/{row['segments']} "
            f"| {row['profiles']} | {row['fragmented_gt_ids']} | {row['extra_profiles']} "
            f"| {row['hard_conflicts']} | {row['finite_veto_candidate_segments']} "
            f"| {row['newly_assigned_segments']} | {row['soft_veto_released_gt_conflicts']}/"
            f"{row['soft_veto_released_gt_evaluable']}/{row['soft_veto_released_segments']} |"
        )
    lines.extend(["", report["conclusion"], "", report["gt_scope"], ""])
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
    script = str(Path(__file__).resolve())
    for gallery, source in (("baseline", args.baseline), ("l2g2", args.l2g2)):
        for switch in ("hard", "soft"):
            arm = f"{gallery}-{switch}"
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
            if switch == "soft":
                command.append("--soft-jersey-veto")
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
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="Run four independent replay processes, then a scoring process"
    )
    run.add_argument(
        "--baseline", type=Path, default=ROOT / "var/l2-20261202/remote-task4/baseline"
    )
    run.add_argument("--l2g2", type=Path, default=ROOT / "var/l2-20261202/remote-task4/l2g2")
    run.add_argument("--match-id", default="20250501_LAL_MIN")
    run.add_argument("--labels", type=Path, default=ROOT / "var/calibration/labels-test10.json")
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(action=run_matrix)
    arm = sub.add_parser("replay", help="Label-free frozen replay")
    arm.add_argument("--gallery", type=Path, required=True)
    arm.add_argument("--match-id", required=True)
    arm.add_argument("--out", type=Path, required=True)
    arm.add_argument("--soft-jersey-veto", action="store_true")
    arm.set_defaults(action=replay_arm)
    score = sub.add_parser("score", help="Verify every frozen arm before loading labels")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.set_defaults(action=score_arms)
    args = parser.parse_args()
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
