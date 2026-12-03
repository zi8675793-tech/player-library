"""Cold-start replay of a frozen gallery from its own label-free machine evidence.

Copies a frozen ``player-library.sqlite3``, clears the gallery state, then reruns
canonical reconciliation plus post-canonical short queries with both the frozen
matcher settings and an optional single-variable override. Segments, features,
roles, teams and transition marks are never recomputed, so a matching-only change
can be paired against the frozen baseline on identical evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

from app.features.jersey_team import MatchTeamModel, low_luminance_team_labels
from app.identity.matching import IncrementalMatcher
from app.storage.database import connect
from app.storage.dual_stream import read_dual_stream_snapshot
from app.workflows.incremental import (
    assign_post_canonical_short_queries,
    reconcile_canonical_revision,
)

GALLERY_TABLES = (
    "constraints",
    "assignments",
    "dual_stream_decisions",
    "dual_stream_profiles",
    "prototypes",
    "players",
)
SOURCE_FILES = (
    "app/identity/matching.py",
    "app/identity/consolidation.py",
    "app/workflows/incremental.py",
    "app/storage/dual_stream.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


REPLAY_SANDBOX_TRIGGER_TABLES = (
    "dual_stream_decisions",
    "dual_stream_profiles",
    "prototypes",
)


def clear_gallery(db: sqlite3.Connection) -> list[str]:
    # The replay copy is a sandbox: lift history-immutability triggers so the
    # gallery can be cold-started. Evidence tables keep their triggers.
    dropped = []
    for name, tbl in db.execute(
        "SELECT name, tbl_name FROM sqlite_master WHERE type='trigger'"
    ).fetchall():
        if tbl in REPLAY_SANDBOX_TRIGGER_TABLES:
            db.execute(f"DROP TRIGGER {name}")
            dropped.append(name)
    for table in GALLERY_TABLES:
        db.execute(f"DELETE FROM {table}")
    return sorted(dropped)


def prediction_rows(db: sqlite3.Connection, match_id: str) -> list[dict[str, Any]]:
    snapshot = read_dual_stream_snapshot(db, match_id)
    segments = {segment.segment_id: segment for segment in snapshot.segments}
    rows = []
    for sid in sorted(segments):
        segment = segments[sid]
        feature = snapshot.features[sid]
        decision = snapshot.decisions.get(sid)
        player_id = snapshot.assignments.get(sid)
        rows.append(
            {
                "segment_id": sid,
                "clip_id": segment.video_id,
                "track_id": segment.local_track_id,
                "start_frame": segment.start_frame,
                "end_frame": segment.end_frame,
                "observations": len(segment.observations),
                "player_id": player_id,
                "ocr_number": feature.jersey.number if feature.jersey else None,
                "role": snapshot.roles.get(sid, "unknown"),
                "team": snapshot.teams.get(sid, "UNKNOWN"),
                "is_transition": sid in set(snapshot.transition_segments),
                "outcome": decision.outcome.value if decision else "insufficient_evidence",
                "best_distance": (
                    decision.best_distance
                    if decision is not None and decision.best_distance != float("inf")
                    else None
                ),
                "competitive_margin": decision.competitive_margin if decision else 0.0,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True, help="Frozen gallery directory")
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--jersey-discount-cap", type=float, default=None)
    parser.add_argument("--require-team-for-jersey-discount", action="store_true")
    parser.add_argument(
        "--state-aware-team-rules",
        action="store_true",
        help=(
            "Replay with state-aware team rules (default off). The frozen gallery "
            "persists no MatchTeamModel, so every label is UNKNOWN to the bridge"
        ),
    )
    parser.add_argument("--skip-short-pass", action="store_true")
    parser.add_argument(
        "--low-luminance-teams",
        default="",
        help=(
            "Comma-separated team labels that receive the dark-team margin special "
            "case. Default empty: no special case (no club-name fallback)."
        ),
    )
    parser.add_argument(
        "--team-model",
        type=Path,
        default=None,
        help=(
            "MatchTeamModel JSON whose learned dark labels supply the low-luminance "
            "set (relative TEAM_A/TEAM_B labels, or the frozen gallery's vocabulary)."
        ),
    )
    args = parser.parse_args()

    source = args.gallery.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_db = source / "player-library.sqlite3"
    role_team_path = source / "role-team.json"
    source_hash = sha256(source_db)
    role_team_hash = sha256(role_team_path) if role_team_path.exists() else None

    db_path = out / "player-library.sqlite3"
    shutil.copyfile(source_db, db_path)
    if sha256(db_path) != source_hash:
        raise ValueError("Copied frozen database mismatch")

    started = time.monotonic()
    with connect(db_path) as db:
        frozen = db.execute(
            "SELECT distance_threshold, competitive_margin, min_quality, min_prototype_weight, "
            "max_prototypes, high_confidence_distance, high_confidence_margin, require_dual_witness "
            "FROM dual_stream_revision_configs WHERE match_id=? ORDER BY revision DESC LIMIT 1",
            (args.match_id,),
        ).fetchone()
        if frozen is None:
            raise ValueError("Frozen matcher configuration missing")
        before = read_dual_stream_snapshot(db, args.match_id)
        if role_team_hash is not None:
            role_team = json.loads(role_team_path.read_text())
            roles = dict(role_team["roles"])
            teams = dict(role_team["teams"])
            transitions = tuple(sorted(role_team.get("transition_segments", ())))
            if set(before.teams) and any(
                str(teams.get(sid, "")).upper() != str(before.teams.get(sid, "")).upper()
                for sid in before.teams
            ):
                raise ValueError("role-team.json disagrees with frozen segment metadata")
        else:
            roles = dict(before.roles)
            teams = dict(before.teams)
            transitions = tuple(sorted(before.transition_segments))
        db.execute("BEGIN")
        dropped_triggers = clear_gallery(db)
        db.commit()

        overrides: dict[str, Any] = {
            "require_team_for_jersey_discount": args.require_team_for_jersey_discount
        }
        if args.jersey_discount_cap is not None:
            overrides["jersey_discount_raw_cap"] = float(args.jersey_discount_cap)
        low_luminance_teams = {
            label.strip().upper() for label in args.low_luminance_teams.split(",") if label.strip()
        }
        team_model_sha256 = None
        if args.team_model is not None:
            team_model_path = args.team_model.resolve(strict=True)
            team_model_sha256 = sha256(team_model_path)
            team_model = MatchTeamModel.from_dict(
                json.loads(team_model_path.read_text(encoding="utf-8"))
            )
            low_luminance_teams |= set(low_luminance_team_labels(team_model))
        matcher = IncrementalMatcher(
            distance_threshold=frozen["distance_threshold"],
            competitive_margin=frozen["competitive_margin"],
            min_quality=frozen["min_quality"],
            min_prototype_weight=frozen["min_prototype_weight"],
            max_prototypes=frozen["max_prototypes"],
            high_confidence_distance=frozen["high_confidence_distance"],
            high_confidence_margin=frozen["high_confidence_margin"],
            transition_segments=transitions,
            roles=roles,
            teams=teams,
            low_luminance_teams=low_luminance_teams,
            require_dual_witness=bool(frozen["require_dual_witness"]),
            state_aware_team_rules=args.state_aware_team_rules,
            team_model=None,
            **overrides,
        )
        reconcile = reconcile_canonical_revision(db, match_id=args.match_id, matcher=matcher)
        short = None
        if not args.skip_short_pass:
            short = assign_post_canonical_short_queries(db, match_id=args.match_id, matcher=matcher)
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = db.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != "ok" or foreign_keys:
            raise ValueError(f"SQLite integrity failure: {integrity}, fk={foreign_keys}")
        rows = prediction_rows(db, args.match_id)

    with (out / "predictions.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    assigned = sum(row["player_id"] is not None for row in rows)
    summary = {
        "match_id": args.match_id,
        "segments": len(rows),
        "assigned_segments": assigned,
        "unassigned_segments": len(rows) - assigned,
        "profiles": len({row["player_id"] for row in rows if row["player_id"]}),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "reconcile_changed": reconcile.data.get("changed"),
        "short_pass_assigned": None if short is None else short.data.get("assigned"),
        "labels_read": False,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    config = {
        "frozen_config": dict(frozen),
        "jersey_discount_raw_cap": matcher.jersey_discount_raw_cap,
        "require_team_for_jersey_discount": matcher.require_team_for_jersey_discount,
        "low_luminance_teams": sorted(matcher.low_luminance_teams),
        "team_model_sha256": team_model_sha256,
        "state_aware_team_rules": matcher.state_aware_team_rules,
        "skip_short_pass": args.skip_short_pass,
        "replay_dropped_triggers": dropped_triggers,
        "evidence": {
            "gallery_db_sha256": source_hash,
            "role_team_sha256": role_team_hash,
        },
        "source_sha256": {
            name: sha256(Path(__file__).resolve().parents[1] / name) for name in SOURCE_FILES
        },
        "replay_script_sha256": sha256(Path(__file__).resolve()),
        "labels_read": False,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    write_json(
        out / "artifact-hashes.json",
        {name: sha256(out / name) for name in ("predictions.jsonl", "summary.json", "config.json")},
    )
    print(json.dumps({"out": str(out), **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
