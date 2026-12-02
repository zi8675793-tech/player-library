"""Summarize five-game empty-gallery rebuilds without reading labels.

Reads only the produced SQLite snapshot, per-clip manifests, GTA ledgers and
team/role admission ledgers.  It never opens annotations or target files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from run_py310_module import _install_py310_backports  # noqa: E402

_install_py310_backports()

from app.storage.database import connect  # noqa: E402
from app.storage.dual_stream import read_dual_stream_snapshot  # noqa: E402


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _snapshot(run_dir: Path) -> dict:
    db = run_dir / "real-batches.sqlite3"
    if not db.is_file():
        return {}
    connection = connect(db)
    try:
        snapshot = read_dual_stream_snapshot(connection, "t3-real-basketball")
    finally:
        connection.close()
    outcomes = Counter(
        decision.outcome.value
        for decision in snapshot.decisions.values()
        if decision.outcome is not None
    )
    assigned_players = {player_id for player_id in snapshot.assignments.values() if player_id}
    per_player = Counter(snapshot.assignments.values())
    return {
        "revision": snapshot.revision,
        "segments": len(snapshot.segments),
        "players": len(snapshot.players),
        "players_with_segments": len(assigned_players),
        "assigned_segments": len(snapshot.assignments),
        "outcomes": dict(outcomes),
        "max_segments_on_one_player": max(per_player.values(), default=0),
        "players_over_100_segments": sum(1 for n in per_player.values() if n >= 100),
    }


def _manifests(run_dir: Path) -> dict:
    gta = Counter()
    gta_cuts = 0
    deferred = 0
    transitions = 0
    skipped = Counter()
    clips = 0
    for path in sorted(run_dir.glob("input-*.json")):
        data = _load(path)
        if not data:
            continue
        clips += 1
        transitions += len(data.get("transition_segments", ()))
        for entry in data.get("gta_split", ()) or ():
            plan = entry.get("plan") or {}
            gta[plan.get("verdict", "unknown")] += 1
            if plan.get("deferred"):
                deferred += 1
            if (plan.get("change_point") or {}).get("reason", "").startswith("gta_"):
                gta_cuts += 1
        for entry in data.get("skipped_tracks", ()) or ():
            skipped[entry.get("reason", "unknown")] += 1
    return {
        "clips": clips,
        "gta_verdicts": dict(gta),
        "gta_added_cuts": gta_cuts,
        "gta_deferred_tracks": deferred,
        "transition_segments": transitions,
        "skipped_tracks": dict(skipped),
    }


def _team(run_dir: Path) -> dict:
    model = _load(run_dir / "team-model.json") or {}
    ledgers = []
    for path in sorted(run_dir.glob("team-admission-*.json")):
        data = _load(path)
        if data:
            ledgers.append(data)
    resplit = sum(len(ledger.get("resplit_pending", ())) for ledger in ledgers)
    roles = Counter()
    team_unknown = 0
    for ledger in ledgers:
        roles.update(ledger.get("roles", {}))
        team_unknown += int(ledger.get("team_unknown", 0) or 0)
    return {
        "collapsed": bool(model.get("collapsed")),
        "reliability": model.get("reliability"),
        "inter_team_distance": model.get("inter_team_distance"),
        "team_counts": model.get("team_counts"),
        "sample_count": model.get("sample_count"),
        "resplit_pending": resplit,
        "roles": dict(roles),
        "team_unknown": team_unknown,
    }


def summarize(root: Path) -> dict:
    games = {}
    for game_dir in sorted((root / "games").iterdir()):
        if not game_dir.is_dir():
            continue
        summary = _load(game_dir / "summary.json") or {}
        batches = summary.get("batches", ())
        games[game_dir.name] = {
            "clips": len(batches),
            "final_revision": summary.get("final_revision"),
            "integrity_check": summary.get("integrity_check"),
            "foreign_key_violations": summary.get("foreign_key_violations"),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "assigned_physical_conflicts": sum(
                int(batch.get("assigned_physical_conflicts", 0) or 0) for batch in batches
            ),
            "batch_segments": sum(int(batch.get("segments", 0) or 0) for batch in batches),
            **_snapshot(game_dir),
            **_manifests(game_dir),
            "team": _team(game_dir),
        }
    return {"root": str(root), "games": games}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = summarize(args.root)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
