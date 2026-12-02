"""Recover pending basketball player segments on a separate copy of a frozen gallery."""

import argparse
import csv
import shutil
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from app.evaluation.golden_freeze import blind_inputs, read_json, sha, write_json, write_jsonl
from app.features.run_profile import canonical_profile
from app.identity.matching import IncrementalMatcher, IncrementalPlan
from app.identity.numbered_recovery import recover_numbered_matches
from app.storage.database import connect, transaction
from app.storage.dual_stream import (
    dual_stream_json,
    put_dual_stream_plan,
    read_dual_stream_snapshot,
)
from app.storage.repositories import Repository


@contextmanager
def _new_gallery(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".numbered-recovery-") as work:
        staged = Path(work) / "gallery"
        staged.mkdir()
        yield staged
        destination.mkdir(exist_ok=False)
        try:
            staged.replace(destination)
        except OSError:
            destination.rmdir()
            raise


def recover_gallery(source: Path, match_id: str, expected_hash: str, out: Path):
    frozen = source / "artifact-hashes.json"
    with blind_inputs(), _new_gallery(out) as out:
        if sha(frozen) != expected_hash:
            raise ValueError("Unexpected source gallery manifest")
        hashes = read_json(frozen)
        database = "player-library.sqlite3"
        expected_database = hashes[database]
        destination = out / database
        shutil.copyfile(source / database, destination)
        if sha(destination) != expected_database:
            raise ValueError("Source database differs from its frozen manifest")
        with closing(connect(destination)) as db, transaction(db):
            snap = read_dual_stream_snapshot(db, match_id)
            if not snap.segments:
                raise ValueError(f"No segments for match {match_id}")
            thresholds = {
                k: snap.matcher_config[k]
                for k in (
                    "min_quality",
                    "distance_threshold",
                    "competitive_margin",
                    "high_confidence_distance",
                    "high_confidence_margin",
                )
                if k in snap.matcher_config
            }
            kwargs = canonical_profile().matcher_kwargs()
            kwargs.update(thresholds)
            matcher = IncrementalMatcher(
                roles=snap.roles,
                teams=snap.teams,
                transition_segments=snap.transition_segments,
                **kwargs,
            )
            recovered = recover_numbered_matches(
                snap.segments,
                snap.features,
                snap.players,
                snap.assignments,
                matcher=matcher,
                prior_recoveries={
                    sid
                    for sid, d in snap.decisions.items()
                    if d.evidence.get("reason") == "numbered_track_recovery"
                },
            )
            owners = snap.assignments | {sid: d.target_player_id for sid, d in recovered.items()}
            player_segments = {
                s.segment_id for s in snap.segments if snap.roles.get(s.segment_id) == "player"
            }
            revision, players = snap.revision, snap.players
            summary = {
                "match_id": match_id,
                "source_gallery_sha256": expected_hash,
                "source_db_sha256": expected_database,
                "source_revision": revision,
                "clips": len({s.video_id for s in snap.segments}),
                "segments": len(snap.segments),
                "source_assigned_segments": len(snap.assignments),
                "assigned_segments": len(owners),
                "unassigned_segments": len(snap.segments) - len(owners),
                "segments_classified_player": len(player_segments),
                "assigned_segments_classified_player": len(player_segments & owners.keys()),
                "added_by_team": dict(Counter(d.evidence["team"] for d in recovered.values())),
                "recovered_segments": len(recovered),
                "labels_read": False,
            }
            with (out / "assignments.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "clip_id",
                        "track_id",
                        "start_frame",
                        "end_frame",
                        "segment_id",
                        "role",
                        "team",
                        "player_id",
                        "recovered",
                    ]
                )
                for s in snap.segments:
                    sid = s.segment_id
                    writer.writerow(
                        [
                            s.video_id,
                            s.local_track_id,
                            s.start_frame,
                            s.end_frame,
                            sid,
                            snap.roles.get(sid),
                            snap.teams.get(sid),
                            owners.get(sid),
                            sid in recovered,
                        ]
                    )
            del snap
            if recovered:
                decisions = tuple(recovered[sid] for sid in sorted(recovered))
                plan = IncrementalPlan(
                    "numbered-track-recovery", revision, revision + 1, decisions, (), (), ()
                )
                put_dual_stream_plan(db, match_id, plan, players=players)
                revision = Repository(db).advance_revision(
                    match_id,
                    revision,
                    actor="automatic",
                    reason="numbered_track_recovery",
                    changes={"recovered_segments": sorted(recovered)},
                )
            summary["revision"] = revision
            if (
                db.execute("PRAGMA foreign_key_check").fetchone() is not None
                or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            ):
                raise ValueError("Invalid recovered gallery database")
        write_json(out / "summary.json", summary)
        write_jsonl(
            out / "recovery-decisions.jsonl",
            (dual_stream_json(recovered[sid]) for sid in sorted(recovered)),
        )
        root = Path(__file__).resolve().parents[1]
        for path in ("app/identity/numbered_recovery.py", "scripts/recover_numbered_gallery.py"):
            copy = out / "source-snapshot" / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, copy)
        write_json(
            out / "artifact-hashes.json",
            {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--expected-gallery-hash", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = recover_gallery(args.gallery, args.match_id, args.expected_gallery_hash, args.out)
    print(
        f"Recovered {summary['recovered_segments']} pending segments at revision {summary['revision']}"
    )


if __name__ == "__main__":
    main()
