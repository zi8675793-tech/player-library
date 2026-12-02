"""Merge per-shard machine-evidence databases into one ingest run.

Shards are produced by running ``scripts/ingest_lal_min_162.py`` with disjoint
``--clips`` lists and separate ``--out`` directories. This script moves crops
and input manifests into the main run directory, then replays each clip's
segments/features into the main evidence DB inside one transaction, advancing
the revision exactly as the single-process ingest would.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sqlite3
from pathlib import Path

from app.storage.database import connect, transaction
from app.storage.dual_stream import _load_feature, _load_segment, put_dual_stream_evidence
from app.storage.repositories import Repository


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    main_dir = args.main.resolve()
    main_db = connect(main_dir / "machine-evidence.sqlite3")
    done = {row[0] for row in main_db.execute("SELECT clip FROM experiment_ingested")}
    print(f"main done={len(done)}", flush=True)

    shard_dbs = []
    clip_to_shard = {}
    for shard in args.shard:
        shard = shard.resolve()
        db = sqlite3.connect(f"file:{shard / 'machine-evidence.sqlite3'}?mode=ro", uri=True)
        shard_dbs.append((shard, db))
        for (clip,) in db.execute("SELECT clip FROM experiment_ingested"):
            if clip in clip_to_shard:
                raise ValueError(f"clip {clip} appears in two shards")
            clip_to_shard[clip] = shard
    pending = sorted(clip_to_shard, key=lambda value: int(value))
    print(f"pending={len(pending)}", flush=True)

    repo = Repository(main_db)
    try:
        for index, clip in enumerate(pending, start=1):
            if clip in done:
                continue
            shard = clip_to_shard[clip]
            shard_db = dict(shard_dbs)[shard]

            src_crop = shard / "crops" / clip
            dst_crop = main_dir / "crops" / clip
            if src_crop.exists() and not dst_crop.exists():
                shutil.move(str(src_crop), str(dst_crop))

            src_input = shard / f"input-{clip}.json"
            dst_input = main_dir / f"input-{clip}.json"
            if src_input.exists():
                shutil.move(str(src_input), str(dst_input))

            rows = shard_db.execute(
                "SELECT segment_id, input_hash, segment_json, feature_json, vector_blob "
                "FROM dual_stream_segments WHERE match_id=? AND segment_id LIKE ? ESCAPE '\\' "
                "ORDER BY segment_id",
                (args.match_id, f"{clip}\\_%"),
            ).fetchall()
            segments = tuple(_load_segment(row[2]) for row in rows)
            features = tuple(_load_feature(row[3], row[4]) for row in rows)
            hashes = {row[0]: row[1] for row in rows}
            fingerprint = sha(dst_input) if dst_input.exists() else "merged"

            with transaction(main_db):
                repo.ensure_match(args.match_id)
                revision = repo.revision(args.match_id)
                put_dual_stream_evidence(main_db, args.match_id, segments, features, hashes)
                repo.advance_revision(
                    args.match_id,
                    revision,
                    actor="automatic",
                    reason="lal_min_machine_ingestion",
                    changes={
                        "clip": clip,
                        "input_fingerprint": fingerprint,
                        "segments": len(segments),
                    },
                )
                main_db.execute(
                    "INSERT INTO experiment_ingested VALUES (?,?,?)",
                    (clip, revision + 1, sha(dst_input)),
                )
            if index % 20 == 0 or index == len(pending):
                print(f"[merge] {index}/{len(pending)} clip={clip}", flush=True)

        integrity = main_db.execute("PRAGMA integrity_check").fetchone()[0]
        fk = main_db.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != "ok" or fk:
            raise RuntimeError(f"integrity={integrity} fk={fk}")
        total = main_db.execute("SELECT COUNT(*) FROM experiment_ingested").fetchone()[0]
        print(f"merge OK total_clips={total}", flush=True)
    finally:
        main_db.close()
        for _, db in shard_dbs:
            db.close()

    if not args.keep_shards:
        for shard, _ in shard_dbs:
            shutil.rmtree(shard, ignore_errors=True)


if __name__ == "__main__":
    main()
