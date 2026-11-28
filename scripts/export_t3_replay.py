"""Export a replay output directory as a verifiable T3 run for the golden harness.

The replay database is copied untouched; predictions.json is projected from its
committed decisions and assignments, the machine input manifest is inherited
from the frozen reference run, and the executing source tree is snapshotted so
``app.evaluation.prepare_benchmark`` can verify the whole bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def export_predictions(db_path: Path, match_id: str) -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        revision = conn.execute(
            "SELECT revision FROM matches WHERE match_id=?", (match_id,)
        ).fetchone()[0]
        rows = []
        for seg in conn.execute(
            "SELECT segment_id, segment_json FROM dual_stream_segments WHERE match_id=? "
            "ORDER BY segment_id",
            (match_id,),
        ):
            sid = seg["segment_id"]
            decision = json.loads(
                conn.execute(
                    "SELECT json FROM dual_stream_decisions WHERE match_id=? AND segment_id=? "
                    "AND revision<=? ORDER BY revision DESC LIMIT 1",
                    (match_id, sid, revision),
                ).fetchone()[0]
            )
            projection = conn.execute(
                "SELECT player_id FROM assignments WHERE match_id=? AND segment_id=? AND current=1",
                (match_id, sid),
            ).fetchone()
            player_id = projection[0] if projection else None
            if player_id is not None and player_id.startswith("pl_"):
                player_id = player_id[3:]
            rows.append(
                {
                    "segment": json.loads(seg["segment_json"]),
                    "decision": decision,
                    "player_id": player_id,
                }
            )
        return {
            "schema": "t3-dual-stream-predictions-v1",
            "match_id": match_id,
            "revision": revision,
            "segments": rows,
        }
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True, help="Replay output directory")
    parser.add_argument("--reference", type=Path, required=True, help="Frozen T3 reference run")
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    replay = args.replay.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[1]

    shutil.copyfile(replay / "player-library.sqlite3", out / "player-library.sqlite3")
    predictions = export_predictions(out / "player-library.sqlite3", args.match_id)
    write_json(out / "predictions.json", predictions)
    shutil.copyfile(replay / "summary.json", out / "summary.json")
    shutil.copyfile(reference / "input-manifest.json", out / "input-manifest.json")
    config = json.loads((replay / "config.json").read_text())
    config["clips"] = json.loads((reference / "config.json").read_text())["clips"]
    write_json(out / "config.json", config)

    snapshot = out / "source-snapshot"
    for folder in ("app", "scripts"):
        shutil.copytree(
            project / folder,
            snapshot / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
    shutil.copyfile(project / "run_real_batches.py", snapshot / "run_real_batches.py")
    code_hashes = {
        str(p.relative_to(snapshot)): sha256(p) for p in sorted(snapshot.rglob("*")) if p.is_file()
    }
    write_json(out / "code-hashes.json", code_hashes)
    hashes = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "artifact-hashes.json", hashes)
    print(
        json.dumps(
            {
                "out": str(out),
                "segments": len(predictions["segments"]),
                "assigned": sum(r["player_id"] is not None for r in predictions["segments"]),
                "revision": predictions["revision"],
                "labels_read": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
