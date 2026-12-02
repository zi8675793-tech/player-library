"""Prepare raw tracking windows for the native, label-free SAMURAI drift CLI.

This is an auxiliary index, not an identity database. Select the longest raw
track in each requested clip, deterministically, without roles or identities.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from app.features.segment_trim import segment_from_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    selected = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.out) as db:
        db.execute(
            "CREATE TABLE dual_stream_segments "
            "(match_id TEXT, segment_id TEXT, segment_json TEXT, PRIMARY KEY(match_id, segment_id))"
        )
        for clip in args.clips:
            if not clip.isdecimal():
                raise ValueError(f"Non-numeric clip ID: {clip}")
            folder = args.data / "track" / clip
            meta = json.loads((folder / "video_meta.json").read_text())
            if meta["processed_frames"] != meta["frame_count"]:
                raise ValueError(f"Incomplete raw tracking: {clip}")
            tracks = defaultdict(list)
            for line in (folder / "tracks.jsonl").read_text().splitlines():
                row = json.loads(line)
                if str(row["video_id"]) != clip:
                    raise ValueError(f"Wrong video ID in {folder}")
                tracks[int(row["track_id"])].append(row)
            if not tracks:
                raise ValueError(f"No raw tracks: {clip}")
            track = min(tracks, key=lambda tid: (-len(tracks[tid]), tid))
            segment = segment_from_rows(sorted(tracks[track], key=lambda row: row["frame_idx"]))
            db.execute(
                "INSERT INTO dual_stream_segments VALUES (?,?,?)",
                (args.match_id, segment.segment_id, json.dumps(asdict(segment))),
            )
            selected.append(segment.segment_id)
    args.out.with_suffix(".selection.json").write_text(
        json.dumps(
            {"schema": "raw-track-drift-input-v1", "segments": selected, "labels_read": False},
            indent=2,
        )
        + "\n"
    )
    print(" ".join(selected))


if __name__ == "__main__":
    main()
