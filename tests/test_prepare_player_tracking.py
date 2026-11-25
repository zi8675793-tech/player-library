import csv
import json
import sqlite3
from contextlib import closing

import pytest

from app.evaluation.golden_freeze import read_json, sha, write_json
from app.evaluation.prepare_player_tracking import prepare_player_tracking


def test_prepare_tracking_uses_frozen_raw_observations(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    track_root = tmp_path / "track"
    clip = track_root / "8"
    clip.mkdir(parents=True)
    meta = clip / "video_meta.json"
    write_json(meta, {"fps": 60, "frame_count": 8})
    raw = clip / "tracks.jsonl"
    box = [1.0, 2.0, 3.0, 4.0]
    raw.write_text(
        "".join(
            json.dumps({"frame_idx": frame, "bbox_xyxy": box, "track_id": track}) + "\n"
            for frame, track in [(0, 4), (0, 8), (1, 9)]
        )
    )
    write_json(
        gallery / "replay-receipt.json",
        {
            "source_clips": {
                "8": {
                    "inputs": [
                        {"path": f"track/8/{item.name}", "sha256": sha(item)}
                        for item in (meta, raw)
                    ]
                }
            }
        },
    )
    write_json(
        gallery / "summary.json",
        {"clip_ids": ["8"], "match_id": "m", "gallery": [{"player_id": "p", "profile_number": 27}]},
    )
    with (gallery / "segments.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows(
            [["segment_id", "clip_id", "player_id", "ocr_number"], ["s", "8", "p", ""]]
        )
    with closing(sqlite3.connect(gallery / "player-library.sqlite3")) as db, db:
        db.execute("CREATE TABLE dual_stream_segments (match_id, segment_id, segment_json)")
        db.execute(
            "INSERT INTO dual_stream_segments VALUES (?, ?, ?)",
            (
                "m",
                "s",
                json.dumps(
                    {
                        "video_id": "8",
                        "observations": [
                            {"frame_idx": frame, "bbox_xyxy": box, "local_track_id": 4}
                            for frame in (0, 1)
                        ],
                    }
                ),
            ),
        )
    index = gallery / "artifact-hashes.json"
    write_json(index, {p.name: sha(p) for p in gallery.iterdir()})
    args = gallery, sha(index), track_root, "p", "MIN:27"

    output = tmp_path / "output.json"
    prepare_player_tracking(*args, output)
    assert read_json(output)["observations"] == [
        {"clip_id": "8", "frame_idx": 0, "track_id": "4"},
        {"clip_id": "8", "frame_idx": 1, "track_id": "9"},
    ]
    strict = tmp_path / "strict.json"
    prepare_player_tracking(*args, strict, require_segment_number=True)
    assert read_json(strict)["observations"] == []
    raw.write_text("")
    with pytest.raises(ValueError, match="Changed source artifact"):
        prepare_player_tracking(*args, tmp_path / "tampered.json")
