import csv
import json
import sqlite3

import pytest

from app.evaluation.golden_freeze import sha, write_json
from scripts.export_player_review_candidates import export


def test_export_keeps_only_independent_number_evidence_for_review(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    rows = [
        ("1_1_0", "p1", "TEAM_A", "player", "False", 7, 2.4, {}),
        ("2_1_0", "p1", "TEAM_A", "player", "False", 7, 2.5, {}),
        ("3_1_0", "p1", "TEAM_A", "player", "False", 7, 1.0, {}),
        ("4_1_0", "p1", "TEAM_A", "player", "False", 7, 2.5, {"17": 0.9}),
        ("5_1_0", "p1", "TEAM_A", "player", "True", 7, 2.5, {}),
        ("6_1_0", "p1", "UNKNOWN", "player", "False", 7, 2.5, {}),
        ("7_1_0", "p1", "TEAM_A", "referee", "False", 7, 2.5, {}),
        ("8_1_0", "p2", "TEAM_B", "player", "False", 7, 2.5, {}),
        ("9_1_0", "p1", "TEAM_A", "player", "False", 17, 2.5, {}),
        ("10_1_0", "p3", "TEAM_C", "player", "False", 7, 2.5, {}),
        ("11_1_0", "p3", "TEAM_C", "player", "False", 7, 2.5, {}),
        ("12_1_0", "p4", "TEAM_C", "player", "False", None, 0.0, {}),
    ]
    db = sqlite3.connect(gallery / "player-library.sqlite3")
    try:
        db.execute("CREATE TABLE dual_stream_segments(match_id, segment_id, feature_json)")
        with (gallery / "segments.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                "segment_id clip_id track_id start_frame end_frame observations player_id "
                "profile_number role team is_transition".split()
            )
            for sid, pid, team, role, transition, number, weight, other_votes in rows:
                clip = sid.split("_")[0]
                writer.writerow([sid, clip, 1, 0, 25, 26, pid, 7, role, team, transition])
                jersey = {
                    "number": number,
                    "legible": True,
                    "confidence": 0.92,
                    "votes": {str(number): weight, **other_votes},
                }
                db.execute(
                    "INSERT INTO dual_stream_segments VALUES (?, ?, ?)",
                    ("match", sid, json.dumps({"jersey": jersey})),
                )
        db.commit()
    finally:
        db.close()
    write_json(gallery / "summary.json", {"match_id": "match"})
    manifest = gallery / "artifact-hashes.json"
    write_json(
        manifest,
        {
            name: sha(gallery / name)
            for name in ("player-library.sqlite3", "segments.csv", "summary.json")
        },
    )
    out = tmp_path / "review"
    export(gallery, sha(manifest), out)
    with (out / "review-candidates.csv").open(newline="") as stream:
        candidates = list(csv.DictReader(stream))
    assert [row["segment_id"] for row in candidates] == ["1_1_0", "2_1_0"]
    assert all(row["review_status"] == "needs_review" for row in candidates)
    assert "7" == candidates[0]["profile_number"]
    with pytest.raises(FileExistsError):
        export(gallery, sha(manifest), out)
    with (gallery / "segments.csv").open("a") as stream:
        stream.write("tampered")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        export(gallery, sha(manifest), tmp_path / "tampered")
