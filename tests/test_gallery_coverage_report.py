import json
import sqlite3

import pytest

from app.evaluation.golden_freeze import sha, write_json
from scripts.report_gallery_coverage import report_gallery_coverage

BOX = [1.0, 2.0, 5.0, 8.0]
OTHER = [10.0, 20.0, 50.0, 80.0]


def _fixture(tmp_path, clips):
    database = tmp_path / "machine.sqlite3"
    track_root = tmp_path / "tracks"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE matches (match_id, revision)")
        conn.execute("INSERT INTO matches VALUES ('m', 2)")
        conn.execute(
            "CREATE TABLE dual_stream_segments (match_id, segment_id, created_revision, segment_json)"
        )
        conn.execute("CREATE TABLE dual_stream_decisions (match_id, segment_id, revision, json)")
        for clip, fps, raw, segments in clips:
            folder = track_root / clip
            folder.mkdir(parents=True)
            write_json(folder / "video_meta.json", {"fps": fps, "frame_count": 4})
            (folder / "tracks.jsonl").write_text(
                "".join(
                    json.dumps({"frame_idx": frame, "track_id": track, "bbox_xyxy": box}) + "\n"
                    for frame, track, box in raw
                )
            )
            for index, (obs, player) in enumerate(segments):
                sid = f"{clip}_{index}_0"
                conn.execute(
                    "INSERT INTO dual_stream_segments VALUES ('m', ?, 1, ?)",
                    (sid, json.dumps({"video_id": clip, "observations": obs})),
                )
                decision = {
                    "outcome": "matched_existing" if player else "insufficient_evidence",
                    "target_player_id": player,
                    "evidence": {},
                }
                conn.execute(
                    "INSERT INTO dual_stream_decisions VALUES ('m', ?, 2, ?)",
                    (sid, json.dumps(decision)),
                )
    return database, track_root


def _obs(frame, track, box=BOX):
    return {"frame_idx": frame, "local_track_id": track, "bbox_xyxy": box}


def test_raw_denominator_preserves_omitted_short_tracks_and_uses_each_fps(tmp_path):
    db, tracks = _fixture(
        tmp_path,
        [
            ("1", 2, [(0, 7, BOX), (0, 8, OTHER), (1, 7, BOX)], [([_obs(0, 7)], "p")]),
            ("2", 4, [(0, 3, BOX)], [([_obs(0, 3)], "p")]),
            ("3", 2, [(0, 9, BOX)], []),
        ],
    )
    report = report_gallery_coverage(db, sha(db), "m", tracks, clips=["1", "2", "3"])
    total = report["totals"]
    assert total["raw_unique_observations"] == 5
    assert total["assigned_raw_unique_observations"] == 2
    assert total["omitted_raw_unique_observations"] == 3
    assert total["assignment_coverage"] == 2 / 5
    assert total["raw_person_seconds"] == 2.25
    assert total["assigned_raw_person_seconds"] == 0.75
    assert total["duration_weighted_assignment_coverage"] == 1 / 3
    assert total["video_seconds"] == 5
    assert total["assigned_timeline_seconds"] == 0.75
    assert total["assigned_timeline_coverage"] == 0.15
    assert report["truth_scored"] is False


def test_stitched_and_duplicate_segments_resolve_to_unique_original_observations(tmp_path):
    db, tracks = _fixture(
        tmp_path,
        [
            (
                "1",
                2,
                [(0, 7, BOX), (0, 8, OTHER), (1, 9, BOX), (1, 9, BOX)],
                [
                    ([_obs(0, 7), _obs(1, 7)], "p"),
                    ([_obs(1, 9)], "p"),
                    ([_obs(0, 8, OTHER)], "q"),
                ],
            ),
        ],
    )
    report = report_gallery_coverage(db, sha(db), "m", tracks)
    total = report["totals"]
    assert total["raw_observation_records"] == 4
    assert total["raw_unique_observations"] == 3
    assert total["raw_duplicate_records"] == 1
    assert total["assigned_observation_records"] == 4
    assert total["assigned_raw_unique_observations"] == 3
    assert total["duplicate_mapped_observation_records"] == 1
    assert total["reparented_observation_records"] == 1
    assert total["assigned_timeline_frames"] == 2
    assert total["assigned_timeline_seconds"] == 1
    assert total["assignment_coverage"] == 1


def test_ambiguous_missing_geometry_and_profile_collisions_are_reported(tmp_path):
    db, tracks = _fixture(
        tmp_path,
        [
            (
                "1",
                2,
                [(0, 7, BOX), (0, 8, BOX)],
                [
                    ([_obs(0, 7)], "p"),
                    ([_obs(0, 7)], "q"),
                    ([_obs(0, 99), _obs(1, 7)], "p"),
                ],
            ),
        ],
    )
    total = report_gallery_coverage(db, sha(db), "m", tracks)["totals"]
    assert total["assigned_raw_unique_observations"] == 1
    assert total["assignment_coverage"] == 0.5
    assert total["ambiguous_geometry_records"] == 1
    assert total["missing_geometry_records"] == 1
    assert total["conflicting_profile_raw_observations"] == 1


def test_database_hash_and_invalid_metadata_fail_closed(tmp_path):
    db, tracks = _fixture(tmp_path, [("1", 2, [], [])])
    with pytest.raises(ValueError, match="fingerprint"):
        report_gallery_coverage(db, "0" * 64, "m", tracks, clips=["1"])
    (tracks / "1/video_meta.json").write_text('{"fps": 0, "frame_count": 4}')
    with pytest.raises(ValueError, match="Invalid fps"):
        report_gallery_coverage(db, sha(db), "m", tracks, clips=["1"])
