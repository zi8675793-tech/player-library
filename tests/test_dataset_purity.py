"""Tests for Module 2: GT-join dataset purity, coverage, and hard conflicts."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from app.evaluation.dataset_purity import (
    load_segments_from_sqlite,
    load_track_labels,
    score_dataset_purity,
)


def _create_synthetic_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE matches (match_id TEXT PRIMARY KEY, revision INTEGER);
        CREATE TABLE dual_stream_segments (
            match_id TEXT, segment_id TEXT, created_revision INTEGER,
            segment_json TEXT, feature_json TEXT
        );
        CREATE TABLE dual_stream_decisions (
            match_id TEXT, segment_id TEXT, revision INTEGER, json TEXT
        );
        CREATE TABLE dual_stream_profiles (
            match_id TEXT, player_id TEXT, revision INTEGER, json TEXT
        );
        CREATE TABLE dual_stream_segment_metadata (
            match_id TEXT, segment_id TEXT, revision INTEGER,
            role TEXT, team TEXT, is_transition INTEGER
        );
        """
    )
    conn.execute("INSERT INTO matches VALUES ('m1', 2)")
    conn.execute(
        "INSERT INTO dual_stream_profiles VALUES ('m1', 'p1', 1, ?)",
        (json.dumps({"confirmed_jersey_number": 23}),),
    )
    conn.execute(
        "INSERT INTO dual_stream_profiles VALUES ('m1', 'p2', 1, ?)",
        (json.dumps({"confirmed_jersey_number": 30}),),
    )

    segs = [
        ("1_0_0", "1", 0, [0, 1, 2, 3], 23, 0.95, "p1", "matched_existing", "player", "LAL", 0),
        ("2_0_0", "2", 0, [0, 1], 23, 0.95, "p1", "matched_existing", "player", "LAL", 0),
        # Mixed into p1: track (2, 1) belongs to MIN:30 but assigned to p1 with overlapping frames!
        ("2_1_0", "2", 1, [1, 2], 30, 0.95, "p1", "matched_existing", "player", "MIN", 0),
        # Deferred labeled track
        ("3_0_0", "3", 0, [0, 1, 2], None, 0.0, None, "insufficient_evidence", "player", "MIN", 0),
    ]
    for sid, clip, track, frames, num, conf, pid, out, role, team, is_trans in segs:
        seg_json = json.dumps(
            {
                "video_id": clip,
                "local_track_id": track,
                "observation_count": len(frames),
                "observations": [{"frame_idx": f} for f in frames],
            }
        )
        feat_json = json.dumps({"jersey": {"number": num, "confidence": conf}})
        conn.execute(
            "INSERT INTO dual_stream_segments VALUES ('m1', ?, 1, ?, ?)",
            (sid, seg_json, feat_json),
        )
        conn.execute(
            "INSERT INTO dual_stream_decisions VALUES ('m1', ?, 1, ?)",
            (sid, json.dumps({"outcome": out, "target_player_id": pid})),
        )
        conn.execute(
            "INSERT INTO dual_stream_segment_metadata VALUES ('m1', ?, 1, ?, ?, ?)",
            (sid, role, team, is_trans),
        )
    conn.commit()
    conn.close()


def test_load_labels_from_csv_zip_and_extra_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "ann.csv"
    csv_path.write_text(
        "status,video_id,track_id,person_gt_id\n"
        "identified,1,0,20250501_LAL_MIN:LAL:23\n"
        "unresolved,1,1,\n",
        encoding="utf-8",
    )
    zip_path = tmp_path / "anchors.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "truth/annotations.csv",
            "status,video_id,track_id,person_gt_id\nidentified,2,0,20250501_LAL_MIN:LAL:23\n",
        )
    extra_path = tmp_path / "extra.json"
    extra_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"clip": "2", "track": 1, "identity": "MIN 30", "flag": ""},
                    {"clip": "3", "track": 0, "identity": "MIN 30", "flag": ""},
                    {"clip": "3", "track": 9, "identity": "MIN 5", "flag": "switch"},
                ]
            }
        ),
        encoding="utf-8",
    )
    labels, hygiene = load_track_labels([csv_path, zip_path], [extra_path])
    assert labels == {
        ("1", 0): "LAL:23",
        ("2", 0): "LAL:23",
        ("2", 1): "MIN:30",
        ("3", 0): "MIN:30",
    }
    assert hygiene["excluded_non_identified"] == 1
    assert hygiene["excluded_by_flag"] == {"switch": 1}


def test_score_sqlite_purity_and_hard_conflicts(tmp_path: Path) -> None:
    db_path = tmp_path / "player-library.sqlite3"
    _create_synthetic_db(db_path)
    corpus_meta, segments, conflicts = load_segments_from_sqlite(db_path)
    assert corpus_meta["match_id"] == "m1"
    assert conflicts["all_passed"] is False
    assert conflicts["counts"]["physical"] == 1
    assert conflicts["counts"]["team"] == 1
    assert conflicts["counts"]["number"] == 1

    labels = {
        ("1", 0): "LAL:23",
        ("2", 0): "LAL:23",
        ("2", 1): "MIN:30",
        ("3", 0): "MIN:30",
    }
    report = score_dataset_purity(
        segments, labels, hard_conflicts=conflicts, corpus_meta=corpus_meta
    )
    seg = report["labeled_segment_level"]
    obs = report["labeled_observation_level"]
    assert seg["labeled_segments"] == 4
    assert seg["labeled_assigned"] == 3
    assert seg["labeled_coverage"] == 0.75
    assert seg["purity"] == pytest.approx(2 / 3, abs=1e-4)
    assert seg["mixed_pairs"] == 2
    assert seg["strict_mixed_profiles"] == 1
    assert obs["labeled_observations"] == 11
    assert obs["labeled_assigned_observations"] == 8
    assert obs["purity"] == pytest.approx(6 / 8, abs=1e-4)
    assert obs["one_to_one_obs_recall_against_labeled"] == pytest.approx(6 / 11, abs=1e-4)
