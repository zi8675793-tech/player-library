"""Synthetic inventories only: never read real labels, videos or production DBs."""

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.estimate_sam2_cost import (
    CORPUS,
    check_gates,
    gpu_seconds,
    inventory,
    load_targets,
    observation_keys,
    read_database,
)


def segment(sid, frames, track=1):
    return {
        "segment_id": sid,
        "video_id": "3",
        "local_track_id": track,
        "start_frame": min(frames),
        "end_frame": max(frames),
        "observation_count": len(frames),
        "observations": [{"frame_idx": f, "local_track_id": track} for f in frames],
    }


def database(path: Path, segments, *, evidence=True):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE dual_stream_segments (match_id, segment_id, segment_json, shape_json, feature_json)"
        )
        conn.executemany(
            "INSERT INTO dual_stream_segments VALUES (?, ?, ?, ?, ?)",
            [
                (
                    CORPUS,
                    s["segment_id"],
                    json.dumps(s),
                    "[768]",
                    json.dumps({"jersey": {"number": 7}}),
                )
                for s in segments
            ],
        )
        for table in ("prototypes", "dual_stream_decisions", "dual_stream_segment_metadata"):
            conn.execute(f"CREATE TABLE {table} (match_id, segment_id)")
            conn.executemany(
                f"INSERT INTO {table} VALUES (?, ?)", [(CORPUS, s["segment_id"]) for s in segments]
            )
        if evidence:
            conn.execute("CREATE TABLE segment_evidence (match_id, segment_id, revision)")
            conn.executemany(
                "INSERT INTO segment_evidence VALUES (?, ?, ?)",
                [(CORPUS, s["segment_id"], rev) for s in segments for rev in (162, 164)],
            )
    return path


def test_sparse_observations_are_person_frames_not_span_or_video_frames():
    s = segment("a", [0, 20, 20, 100])
    assert len(observation_keys(s, "game")) == 3
    other = segment("b", [0], track=2)
    assert len(observation_keys(s, "game") | observation_keys(other, "game")) == 4
    # Stitched segment IDs cannot override the original observation's track.
    s["local_track_id"] = 99
    assert ("game", "3", 1, 100) in observation_keys(s, "game")
    s["observation_count"] = 5
    with pytest.raises(ValueError, match="mismatch"):
        observation_keys(s, "game")


def test_audit_arms_union_deduplicates_shared_frames_not_distinct_tracks(tmp_path):
    a = database(tmp_path / "a.db", [segment("s", [0, 20]), segment("t", [0], 2)])
    b = database(tmp_path / "b.db", [segment("s", [0, 20, 100])])
    verdicts = {
        "rows": [
            {"arm": "baseline", "segment_id": "s", "verdict": "double_bbox"},
            {"arm": "baseline", "segment_id": "t", "verdict": "double_bbox"},
            {"arm": "l2g", "segment_id": "s", "verdict": "double_bbox"},
        ]
    }
    targets, rows = load_targets(verdicts, {"baseline": a, "l2g": b})
    assert len(targets) == 4
    assert [r["double_bbox"] for r in rows] == [2, 1]
    assert [r["observation_frames"] for r in rows] == [3, 3]
    verdicts["rows"].append(verdicts["rows"][0])
    with pytest.raises(ValueError, match="duplicate verdict"):
        load_targets(verdicts, {"baseline": a, "l2g": b})


def test_missing_audited_segment_fails_instead_of_underbudgeting(tmp_path):
    path = database(tmp_path / "db", [segment("a", [0])])
    with pytest.raises(ValueError, match="missing double_bbox"):
        load_targets(
            {"rows": [{"arm": "l2g", "segment_id": "missing", "verdict": "double_bbox"}]},
            {"l2g": path},
        )


def test_inventory_expands_whole_affected_segments_counts_latest_and_history(tmp_path):
    path = database(
        tmp_path / "db",
        [
            segment("a", [0, 20, 100]),
            segment("b", [100, 101]),
            segment("c", [0], 2),
        ],
    )
    before = path.read_bytes()
    # Single dirty frame intersects two segments. Full-segment recrop requires
    # four unique jobs, not five rows, and not 102 interpolated span frames.
    result = inventory(path, CORPUS, {(CORPUS, "3", 1, 100)})
    assert result["segments"] == 3
    assert result["observation_rows"] == 6
    assert result["observation_frames"] == 5
    assert result["known_segments"] == 2
    assert result["known_observation_frames"] == 4
    assert result["known_stale"] == {
        "appearance_768": 2,
        "appearance_512": 0,
        "feature_payloads": 2,
        "jersey_predictions": 2,
        "segment_evidence_latest": 2,
        "segment_evidence_history": 4,
        "prototypes": 2,
        "decisions": 2,
        "metadata": 2,
    }
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db"]
    # Same clip/track/frame numbers in another game must never inherit flags.
    other = inventory(path, "other-game", {(CORPUS, "3", 1, 100)})
    assert other["known_segments"] == 0


def test_absent_evidence_table_is_unknown_not_zero(tmp_path):
    path = database(tmp_path / "db", [segment("a", [0])], evidence=False)
    result = inventory(path, CORPUS, set())
    assert result["known_stale"]["segment_evidence_latest"] is None
    assert result["full_stale"]["segment_evidence_history"] is None


def test_clean_arm_is_kept_with_zero_confirmed_work(tmp_path):
    path = database(tmp_path / "db", [segment("a", [0])])
    targets, rows = load_targets(
        {"rows": [{"arm": "l2g", "segment_id": "a", "verdict": "clean"}]},
        {"l2g": path},
    )
    assert targets == set()
    assert rows[0]["rated"] == 1
    assert rows[0]["double_bbox"] == 0
    assert rows[0]["rate"] == 0


def test_512_features_and_absent_ocr_are_counted_separately(tmp_path):
    path = database(tmp_path / "db", [segment("a", [0])])
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE dual_stream_segments SET shape_json='[512]', feature_json='{}'")
    counts = inventory(path, CORPUS, {(CORPUS, "3", 1, 0)})["known_stale"]
    assert counts["appearance_768"] == 0
    assert counts["appearance_512"] == 1
    assert counts["feature_payloads"] == 1
    assert counts["jersey_predictions"] == 0


def test_read_only_connection_refuses_mutation_and_missing_or_live_database(tmp_path):
    path = database(tmp_path / "db", [segment("a", [0])])
    with read_database(path) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM dual_stream_segments")
    with pytest.raises(FileNotFoundError), read_database(tmp_path / "missing"):
        pass
    assert not (tmp_path / "missing").exists()
    Path(str(path) + "-wal").touch()
    with pytest.raises(ValueError, match="not a frozen"), read_database(path):
        pass


def test_gpu_cost_uses_three_requested_assumptions():
    assert gpu_seconds(123) == {"0.05": 6.15, "0.1": 12.3, "0.2": 24.6}
    assert gpu_seconds(0) == {"0.05": 0.0, "0.1": 0.0, "0.2": 0.0}
    with pytest.raises(ValueError):
        gpu_seconds(-1)


def test_gates_do_not_treat_nonsignificance_or_blank_ratings_as_pass(tmp_path):
    score = {
        "paired_comparison": {
            "n_pairs": 33,
            "identity_error": {
                "n01_a_clean_b_err": 3,
                "n10_a_err_b_clean": 0,
                "p_value_exact": 0.25,
            },
        },
        "dual_rater_kappa": None,
    }
    (tmp_path / "template.json").write_text(
        json.dumps(
            {
                "raters": {},
                "rows": [{"rater_1_verdict": None, "rater_2_verdict": None}],
            }
        )
    )
    result = check_gates(score, tmp_path)
    assert result["noninferiority_satisfied"] is False
    assert result["direction_satisfied"] is False
    assert result["purity_direction_pp"] == pytest.approx(-9.0909)
    assert result["kappa_known"] is False
    assert result["templates"][0]["blank_slots"] == 2
    (tmp_path / "score.json").write_text(
        json.dumps(
            {
                "dual_rater_kappa": {"binary_identity_error": {"kappa": 0.0}},
            }
        )
    )
    assert check_gates(score, tmp_path)["kappa_known"] is True
