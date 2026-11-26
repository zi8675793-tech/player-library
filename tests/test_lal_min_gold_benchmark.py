import json
import sqlite3

import numpy as np
import pytest

from app.evaluation.golden_freeze import read_json, sha, write_json
from scripts.lal_min_gold_benchmark import (
    frame_matches,
    freeze_truth,
    pair_scores,
    prepare,
    retrieval,
    score,
    verify,
)


def item(sample, clip, truth, profile, appearance=None, role="player"):
    return {
        "sample_id": sample,
        "clip_id": str(clip),
        "truth": truth,
        "team": "MIN",
        "profile_id": profile,
        "appearance": appearance,
        "role": role,
    }


def test_pair_scoring_counts_deferred_as_missed_and_preserves_unknown_pairs():
    rows = [
        item("a", 1, "MIN:3", "p1"),
        item("b", 3, "MIN:3", None),
        item("c", 8, "MIN:5", "p1"),
        item("unknown", 12, "", "p1", role="referee"),
        item("adjacent", 2, "MIN:3", "p1"),
    ]
    result = pair_scores(rows)
    metrics = result["overall"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (0, 2, 1)
    assert metrics["unjudged_same_profile"] == 3
    assert metrics["player_referee_same_profile"] == 3
    assert metrics["precision"] == 0
    assert metrics["recall"] == 0


def test_retrieval_counts_only_disjoint_clip_positives_and_penalizes_missing_vector():
    rows = [
        item("a", 1, "MIN:3", None, [1, 0]),
        item("adjacent", 2, "MIN:3", None, [1, 0]),
        item("b", 5, "MIN:3", None),
        item("c", 8, "MIN:3", None, [0, 1]),
        item("distractor", 11, "MIN:5", None, [1, 0]),
    ]
    result = retrieval(rows)
    query = {row["query"]: row for row in result["per_query"]}["a"]
    assert query == {"query": "a", "valid_positives": 2, "rank": 2, "ap": 0.25}
    assert result["queries_without_valid_positive"] == 1
    assert result["queries_missing_embedding"] == 1
    assert result["queries_scored"] == 4


def test_frozen_receipt_checks_external_expected_hash_and_bytes(tmp_path):
    evidence = tmp_path / "output.json"
    evidence.write_text("{}")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({evidence.name: sha(evidence)}))
    assert verify(tmp_path, receipt.name, sha(receipt)) == sha(receipt)
    with pytest.raises(ValueError, match="Unexpected freeze receipt"):
        verify(tmp_path, receipt.name, "incorrect")
    evidence.write_text("[]")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        verify(tmp_path, receipt.name)


def test_geometry_uses_actual_frame_membership_instead_of_segment_range():
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE dual_stream_segments(match_id,segment_id,segment_json,feature_json,vector_blob);"
        "CREATE TABLE dual_stream_decisions(match_id,segment_id,revision,json);"
    )
    match, sid = "20250501_LAL_MIN", "4_2_0"
    bbox = [0, 1, 2, 3]
    segment = {
        "video_id": "4",
        "local_track_id": 2,
        "start_frame": 0,
        "end_frame": 3,
        "observations": [{"frame_idx": 0, "bbox_xyxy": bbox}, {"frame_idx": 3, "bbox_xyxy": bbox}],
    }
    appearance = np.zeros(512, dtype="<f4")
    appearance[0] = 1
    db.execute(
        "INSERT INTO dual_stream_segments VALUES (?,?,?,?,?)",
        (match, sid, json.dumps(segment), '{"jersey":null}', appearance.tobytes()),
    )
    db.execute(
        "INSERT INTO dual_stream_decisions VALUES (?,?,?,?)",
        (match, sid, 1, '{"outcome":"matched_existing","target_player_id":"p1"}'),
    )
    anchor = {"clip_id": "4", "track_id": 2, "frame_idx": 1, "bbox_xyxy": bbox}
    assert frame_matches(db, anchor)["geometry"] == "missing"
    assert frame_matches(db, {**anchor, "frame_idx": 3})["profile_id"] == "p1"
    assert (
        frame_matches(db, {**anchor, "frame_idx": 3, "bbox_xyxy": [1, 2, 3, 4]})["geometry"]
        == "bbox_changed"
    )
    db.close()


def test_new_match_panel_freezes_its_team_identities_and_scores_its_own_gallery(tmp_path):
    match_id = "20250506_OKC_DEN"
    panel = tmp_path / "panel"
    panel.mkdir()
    anchor = {
        "sample_id": "a",
        "clip_id": "4",
        "filename": "4.mp4",
        "track_id": 2,
        "frame_idx": 3,
        "bbox_xyxy": [0, 1, 2, 3],
    }
    sample_plan = panel / "sample-plan.json"
    write_json(sample_plan, {"match_id": match_id, "team_ids": ["OKC", "DEN"], "anchors": [anchor]})
    write_json(panel / "sample-hashes.json", {sample_plan.name: sha(sample_plan)})

    gallery = tmp_path / "gallery"
    gallery.mkdir()
    database = gallery / "player-library.sqlite3"
    connection = sqlite3.connect(database)
    connection.executescript(
        "CREATE TABLE matches(match_id);"
        "CREATE TABLE dual_stream_segments(match_id,segment_id,segment_json,feature_json,vector_blob);"
        "CREATE TABLE dual_stream_decisions(match_id,segment_id,revision,json);"
    )
    segment = {
        "video_id": "4",
        "local_track_id": 2,
        "start_frame": 0,
        "end_frame": 3,
        "observations": [{"frame_idx": 3, "bbox_xyxy": anchor["bbox_xyxy"]}],
    }
    appearance = np.zeros(512, dtype="<f4")
    appearance[0] = 1
    for match, owner in ((match_id, "okc-player"), ("20250501_LAL_MIN", "lal-player")):
        connection.execute("INSERT INTO matches VALUES (?)", (match,))
        connection.execute(
            "INSERT INTO dual_stream_segments VALUES (?,?,?,?,?)",
            (match, "4_2_0", json.dumps(segment), '{"jersey":null}', appearance.tobytes()),
        )
        connection.execute(
            "INSERT INTO dual_stream_decisions VALUES (?,?,?,?)",
            (
                match,
                "4_2_0",
                1,
                json.dumps({"outcome": "matched_existing", "target_player_id": owner}),
            ),
        )
    connection.commit()
    connection.close()
    gallery_receipt = gallery / "artifact-hashes.json"
    write_json(gallery_receipt, {database.name: sha(database)})

    prepared = tmp_path / "machine"
    prepare(panel, gallery, sha(gallery_receipt), prepared)
    assert read_json(prepared / "machine.json")["rows"]["a"]["profile_id"] == "okc-player"

    review = tmp_path / "review.tsv"
    review.write_text(
        "sample_id\tstatus\tteam\tnumber\trole\tvisible_evidence\n"
        "a\tidentified\tOKC\t2\tplayer\tNumber and OKC jersey visible at frame 3.\n"
    )
    truth = tmp_path / "truth"
    freeze_truth(panel, [review], truth)
    assert "20250506_OKC_DEN:OKC:2" in (truth / "annotations.csv").read_text()
    scored = tmp_path / "score"
    score(
        prepared,
        sha(prepared / "machine-hashes.json"),
        truth,
        sha(truth / "truth-hashes.json"),
        scored,
    )
    assert read_json(scored / "summary.json")["known_correct_injective"] == 1
