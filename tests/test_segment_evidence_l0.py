"""L0 evidence ledger: builder, persistence, immutability and round-trip."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.features.dual_stream import TrackletSegment, TrackObservation
from app.features.segment_evidence import State
from app.features.segment_evidence_builder import build_segment_evidence
from app.storage.database import connect
from app.storage.dual_stream import to_json
from app.storage.repositories import StorageConflict
from app.storage.segment_evidence import (
    put_segment_evidence,
    read_segment_evidence,
    segment_evidence_stats,
)


def _vector(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _segment(segment_id="1_7_0", video="1", track=7) -> TrackletSegment:
    observations = tuple(
        TrackObservation(
            video_id=video,
            local_track_id=track,
            frame_idx=frame,
            timestamp_s=frame / 30.0,
            bbox_xyxy=(10.0 + frame, 20.0, 40.0 + frame, 90.0),
            confidence=0.9,
        )
        for frame in range(30)
    )
    return TrackletSegment(
        segment_id=segment_id,
        video_id=video,
        local_track_id=track,
        start_frame=0,
        end_frame=29,
        start_time_s=0.0,
        end_time_s=29 / 30.0,
        observation_count=len(observations),
        observations=observations,
    )


def _rows(segment: TrackletSegment):
    feature = {
        "segment_id": segment.segment_id,
        "appearance": {"model_name": "unit-test", "quality_score": 0.88},
        "jersey": {
            "number": 17,
            "confidence": 0.93,
            "legible": True,
            "votes": {"17": 4.2},
            "raw_text": "17",
        },
    }
    return json.dumps(to_json(segment), sort_keys=True), json.dumps(feature, sort_keys=True)


def _insert_segment(db, match_id: str, segment: TrackletSegment, vector_768, vector_512):
    segment_json, feature_json = _rows(segment)
    db.execute("INSERT INTO matches(match_id,revision) VALUES (?,?)", (match_id, 1))
    db.execute(
        "INSERT INTO segments(match_id,segment_id,clip_id,track_id,start_s,end_s,active,json) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (
            match_id,
            segment.segment_id,
            segment.video_id,
            str(segment.local_track_id),
            segment.start_time_s,
            segment.end_time_s,
            1,
            segment_json,
        ),
    )
    db.execute(
        "INSERT INTO dual_stream_segments(match_id,segment_id,input_hash,created_revision,"
        "segment_json,feature_json,dtype,shape_json,byte_order,vector_blob) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            match_id,
            segment.segment_id,
            "input-hash",
            1,
            segment_json,
            feature_json,
            "float32",
            "[768]",
            "little",
            vector_768.astype("<f4").tobytes(),
        ),
    )


def _evidence(segment: TrackletSegment):
    segment_json, feature_json = _rows(segment)
    return build_segment_evidence(
        segment_json,
        feature_json,
        _vector(768, 1),
        _vector(512, 2),
        metadata={"role": "player", "role_conf": 0.8, "team": "TEAM_A", "team_conf": 0.7},
    )


def test_builder_keeps_both_views_and_evidence_packet():
    segment = _segment()
    evidence = _evidence(segment)
    assert evidence.appearance_768.shape == (768,)
    assert evidence.appearance_512.shape == (512,)
    assert evidence.jersey_number == 17
    assert evidence.role[0].state is State.PROBABLE
    assert evidence.role[0].p == pytest.approx(0.8)
    assert evidence.team[0].label == "TEAM_A"
    assert evidence.track["obs"] == 30
    assert evidence.track["span"] == pytest.approx(29 / 30.0)
    assert evidence.track["bbox_stability"] > 0


def test_builder_rejects_unnormalized_or_mismatched_vectors():
    segment = _segment()
    segment_json, feature_json = _rows(segment)
    with pytest.raises(ValueError, match="L2-normalized"):
        build_segment_evidence(
            segment_json, feature_json, np.ones(768, np.float32), _vector(512, 2)
        )
    with pytest.raises(ValueError, match="finite \\(512,\\)"):
        build_segment_evidence(
            segment_json, feature_json, _vector(768, 1), np.ones(511, np.float32)
        )


def test_storage_round_trip_is_idempotent_and_conflicts(tmp_path):
    db = connect(tmp_path / "library.sqlite3")
    try:
        segment = _segment()
        vector_768, vector_512 = _vector(768, 1), _vector(512, 2)
        _insert_segment(db, "match", segment, vector_768, vector_512)
        evidence = _evidence(segment)
        db.execute("BEGIN IMMEDIATE")
        assert put_segment_evidence(db, "match", evidence, revision=1) is True
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        assert put_segment_evidence(db, "match", evidence, revision=1) is False
        db.commit()

        stored = read_segment_evidence(db, "match", revision=1)
        assert set(stored) == {segment.segment_id}
        assert np.array_equal(stored[segment.segment_id].appearance_768, evidence.appearance_768)
        assert np.array_equal(stored[segment.segment_id].appearance_512, evidence.appearance_512)
        assert stored[segment.segment_id].jersey_votes == {17: 4.2}
        assert segment_evidence_stats(db, "match", revision=1).segments == 1

        changed = _evidence(segment)
        object.__setattr__(changed, "quality", 0.1)
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(StorageConflict):
            put_segment_evidence(db, "match", changed, revision=1)
        db.rollback()
    finally:
        db.close()


def test_stored_evidence_is_immutable(tmp_path):
    db = connect(tmp_path / "library.sqlite3")
    try:
        segment = _segment()
        _insert_segment(db, "match", segment, _vector(768, 1), _vector(512, 2))
        db.execute("BEGIN IMMEDIATE")
        put_segment_evidence(db, "match", _evidence(segment), revision=1)
        db.commit()
        with pytest.raises(Exception, match="immutable"):
            db.execute("UPDATE segment_evidence SET quality=0.1")
    finally:
        db.close()
