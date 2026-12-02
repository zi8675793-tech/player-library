"""Boundary trimming conserves pending segments and carries auditable evidence."""

import json

import numpy as np
import pytest

from app.features.segment_trim import TrimContext, human_validity, trim_segment
from app.features.split import ChangePoint, split_track_observations
from app.features.track_drift import StubDriftScorer
from tests.test_track_drift import segment


def test_trim_both_ends_updates_all_frozen_boundary_fields():
    seg = segment((10, 11, 12, 13, 14))
    result = trim_segment(seg, [0.9, 0, 0.95, 0.1, 0.8], [True] * 5)
    assert result.status == "trimmed"
    assert result.segment.segment_id == "clip_6_11"
    assert (result.segment.start_frame, result.segment.end_frame) == (11, 13)
    assert (result.segment.start_time_s, result.segment.end_time_s) == (11 / 30, 13 / 30)
    assert result.segment.observation_count == 3
    assert [o.frame_idx for o in result.segment.observations] == [11, 12, 13]
    audit = json.loads(json.dumps(result.audit))
    assert [r["frame_interval"] for r in audit["records"]] == [[10, 10], [14, 14]]
    assert audit["records"][0]["drift"] == [0.9]
    assert audit["records"][0]["reason"] == "track_drift"
    assert seg.start_frame == 10


def test_whole_invalid_segment_is_pending_and_never_deleted():
    seg = segment()
    result = trim_segment(seg, [0.9] * 3, [False] * 3)
    assert result.status == "pending"
    assert result.segment is seg
    assert result.audit["records"][0]["action"] == "defer"
    assert result.audit["records"][0]["frame_interval"] == [10, 12]


def test_unknown_window_evidence_stops_trimming_and_interior_bad_frame_is_kept():
    result = trim_segment(segment(), [0.9, None, 0.9], [None] * 3)
    assert [o.frame_idx for o in result.segment.observations] == [11]
    assert result.status == "trimmed"
    assert trim_segment(segment(), [None] * 3, [None] * 3).status == "unchanged"


@pytest.mark.parametrize(
    "drift,valid", [([0], [True] * 3), ([0] * 3, [True]), ([0, float("nan"), 0], [True] * 3)]
)
def test_invalid_evidence_is_rejected(drift, valid):
    with pytest.raises(ValueError):
        trim_segment(segment(), drift, valid)


def test_validity_uses_mask_area_edges_and_motion_without_on_court():
    seg = segment()
    clean = np.zeros((10, 10), bool)
    clean[3:7, 3:5] = True
    full = np.ones((10, 10), bool)
    empty = np.zeros((10, 10), bool)
    boxes = {f: (0, 0, 10, 10) for f in (10, 11, 12)}
    valid = human_validity(seg, {10: clean, 11: full, 12: empty}, boxes=boxes, min_area_ratio=0.05)
    assert valid[0].valid
    assert not valid[1].valid and "edge_occupancy" in valid[1].reasons
    assert not valid[2].valid and "person_area" in valid[2].reasons
    assert 0 < valid[0].motion_consistency <= 1


def rows():
    return [
        {
            "video_id": "clip",
            "track_id": 6,
            "frame_idx": f,
            "timestamp_s": f / 30,
            "bbox_xyxy": (2, 2, 6, 8),
            "det_score": 0.9,
        }
        for f in range(10, 18)
    ]


def cp(reason="number_timeline"):
    return ChangePoint(12, 15, 12, 15, 1, 1, 1, 1, 1, reason=reason)


def test_split_exit_with_stub_trims_sides_defers_whole_and_collects_json_audit():
    context = TrimContext(
        scorer=StubDriftScorer({f: (0.9 if f in (10, 15, 16, 17) else 0) for f in range(10, 18)}),
        crops={f: np.zeros((6, 4, 3), np.uint8) for f in range(10, 18)},
        validity={f: True for f in range(10, 18)},
    )
    subs = split_track_observations(rows(), [cp()], trim_context=context)
    assert [[r["frame_idx"] for r in sub] for sub in subs] == [[11, 12], [13, 14], [15, 16, 17]]
    assert context.pending_segment_ids == {"clip_6_15"}
    assert set(context.audits) == {"clip_6_11", "clip_6_15"}
    assert json.loads(json.dumps(context.audits))["clip_6_15"]["status"] == "pending"


def test_pending_only_candidates_do_not_trigger_trim():
    context = TrimContext(drift={f: 1 for f in range(10, 18)})
    original = split_track_observations(rows(), [cp("pending_boundary:test")])
    assert (
        split_track_observations(rows(), [cp("pending_boundary:test")], trim_context=context)
        == original
    )
    assert context.audits == {}


def test_motion_disagreement_is_an_independent_invalidity_signal():
    seg = segment((10, 11))
    a, b = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    a[20:70, 10:40] = True
    b[20:70, 60:90] = True
    result = human_validity(
        seg,
        {10: a, 11: b},
        boxes={f: (0, 0, 100, 100) for f in (10, 11)},
        min_motion_consistency=0.5,
    )
    assert all("motion_inconsistency" in item.reasons for item in result)
    assert all(item.person_area_ratio >= 0.12 and item.edge_ratio == 0 for item in result)


def test_environment_replay_rejects_stale_geometry(tmp_path, monkeypatch):
    source_rows = rows()
    path = tmp_path / "drift.json"
    data = {
        "schema": "samurai-drift-v1",
        "segments": [
            {
                "video_id": "clip",
                "local_track_id": 6,
                "frames": [
                    {
                        "frame_idx": 10,
                        "timestamp_s": 10 / 30,
                        "bbox_xyxy": [0, 0, 1, 1],
                        "drift": 0.9,
                        "validity": {
                            "valid": True,
                            "person_area_ratio": 0.3,
                            "edge_ratio": 0.1,
                            "motion_consistency": 1,
                            "reasons": [],
                        },
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(data))
    monkeypatch.setenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", str(path))
    with pytest.raises(ValueError, match="Stale"):
        TrimContext.from_environment(source_rows)


def test_real_load_clip_consumes_sidecar_and_registers_whole_child_pending(tmp_path, monkeypatch):
    from test_gta_split import _build_split_clip, _clip_appearance_extractor, _NoTextReader

    import run_real_batches as runner
    from app.features.jersey_number import JerseyNumberExtractor

    inputs, run_dir, crops_dir, clip = _build_split_clip(tmp_path, blocks=("left", "right"))
    monkeypatch.setattr(runner, "INPUT", inputs)
    cut = ChangePoint(40, 60, 40, 60, 1, 1, 1, 1, 1, reason="number_timeline")
    monkeypatch.setattr(runner, "detect_track_change_points", lambda *a, **kw: [cut])
    monkeypatch.setattr(runner, "_refine_wide_transitions", lambda *a, **kw: None)
    sidecar = {
        "schema": "samurai-drift-v1",
        "segments": [
            {
                "video_id": clip,
                "local_track_id": 1,
                "frames": [
                    {
                        "frame_idx": f,
                        "timestamp_s": f / 30,
                        "bbox_xyxy": [40, 20, 120, 200],
                        "drift": 0.9,
                        "validity": {
                            "valid": True,
                            "person_area_ratio": 0.3,
                            "edge_ratio": 0.1,
                            "motion_consistency": 1,
                            "reasons": [],
                        },
                    }
                    for f in [0, *range(60, 120)]
                ],
            }
        ],
    }
    score_path = tmp_path / "drift-scores.json"
    score_path.write_text(json.dumps(sidecar))
    monkeypatch.setenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", str(score_path))
    segments, manifest = runner.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=JerseyNumberExtractor(reader=_NoTextReader()),
        gta_split=False,
    )
    assert [(s.start_frame, s.end_frame) for s in segments] == [(1, 40), (41, 59), (60, 119)]
    assert f"{clip}_1_60" in manifest["transition_segments"]
    audits = [s.get("segment_trim") for s in manifest["track_splits"][0]["subsegments"]]
    assert [a["status"] if a else None for a in audits] == ["trimmed", None, "pending"]


@pytest.mark.parametrize("pending", [False, True])
def test_trim_json_persists_in_real_dual_stream_transaction_and_replays(tmp_path, pending):
    from test_unified_workflow_config import ImageAppearance, ImageJersey, UnifiedPipeline

    from app.features.dual_stream import DualStreamExtractor
    from app.features.segment_trim import TrimAuditExtractor
    from app.identity.matching import IncrementalMatcher
    from app.storage.database import connect
    from app.workflows.incremental import update_dual_stream

    db_path, crop_root = tmp_path / "db.sqlite3", tmp_path / "crops"
    with connect(db_path) as conn:
        base = DualStreamExtractor(
            crop_root, appearance_extractor=ImageAppearance(), jersey_extractor=ImageJersey()
        )
        helper = UnifiedPipeline(db_path, crop_root, conn, base)
        original = helper.segment("v1", number=27)
        result = trim_segment(original, [0.9, 0.9 if pending else 0, 0.9], [True] * 3)
        matcher = IncrementalMatcher()
        if pending:
            matcher.register_transition_segments([result.segment.segment_id])
        extractor = TrimAuditExtractor(
            base, conn, match_id="trim-test", audits={result.segment.segment_id: result.audit}
        )
        kwargs = dict(
            match_id="trim-test",
            batch_id="batch",
            request_id="request",
            expected_revision=0,
            segments=[result.segment],
            extractor=extractor,
            matcher=matcher,
        )
        response = update_dual_stream(conn, **kwargs)
        assert response.revision == 1
        row = conn.execute(
            "SELECT payload_json FROM workflow_operations WHERE request_id LIKE 'segment-trim:%'"
        ).fetchone()
        assert json.loads(row[0])["segment_trim"] == result.audit
        stored = conn.execute("SELECT segment_json FROM dual_stream_segments").fetchone()
        assert json.loads(stored[0])["observation_count"] == (3 if pending else 1)
        if pending:
            decision = json.loads(
                conn.execute("SELECT json FROM dual_stream_decisions").fetchone()[0]
            )
            assert decision["outcome"] == "insufficient_evidence"
        replay = update_dual_stream(conn, **kwargs)
        assert replay.revision == 1 and not replay.data["changed"]
        assert (
            conn.execute(
                "SELECT count(*) FROM workflow_operations WHERE request_id LIKE 'segment-trim:%'"
            ).fetchone()[0]
            == 1
        )
        from app.storage.repositories import StorageConflict

        with pytest.raises(StorageConflict, match="trim audit changed"):
            TrimAuditExtractor(
                base,
                conn,
                match_id="trim-test",
                audits={result.segment.segment_id: {**result.audit, "drift_threshold": 0.8}},
            )


def test_trim_audit_rolls_back_with_workflow_failure(tmp_path, monkeypatch):
    from test_unified_workflow_config import ImageAppearance, ImageJersey, UnifiedPipeline

    import app.workflows.incremental as workflow
    from app.features.dual_stream import DualStreamExtractor
    from app.features.segment_trim import TrimAuditExtractor
    from app.storage.database import connect

    db_path, crop_root = tmp_path / "db.sqlite3", tmp_path / "crops"
    with connect(db_path) as conn:
        base = DualStreamExtractor(
            crop_root, appearance_extractor=ImageAppearance(), jersey_extractor=ImageJersey()
        )
        helper = UnifiedPipeline(db_path, crop_root, conn, base)
        seg = helper.segment("v1", number=27)
        result = trim_segment(seg, [0, 0, 0.9], [True] * 3)
        extractor = TrimAuditExtractor(
            base, conn, match_id="trim-test", audits={result.segment.segment_id: result.audit}
        )

        def fail_after_extraction(*args, **kwargs):
            raise RuntimeError("write failure")

        monkeypatch.setattr(workflow, "put_dual_stream_evidence", fail_after_extraction)
        with pytest.raises(RuntimeError, match="write failure"):
            workflow.update_dual_stream(
                conn,
                match_id="trim-test",
                batch_id="batch",
                request_id="request",
                expected_revision=0,
                segments=[result.segment],
                extractor=extractor,
            )
        assert conn.execute("SELECT count(*) FROM workflow_operations").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM dual_stream_segments").fetchone()[0] == 0
