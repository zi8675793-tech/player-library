"""Unit and local integration tests for same-clip short-track stitching and OCR recheck."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import run_real_batches as pipeline
from app.features.appearance import AppearanceExtractor
from app.features.dual_stream import DualStreamExtractor
from app.features.jersey_number import JerseyNumberExtractor
from app.features.stitch import plan_short_track_stitches


def _row(
    track_id: int,
    frame_idx: int,
    bbox: tuple[float, float, float, float],
    *,
    fps: float = 60.0,
    video_id: str = "1",
) -> dict:
    return {
        "video_id": video_id,
        "track_id": track_id,
        "frame_idx": frame_idx,
        "timestamp_s": frame_idx / fps,
        "bbox_xyxy": list(bbox),
        "det_score": 0.95,
    }


def test_short_track_stitching_recovers_unique_gap_and_trailing_fragments():
    # Long track 1 moves smoothly at dx=+4 px/frame, missing frame 5 and trailing frame 12.
    long_rows = [
        _row(1, f, (100.0 + 4.0 * f, 200.0, 160.0 + 4.0 * f, 380.0))
        for f in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
    ]
    # Short track 2 fills bracketed gap at frame 5; short track 3 is trailing at frame 12.
    short_gap = [_row(2, 5, (120.0, 200.0, 180.0, 380.0))]
    short_trail = [_row(3, 12, (148.0, 200.0, 208.0, 380.0))]
    # Distant bystander track 4 cannot interfere.
    other_rows = [_row(4, f, (700.0, 200.0, 760.0, 380.0)) for f in range(13)]

    plan = plan_short_track_stitches({1: long_rows, 2: short_gap, 3: short_trail, 4: other_rows})
    assert {(c.short_track_id, c.target_track_id) for c in plan.candidates} == {(2, 1), (3, 1)}
    assert not plan.skipped


def test_short_track_stitching_rejects_overlap_multi_candidate_scale_and_collision():
    long_a = [_row(1, f, (100.0, 200.0, 160.0, 380.0)) for f in (0, 1, 2, 3, 4, 8, 9, 10)]
    long_b = [_row(2, f, (400.0, 200.0, 460.0, 380.0)) for f in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
    # Nearby bystander overlapping frame 5 of short track 10 (IoU > 0.25)
    long_overlap = [_row(3, f, (105.0, 205.0, 165.0, 385.0)) for f in (5, 6, 7, 8, 9, 10)]
    short_overlap = [_row(10, 5, (100.0, 200.0, 160.0, 380.0))]

    plan_overlap = plan_short_track_stitches({1: long_a, 3: long_overlap, 10: short_overlap})
    assert not plan_overlap.candidates
    assert plan_overlap.skipped[0]["stitch_status"] == "overlap_ambiguity"

    # Two competing long tracks near short track 11 -> multiple_candidates
    long_c = [_row(4, f, (430.0, 200.0, 490.0, 380.0)) for f in (0, 1, 2, 3, 4, 8, 9, 10)]
    short_ambig = [_row(11, 6, (415.0, 200.0, 475.0, 380.0))]
    plan_multi = plan_short_track_stitches({2: long_b[:5] + long_b[8:], 4: long_c, 11: short_ambig})
    assert not plan_multi.candidates
    assert plan_multi.skipped[0]["stitch_status"] == "multiple_candidates"

    # Scale mismatch (height 300 vs 180 -> ratio 1.67 > 1.25) -> rejected
    short_scale = [_row(12, 6, (100.0, 140.0, 160.0, 440.0))]
    plan_scale = plan_short_track_stitches({1: long_a, 12: short_scale})
    assert not plan_scale.candidates

    # Two short tracks claiming the same frame on long_a -> frame_collision
    short_c1 = [_row(13, 6, (100.0, 200.0, 160.0, 380.0))]
    short_c2 = [_row(14, 6, (102.0, 200.0, 162.0, 380.0))]
    # Put them slightly offset so they don't trigger same-frame overlap (>0.25) with each other
    short_c2 = [_row(14, 6, (132.0, 200.0, 192.0, 380.0))]
    plan_coll = plan_short_track_stitches({1: long_a, 13: short_c1, 14: short_c2})
    assert not plan_coll.candidates
    assert {s["track_id"] for s in plan_coll.skipped} == {13, 14}


class _ScriptedOCRReader:
    def __init__(self, frame_map: dict[int, str]):
        self.frame_map = frame_map

    def readtext(self, image: np.ndarray, **kwargs):
        # Decode tagged frame index stored in (R=tens, G=ones) of torso center patch.
        h, w = image.shape[:2]
        patch = image[int(h * 0.28) : int(h * 0.48), int(w * 0.25) : int(w * 0.60), :]
        tens = int(round((float(np.median(patch[:, :, 0])) - 30.0) / 20.0))
        ones = int(round((float(np.median(patch[:, :, 1])) - 30.0) / 20.0))
        tag = tens * 10 + ones
        text = self.frame_map.get(tag)
        if not text:
            return []
        box = [[w * 0.3, h * 0.2], [w * 0.7, h * 0.2], [w * 0.7, h * 0.6], [w * 0.3, h * 0.6]]
        return [(box, text, 0.96)]


def test_load_clip_stitches_short_track_runs_ocr_recheck_and_ingests(tmp_path: Path, monkeypatch):
    clip = "99"
    fps = 60.0
    frame_count = 40
    width, height = 320, 240

    inputs_dir = tmp_path / "inputs"
    (inputs_dir / "track" / clip).mkdir(parents=True)
    (inputs_dir / "video").mkdir(parents=True)
    run_dir = tmp_path / "run"
    crops_dir = run_dir / "crops"
    run_dir.mkdir()
    crops_dir.mkdir()

    video_path = inputs_dir / "video" / f"{clip}.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.default_rng(7)
    base_texture = rng.integers(70, 170, (height, width, 3), dtype=np.uint8)
    # Give initial bucket-representative frames (0, 4, 8, ..., 36) sharpest edges so they
    # win initial per-bucket selection, while unsampled mid-bucket frames (2, 6, 14, 18, 22)
    # also pass quality > 0 and get picked by OCR recheck with >= 2-frame spacing.
    for f in range(frame_count):
        if f % 4 == 0:
            frame = base_texture.copy()
        elif f in (2, 6, 14, 18, 22):
            frame = cv2.GaussianBlur(base_texture, (3, 3), 0.7)
        else:
            frame = cv2.GaussianBlur(base_texture, (5, 5), 1.2)
        # Encode frame tag in (B=120, G=ones, R=tens) inside torso center.
        frame[72:90, 66:90, 0] = 120
        frame[72:90, 66:90, 1] = 30 + (f % 10) * 20
        frame[72:90, 66:90, 2] = 30 + (f // 10) * 20
        writer.write(frame)
    writer.release()

    # Track 1 has frames 0..9 and 11..39 (gap at frame 10 filled by short track 2).
    # Track 4 is an overlapping short track at frame 15 that must NOT stitch.
    rows = []
    for f in range(frame_count):
        if f != 10:
            rows.append(_row(1, f, (40.0, 20.0, 120.0, 200.0), fps=fps, video_id=clip))
    rows.append(_row(2, 10, (41.0, 20.0, 121.0, 200.0), fps=fps, video_id=clip))
    for f in (8, 9, 10, 11, 12):
        rows.append(_row(5, f, (200.0, 20.0, 280.0, 200.0), fps=fps, video_id=clip))
    rows.append(_row(4, 15, (205.0, 22.0, 285.0, 202.0), fps=fps, video_id=clip))
    for f in (13, 14, 15, 16, 17):
        rows.append(_row(6, f, (200.0, 20.0, 280.0, 200.0), fps=fps, video_id=clip))

    (inputs_dir / "track" / clip / "tracks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (inputs_dir / "track" / clip / "video_meta.json").write_text(
        json.dumps({"fps": fps, "frame_count": frame_count, "width": width, "height": height}),
        encoding="utf-8",
    )

    # Initial bucket picks (0, 4) read occluded "0"; unsampled recheck frames read "10".
    reader = _ScriptedOCRReader({0: "0", 4: "0", 2: "10", 6: "10", 14: "10", 18: "10", 22: "10"})
    ocr = JerseyNumberExtractor(reader=reader)
    app_ext = AppearanceExtractor(
        encoder=lambda rgb: np.ones(512, dtype=np.float32),
        model_name="unit-test-stitch-v1",
    )

    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=app_ext,
        jersey_extractor=ocr,
    )

    assert len(manifest["stitched_short_tracks"]) == 1
    assert manifest["stitched_short_tracks"][0]["short_track_id"] == 2
    assert manifest["stitched_short_tracks"][0]["target_track_id"] == 1
    assert any(s["track_id"] == 4 for s in manifest["skipped_tracks"])

    seg1 = next(s for s in segments if s.local_track_id == 1)
    assert seg1.observation_count == frame_count
    assert any(obs.frame_idx == 10 for obs in seg1.observations)
    assert manifest["ocr_recheck_segments"]

    # Verify segments can be extracted by DualStreamExtractor (ingest_lal_min_162 contract).
    dual = DualStreamExtractor(crops_dir, jersey_extractor=ocr, appearance_extractor=app_ext)
    feat1 = dual.extract(seg1)
    assert feat1.jersey is not None
    assert feat1.jersey.number == 10


def test_recover_short_overlaps_duplicate_bystander_standalone_and_post_canonical(
    tmp_path: Path, monkeypatch
):
    from app.features.appearance import AppearanceEmbedding
    from app.features.dual_stream import DualStreamFeature, TrackletSegment, TrackObservation
    from app.identity.matching import (
        IncrementalMatcher,
        PlayerProfile,
        PlayerPrototype,
    )
    from app.storage.database import connect, transaction
    from app.storage.dual_stream import (
        put_dual_stream_evidence,
        put_dual_stream_plan,
        read_dual_stream_snapshot,
    )
    from app.storage.repositories import Repository
    from app.workflows.incremental import (
        DecisionOutcome,
        IncrementalDecision,
        IncrementalPlan,
        assign_post_canonical_short_queries,
    )

    clip = "98"
    fps = 60.0
    frame_count = 45
    width, height = 360, 240

    inputs_dir = tmp_path / "inputs"
    (inputs_dir / "track" / clip).mkdir(parents=True)
    (inputs_dir / "video").mkdir(parents=True)
    run_dir = tmp_path / "run"
    crops_dir = run_dir / "crops"
    run_dir.mkdir()
    crops_dir.mkdir()

    video_path = inputs_dir / "video" / f"{clip}.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.default_rng(11)
    # Left strip (x<170) = yellow LAL textured, right strip (x>=170) = navy MIN textured
    base = rng.integers(-55, 56, (height, width, 3), dtype=np.int16)
    canvas = np.zeros((height, width, 3), dtype=np.int16)
    canvas[:, :170] = (45, 165, 195)
    canvas[:, 170:] = (140, 75, 55)
    frame_img = np.clip(canvas + base, 0, 255).astype(np.uint8)
    for _ in range(frame_count):
        writer.write(frame_img)
    writer.release()

    # Track 1 (LAL player left): frames 0..14 and 36..44 (21-frame gap)
    rows = [_row(1, f, (20.0, 20.0, 100.0, 190.0), fps=fps, video_id=clip) for f in range(15)]
    rows += [_row(1, f, (20.0, 20.0, 100.0, 190.0), fps=fps, video_id=clip) for f in range(36, 45)]
    # Track 9 (MIN bystander right/center): overlaps short Track 3 around frame 20
    rows += [
        _row(9, f, (190.0, 20.0, 270.0, 190.0), fps=fps, video_id=clip) for f in range(frame_count)
    ]
    # Short track 2 (duplicate of Track 1 at frame 5, high IoU, same appearance)
    rows.append(_row(2, 5, (23.0, 22.0, 103.0, 192.0), fps=fps, video_id=clip))
    # Short track 3 (kinematic continuation of Track 1 inside 21-frame gap at f=20, with bystander long track 10 at IoU ~ 0.29)
    rows.append(_row(3, 20, (21.0, 20.0, 101.0, 190.0), fps=fps, video_id=clip))
    rows += [_row(10, f, (65.0, 20.0, 145.0, 190.0), fps=fps, video_id=clip) for f in range(16, 24)]
    # Short track 4 (standalone 1-frame right side MIN crop at f=4, outside Track 9 bbox)
    rows.append(_row(4, 4, (280.0, 20.0, 345.0, 190.0), fps=fps, video_id=clip))

    (inputs_dir / "track" / clip / "tracks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (inputs_dir / "track" / clip / "video_meta.json").write_text(
        json.dumps({"fps": fps, "frame_count": frame_count, "width": width, "height": height}),
        encoding="utf-8",
    )

    def _side_enc(rgb: np.ndarray) -> np.ndarray:
        v = np.zeros(512, dtype=np.float32)
        if float(np.mean(rgb[:, :, 0])) > float(np.mean(rgb[:, :, 2])):
            v[0] = 1.0  # yellowish/warm -> axis 0
        else:
            v[1] = 1.0  # blueish/cool -> axis 1
        return v

    ocr = JerseyNumberExtractor(reader=_ScriptedOCRReader({}))
    app_ext = AppearanceExtractor(encoder=_side_enc, model_name="unit-test-recover-v1")
    monkeypatch.setattr(pipeline, "INPUT", inputs_dir)
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=app_ext,
        jersey_extractor=ocr,
        recover_short_overlaps=True,
    )

    stitched_by_sid = {e["short_track_id"]: e for e in manifest["stitched_short_tracks"]}
    assert stitched_by_sid[2]["stitch_mode"] == "duplicate"
    assert stitched_by_sid[2]["target_track_id"] == 1
    assert stitched_by_sid[3]["stitch_mode"] == "kinematic"
    assert stitched_by_sid[3]["target_track_id"] == 1
    assert 4 in manifest["standalone_short_tracks"]
    seg1 = next(s for s in segments if s.local_track_id == 1)
    assert seg1.observation_count == 25  # 24 base + 1 kinematic (Track 2 duplicate NOT merged)
    seg4 = next(s for s in segments if s.local_track_id == 4)
    assert seg4.observation_count == 1

    # Verify assign_post_canonical_short_queries resolves 1-frame query cleanly without mutating prototypes.
    v_min = np.zeros(512, dtype=np.float32)
    v_min[1] = 1.0
    db = connect(run_dir / "test-short-post.sqlite3")
    try:
        s1_a = TrackletSegment(
            "1_1_0",
            "1",
            1,
            0,
            10,
            0.0,
            10 / 60.0,
            11,
            tuple(
                TrackObservation("1", 1, f, f / 60.0, (10.0, 10.0, 50.0, 100.0), 0.9, None)
                for f in range(11)
            ),
        )
        s2_a = TrackletSegment(
            "2_1_0",
            "2",
            1,
            0,
            10,
            0.0,
            10 / 60.0,
            11,
            tuple(
                TrackObservation("2", 1, f, f / 60.0, (10.0, 10.0, 50.0, 100.0), 0.9, None)
                for f in range(11)
            ),
        )
        from app.features.jersey_number import JerseyNumberPrediction

        f1 = DualStreamFeature(
            "1_1_0",
            JerseyNumberPrediction(10, 0.95, True, {10: 1.9}, "10"),
            AppearanceEmbedding(v_min, 0.9, "unit-test-recover-v1"),
        )
        f2 = DualStreamFeature(
            "2_1_0",
            JerseyNumberPrediction(10, 0.95, True, {10: 1.9}, "10"),
            AppearanceEmbedding(v_min, 0.9, "unit-test-recover-v1"),
        )
        q4 = DualStreamFeature(
            seg4.segment_id,
            JerseyNumberPrediction(None, 0.0, False, {}),
            AppearanceEmbedding(v_min, 0.85, "unit-test-recover-v1"),
        )
        prof = PlayerProfile(
            "p10",
            "10号",
            10,
            (
                PlayerPrototype("pr1", "p10", "generic", f1, 0.95, 1),
                PlayerPrototype("pr2", "p10", "generic", f2, 0.95, 1),
            ),
            "active",
            1,
        )
        with transaction(db):
            Repository(db).ensure_match("m1")
            put_dual_stream_evidence(
                db,
                "m1",
                [s1_a, s2_a, seg4],
                [f1, f2, q4],
                {s.segment_id: f"h_{idx}" for idx, s in enumerate((s1_a, s2_a, seg4))},
            )
            plan0 = IncrementalPlan(
                "init",
                0,
                1,
                (
                    IncrementalDecision(
                        "1_1_0", DecisionOutcome.MATCHED_EXISTING, "p10", 0.0, 1.0, {}
                    ),
                    IncrementalDecision(
                        "2_1_0", DecisionOutcome.MATCHED_EXISTING, "p10", 0.0, 1.0, {}
                    ),
                    IncrementalDecision(
                        seg4.segment_id, DecisionOutcome.INSUFFICIENT, None, 1.0, 0.0, {}
                    ),
                ),
                (prof,),
                prof.prototypes,
                (seg4.segment_id,),
            )
            put_dual_stream_plan(db, "m1", plan0, players=(prof,))
            Repository(db).advance_revision("m1", 0, actor="automatic", reason="init", changes={})

        matcher = IncrementalMatcher(
            roles={"1_1_0": "player", "2_1_0": "player", seg4.segment_id: "player"},
            teams={"1_1_0": "MIN", "2_1_0": "MIN", seg4.segment_id: "MIN"},
        )
        res = assign_post_canonical_short_queries(db, match_id="m1", matcher=matcher)
        assert res.data["changed"] is True
        assert res.data["assigned"] == 1
        snap = read_dual_stream_snapshot(db, "m1")
        assert snap.assignments[seg4.segment_id] == "p10"
        assert len(snap.players[0].prototypes) == 2
    finally:
        db.close()


def test_post_l1a_stitch_merges_compatible_standalone_short(monkeypatch):
    from types import SimpleNamespace

    from app.features.dual_stream import TrackletSegment, TrackObservation

    def _segment(segment_id: str, track_id: int, frames: range) -> TrackletSegment:
        observations = tuple(
            TrackObservation("1", track_id, frame, frame / 60.0, (0.0, 0.0, 10.0, 20.0), 0.9)
            for frame in frames
        )
        return TrackletSegment(
            segment_id=segment_id,
            video_id="1",
            local_track_id=track_id,
            start_frame=observations[0].frame_idx,
            end_frame=observations[-1].frame_idx,
            start_time_s=observations[0].timestamp_s,
            end_time_s=observations[-1].timestamp_s,
            observation_count=len(observations),
            observations=observations,
        )

    def _sem(role: str, team: str) -> SimpleNamespace:
        return SimpleNamespace(role=role, team=team)

    monkeypatch.setattr(
        pipeline,
        "classify_segment_semantics",
        lambda records, model: _sem("player", "TEAM_A" if records else "unknown"),
    )
    target = _segment("1_1_0", 1, range(0, 10))
    short = _segment("1_2_5", 2, range(5, 6))
    candidate = SimpleNamespace(
        short_track_id=2,
        target_track_id=1,
        gap_frames=0,
        extrap_norm_err=0.0,
        same_frame_iou=0.1,
        reference_frame_idx=5,
    )
    segments, standalone, ledger = pipeline._post_l1a_stitch_standalone(
        clip="1",
        segments=[target, short],
        segment_semantics={"1_1_0": [{"role": "player"}], "1_2_5": [{"role": "player"}]},
        standalone_short_ids=[2],
        candidates=[candidate],
        team_model=object(),
    )
    assert [segment.segment_id for segment in segments] == ["1_1_0"]
    assert standalone == []
    assert ledger[0]["outcome"] == "accepted"
    assert segments[0].observation_count == 10


def test_post_l1a_stitch_rejects_backward_merge_that_changes_segment_id(monkeypatch):
    from types import SimpleNamespace

    from app.features.dual_stream import TrackletSegment, TrackObservation

    def _segment(segment_id: str, track_id: int, frames: range) -> TrackletSegment:
        observations = tuple(
            TrackObservation("1", track_id, frame, frame / 60.0, (0.0, 0.0, 10.0, 20.0), 0.9)
            for frame in frames
        )
        return TrackletSegment(
            segment_id=segment_id,
            video_id="1",
            local_track_id=track_id,
            start_frame=observations[0].frame_idx,
            end_frame=observations[-1].frame_idx,
            start_time_s=observations[0].timestamp_s,
            end_time_s=observations[-1].timestamp_s,
            observation_count=len(observations),
            observations=observations,
        )

    def _sem(role: str, team: str) -> SimpleNamespace:
        return SimpleNamespace(role=role, team=team)

    monkeypatch.setattr(
        pipeline,
        "classify_segment_semantics",
        lambda records, model: _sem("player", "TEAM_A" if records else "unknown"),
    )
    target = _segment("1_1_10", 1, range(10, 16))
    short = _segment("1_2_5", 2, range(5, 6))
    candidate = SimpleNamespace(
        short_track_id=2,
        target_track_id=1,
        gap_frames=4,
        extrap_norm_err=0.0,
        same_frame_iou=0.1,
        reference_frame_idx=5,
    )
    segments, standalone, ledger = pipeline._post_l1a_stitch_standalone(
        clip="1",
        segments=[target, short],
        segment_semantics={"1_1_10": [{"role": "player"}], "1_2_5": [{"role": "player"}]},
        standalone_short_ids=[2],
        candidates=[candidate],
        team_model=object(),
    )
    assert [segment.segment_id for segment in segments] == ["1_1_10", "1_2_5"]
    assert standalone == [2]
    assert ledger[0]["outcome"] == "rejected"
    assert ledger[0]["rule"] == "backward_merge_changes_segment_id"
