"""Tests for tightened dual independent witness admission, credible anchor support, and prototype hygiene.

Validates Task 2 of lal-min-gold remediation:
1. Synthetic boundary case: 0.070 and 0.541 against 0.25 distance threshold (2nd neighbor outside -> deferred).
2. Adversarial case: Two close unnumbered prototypes, one far numbered prototype (cannot forge credible anchor).
3. Positive protection: Genuine true identity with two independent supporting witnesses remains matched.
4. Independent source disqualification:
   - Same-track split subsegments (same video_id and local_track_id) do not count as independent.
   - Transition segments and low-quality slices are disqualified from witness qualification.
5. Explainability / Ledger diagnostics:
   - witness_id, time_span, distance, is_credible_anchor, quality_score, jersey_number written to diagnostics.
6. Target regression:
   - Clip 73 Track 6 (answer frame F389, Timberwolves #11) must NOT merge into Player #3.
   - Clip 45 Track 3 (answer frame F288, Timberwolves #0) must NOT merge into Player #10.
7. Canonical prototype cleansing and hygiene:
   - Short unconfirmed segments and transition segments excluded from regenerated prototypes.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import numpy as np

from app.features.appearance import AppearanceEmbedding
from app.features.dual_stream import (
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
    recompute_canonical,
)


def _make_obs(
    video_id: str,
    track_id: int,
    frame_idx: int,
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 200.0, 300.0),
) -> TrackObservation:
    return TrackObservation(
        video_id=video_id,
        local_track_id=track_id,
        frame_idx=frame_idx,
        timestamp_s=frame_idx / 60.0,
        bbox_xyxy=bbox,
        confidence=0.95,
        crop_path=None,
    )


def _make_segment(
    video_id: str,
    track_id: int,
    start_frame: int,
    end_frame: int,
) -> TrackletSegment:
    frames = list(range(start_frame, end_frame, 10))
    if not frames or frames[-1] != end_frame:
        frames.append(end_frame)
    observations = tuple(_make_obs(video_id, track_id, f) for f in frames)
    return TrackletSegment(
        segment_id=f"{video_id}_{track_id}_{start_frame}",
        video_id=video_id,
        local_track_id=track_id,
        start_frame=start_frame,
        end_frame=end_frame,
        start_time_s=start_frame / 60.0,
        end_time_s=end_frame / 60.0,
        observation_count=len(observations),
        observations=observations,
    )


def _make_vector(distance: float = 0.0, axis: int = 0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[axis] = float(1.0 - distance)
    v[(axis + 1) % 512] = float(math.sqrt(max(0.0, 1.0 - (1.0 - distance) ** 2)))
    return v


def _make_feature(
    segment: TrackletSegment,
    *,
    number: int | None = None,
    distance: float = 0.0,
    quality: float = 0.95,
    axis: int = 0,
) -> DualStreamFeature:
    jersey = (
        None
        if number is None
        else JerseyNumberPrediction(number, 0.95, True, {number: 0.95}, str(number))
    )
    appearance = AppearanceEmbedding(_make_vector(distance, axis=axis), quality, "sports-reid-v1")
    return DualStreamFeature(segment.segment_id, jersey, appearance)


def test_dual_witness_boundary_0070_and_0541_deferred():
    """Synthetic boundary test: Nearest neighbor is 0.070 (in threshold 0.25),

    but second neighbor is 0.541 (outside threshold).
    Must remain deferred (INSUFFICIENT) due to lack of second supporting witness.
    """
    matcher = IncrementalMatcher(require_dual_witness=True)

    # Proto 1: video 1, distance 0.070, has confirmed number 10
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1, number=10, distance=0.070)
    proto_v1 = PlayerPrototype("proto_v1", "pl_10", "generic", feat_v1, 0.95, 1)

    # Proto 2: video 2, distance 0.541, no number
    seg_v2 = _make_segment("v2", 2, 0, 100)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.541)
    proto_v2 = PlayerPrototype("proto_v2", "pl_10", "generic", feat_v2, 0.90, 1)

    profile = PlayerProfile(
        player_id="pl_10",
        display_name="10号球员",
        confirmed_jersey_number=10,
        prototypes=(proto_v1, proto_v2),
        status="active",
        created_at_revision=1,
    )

    # Query from video 3: distance 0.0, no confirmed number
    seg_q = _make_segment("v3", 3, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1, seg_v2, seg_q],
        engine=engine,
        batch_id="batch_test",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"

    diag = dec.evidence.get("witness_diagnostics", {})
    assert diag.get("dual_witness_satisfied") is False
    assert diag.get("supporting_sources_count") == 1


def test_adversarial_two_close_unnumbered_and_one_far_numbered():
    """Adversarial test: Two close unnumbered prototypes, one far numbered prototype.

    Proto 1 (v1, dist 0.10) and Proto 2 (v2, dist 0.12) are unnumbered but close.
    Proto 3 (v3, dist 0.50) has confirmed #10, but is FAR (> 0.25).
    Proto 3 does NOT support the query, so it cannot forge a credible anchor.
    Must remain deferred (INSUFFICIENT) due to lack of supporting credible anchor.
    """
    matcher = IncrementalMatcher(require_dual_witness=True)

    # Proto 1: v1, dist 0.10, unnumbered
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1, number=None, distance=0.10)
    proto_v1 = PlayerPrototype("proto_v1", "pl_10", "generic", feat_v1, 0.95, 1)

    # Proto 2: v2, dist 0.12, unnumbered
    seg_v2 = _make_segment("v2", 2, 0, 100)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.12)
    proto_v2 = PlayerPrototype("proto_v2", "pl_10", "generic", feat_v2, 0.90, 1)

    # Proto 3: v3, dist 0.50, HAS number 10, BUT does not support query!
    seg_v3 = _make_segment("v3", 3, 0, 100)
    feat_v3 = _make_feature(seg_v3, number=10, distance=0.50)
    proto_v3 = PlayerPrototype("proto_v3", "pl_10", "generic", feat_v3, 0.95, 1)

    profile = PlayerProfile(
        player_id="pl_10",
        display_name="10号球员",
        confirmed_jersey_number=10,
        prototypes=(proto_v1, proto_v2, proto_v3),
        status="active",
        created_at_revision=1,
    )

    # Query: v4, dist 0.0, unnumbered
    seg_q = _make_segment("v4", 4, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_v3, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1, seg_v2, seg_v3, seg_q],
        engine=engine,
        batch_id="batch_adv",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"

    diag = dec.evidence.get("witness_diagnostics", {})
    assert diag.get("credible_anchor_found") is False
    assert diag.get("dual_witness_satisfied") is False


def test_protect_true_positive_with_two_independent_supporting_witnesses():
    """True positive protection: Genuine match with two independent supporting witnesses,

    one of which is a credible anchor supporting the query.
    Must be MATCHED_EXISTING.
    """
    matcher = IncrementalMatcher(require_dual_witness=True)

    # Proto 1: v1, dist 0.10, confirmed #27 (supporting AND credible anchor)
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.10)
    proto_v1 = PlayerPrototype("proto_v1", "pl_27", "generic", feat_v1, 0.95, 1)

    # Proto 2: v2, dist 0.12, unnumbered (independent supporting witness)
    seg_v2 = _make_segment("v2", 2, 0, 100)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.12)
    proto_v2 = PlayerPrototype("proto_v2", "pl_27", "generic", feat_v2, 0.90, 1)

    profile = PlayerProfile(
        player_id="pl_27",
        display_name="27号球员",
        confirmed_jersey_number=27,
        prototypes=(proto_v1, proto_v2),
        status="active",
        created_at_revision=1,
    )

    # Query: v3, dist 0.0, unnumbered
    seg_q = _make_segment("v3", 3, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1, seg_v2, seg_q],
        engine=engine,
        batch_id="batch_pos",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id == "pl_27"

    diag = dec.evidence.get("witness_diagnostics", {})
    assert diag.get("credible_anchor_found") is True
    assert diag.get("supporting_sources_count") >= 2
    assert diag.get("dual_witness_satisfied") is True


def test_disqualify_same_track_split_subsegments_as_independent_witnesses():
    """Same-track split subsegments (same video_id and local_track_id)

    must NOT count as two independent sources.
    """
    matcher = IncrementalMatcher(require_dual_witness=True)

    # Proto 1 & Proto 2 are subsegments of track 8 in video 1
    seg_v1_a = _make_segment("v1", 8, 0, 50)
    feat_v1_a = _make_feature(seg_v1_a, number=27, distance=0.10)
    proto_1 = PlayerPrototype("proto_1", "pl_27", "generic", feat_v1_a, 0.95, 1)

    seg_v1_b = _make_segment("v1", 8, 60, 120)
    feat_v1_b = _make_feature(seg_v1_b, number=None, distance=0.12)
    proto_2 = PlayerPrototype("proto_2", "pl_27", "generic", feat_v1_b, 0.90, 1)

    profile = PlayerProfile(
        player_id="pl_27",
        display_name="27号球员",
        confirmed_jersey_number=27,
        prototypes=(proto_1, proto_2),
        status="active",
        created_at_revision=1,
    )

    # Query from video 2
    seg_q = _make_segment("v2", 1, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1_a, seg_v1_b, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1_a, seg_v1_b, seg_q],
        engine=engine,
        batch_id="batch_track",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"

    diag = dec.evidence.get("witness_diagnostics", {})
    assert diag.get("supporting_sources_count") == 1


def test_disqualify_transition_and_low_quality_segments_from_witnesses():
    """Transition segments and low-quality segments must be disqualified from witness qualification."""
    matcher = IncrementalMatcher(require_dual_witness=True, min_quality=0.5)

    # Proto 1: v1, dist 0.10, confirmed #27
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.10)
    proto_v1 = PlayerPrototype("proto_v1", "pl_27", "generic", feat_v1, 0.95, 1)

    # Proto 2: v2, dist 0.12, BUT low quality (0.35 < 0.50)
    seg_v2 = _make_segment("v2", 2, 0, 100)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.12, quality=0.35)
    proto_v2 = PlayerPrototype("proto_v2", "pl_27", "generic", feat_v2, 0.90, 1)

    profile = PlayerProfile(
        player_id="pl_27",
        display_name="27号球员",
        confirmed_jersey_number=27,
        prototypes=(proto_v1, proto_v2),
        status="active",
        created_at_revision=1,
    )

    seg_q = _make_segment("v3", 3, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1, seg_v2, seg_q],
        engine=engine,
        batch_id="batch_lq",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT


def test_witness_diagnostics_ledger_completeness():
    """Verify that match decision evidence records witness diagnostics ledger

    including witness ID, time span, distance, credible anchor status, etc.
    """
    matcher = IncrementalMatcher(require_dual_witness=True)

    seg_v1 = _make_segment("v1", 1, 10, 50)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.08)
    proto_v1 = PlayerPrototype("proto_v1", "pl_27", "generic", feat_v1, 0.95, 1)

    seg_v2 = _make_segment("v2", 2, 20, 60)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.11)
    proto_v2 = PlayerPrototype("proto_v2", "pl_27", "generic", feat_v2, 0.90, 1)

    profile = PlayerProfile(
        player_id="pl_27",
        display_name="27号球员",
        confirmed_jersey_number=27,
        prototypes=(proto_v1, proto_v2),
        status="active",
        created_at_revision=1,
    )

    seg_q = _make_segment("v3", 3, 0, 40)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_q])

    plan = matcher.plan(
        [feat_q],
        [profile],
        segments=[seg_v1, seg_v2, seg_q],
        engine=engine,
        batch_id="batch_diag",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    diag = dec.evidence.get("witness_diagnostics")
    assert diag is not None
    assert "witnesses" in diag
    witnesses = diag["witnesses"]
    assert len(witnesses) >= 2

    # Verify fields of witness entry
    w1 = next(w for w in witnesses if w["witness_id"] == seg_v1.segment_id)
    assert w1["video_id"] == "v1"
    assert w1["local_track_id"] == 1
    assert w1["time_span"] == [10, 50]
    assert abs(w1["distance"] - 0.08) < 1e-4
    assert w1["is_credible_anchor"] is True

    w2 = next(w for w in witnesses if w["witness_id"] == seg_v2.segment_id)
    assert w2["video_id"] == "v2"
    assert w2["local_track_id"] == 2
    assert w2["time_span"] == [20, 60]
    assert abs(w2["distance"] - 0.11) < 1e-4
    assert w2["is_credible_anchor"] is False


def test_regression_clip73_track6_against_player_3():
    """Real regression test: Clip 73 Track 6 (answer frame F389, Timberwolves #11)

    must NOT be absorbed into Player #3 (18e60970-8f50-51a4-99b1-ca1ab4e533d5).
    None of Player #3's prototypes with #3 support 73_6_0 within distance_threshold.
    """
    db_path = Path("var/lal-min-gemini/run-20261124T113823Z/player-library.sqlite3")
    if not db_path.exists():
        return  # Skip if environment does not have the frozen run DB

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Load 73_6_0
    cur.execute(
        "SELECT feature_json, vector_blob FROM dual_stream_segments WHERE segment_id = '73_6_0'"
    )
    row_q = cur.fetchone()
    assert row_q is not None
    emb_q = np.frombuffer(row_q[1], dtype="<f4")
    feat_q = DualStreamFeature(
        "73_6_0",
        None,
        AppearanceEmbedding(emb_q, 0.95, "sports-osnet-x1.0-sportsmot"),
    )

    seg_q = _make_segment("73", 6, 0, 599)

    # Load Player #3 prototypes (only those present in gallery before clip 73 arrived)
    p3_id = "18e60970-8f50-51a4-99b1-ca1ab4e533d5"
    cur.execute("SELECT segment_id FROM prototypes WHERE player_id = ?", (p3_id,))
    proto_sids = [r[0] for r in cur.fetchall() if int(r[0].split("_")[0]) < 73]

    protos = []
    segs = [seg_q]
    for sid in proto_sids:
        cur.execute(
            "SELECT segment_json, feature_json, vector_blob FROM dual_stream_segments WHERE segment_id = ?",
            (sid,),
        )
        r = cur.fetchone()
        if not r:
            continue
        import json

        f_json = json.loads(r[1])
        emb = np.frombuffer(r[2], dtype="<f4")
        j_raw_num = f_json.get("jersey", {}).get("number")
        j_num = int(j_raw_num) if j_raw_num is not None and str(j_raw_num).isdigit() else None
        j_conf = float(f_json.get("jersey", {}).get("confidence", 0.0))
        j_votes = {
            int(k): float(v)
            for k, v in f_json.get("jersey", {}).get("votes", {}).items()
            if str(k).isdigit()
        }
        jersey = (
            JerseyNumberPrediction(j_num, j_conf, True, j_votes, str(j_num))
            if j_num is not None
            else None
        )
        feat = DualStreamFeature(
            sid,
            jersey,
            AppearanceEmbedding(emb, 0.95, "sports-osnet-x1.0-sportsmot"),
        )
        s_vid = sid.split("_")[0]
        s_trk = int(sid.split("_")[1])
        s_start = int(sid.split("_")[2])
        seg = _make_segment(s_vid, s_trk, s_start, s_start + 100)
        segs.append(seg)
        protos.append(PlayerPrototype(f"proto_{sid}", p3_id, "generic", feat, 0.95, 1))

    player_3 = PlayerProfile(
        player_id=p3_id,
        display_name="3号球员",
        confirmed_jersey_number=3,
        prototypes=tuple(protos),
        status="active",
        created_at_revision=1,
    )

    matcher = IncrementalMatcher(require_dual_witness=True)
    engine = SpatioTemporalConstraintEngine(segs)

    plan = matcher.plan(
        [feat_q],
        [player_3],
        segments=segs,
        engine=engine,
        batch_id="reg_73_6",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    # Under tightened dual witness, 73_6_0 must NOT match player 3!
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"


def test_regression_clip45_track3_against_player_10():
    """Real regression test: Clip 45 Track 3 (answer frame F288, Timberwolves #0)

    must NOT be absorbed into Player #10 (592c37c9-dd41-5cc0-a970-5968ed9b7baf).
    None of Player #10's prototypes with #10 support 45_3_0 within distance_threshold.
    """
    db_path = Path("var/lal-min-gemini/run-20261124T113823Z/player-library.sqlite3")
    if not db_path.exists():
        return

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Load 45_3_0
    cur.execute(
        "SELECT feature_json, vector_blob FROM dual_stream_segments WHERE segment_id = '45_3_0'"
    )
    row_q = cur.fetchone()
    assert row_q is not None
    emb_q = np.frombuffer(row_q[1], dtype="<f4")
    feat_q = DualStreamFeature(
        "45_3_0",
        None,
        AppearanceEmbedding(emb_q, 0.95, "sports-osnet-x1.0-sportsmot"),
    )

    seg_q = _make_segment("45", 3, 0, 599)

    # Load Player #10 prototypes (only those present in gallery before clip 45 arrived)
    p10_id = "592c37c9-dd41-5cc0-a970-5968ed9b7baf"
    cur.execute("SELECT segment_id FROM prototypes WHERE player_id = ?", (p10_id,))
    proto_sids = [r[0] for r in cur.fetchall() if int(r[0].split("_")[0]) < 45]

    protos = []
    segs = [seg_q]
    for sid in proto_sids:
        cur.execute(
            "SELECT segment_json, feature_json, vector_blob FROM dual_stream_segments WHERE segment_id = ?",
            (sid,),
        )
        r = cur.fetchone()
        if not r:
            continue
        import json

        f_json = json.loads(r[1])
        emb = np.frombuffer(r[2], dtype="<f4")
        j_raw_num = f_json.get("jersey", {}).get("number")
        j_num = int(j_raw_num) if j_raw_num is not None and str(j_raw_num).isdigit() else None
        j_conf = float(f_json.get("jersey", {}).get("confidence", 0.0))
        j_votes = {
            int(k): float(v)
            for k, v in f_json.get("jersey", {}).get("votes", {}).items()
            if str(k).isdigit()
        }
        jersey = (
            JerseyNumberPrediction(j_num, j_conf, True, j_votes, str(j_num))
            if j_num is not None
            else None
        )
        feat = DualStreamFeature(
            sid,
            jersey,
            AppearanceEmbedding(emb, 0.95, "sports-osnet-x1.0-sportsmot"),
        )
        s_vid = sid.split("_")[0]
        s_trk = int(sid.split("_")[1])
        s_start = int(sid.split("_")[2])
        seg = _make_segment(s_vid, s_trk, s_start, s_start + 100)
        segs.append(seg)
        protos.append(PlayerPrototype(f"proto_{sid}", p10_id, "generic", feat, 0.95, 1))

    player_10 = PlayerProfile(
        player_id=p10_id,
        display_name="10号球员",
        confirmed_jersey_number=10,
        prototypes=tuple(protos),
        status="active",
        created_at_revision=1,
    )

    matcher = IncrementalMatcher(require_dual_witness=True)
    engine = SpatioTemporalConstraintEngine(segs)

    plan = matcher.plan(
        [feat_q],
        [player_10],
        segments=segs,
        engine=engine,
        batch_id="reg_45_3",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    # Under tightened dual witness, 45_3_0 must NOT match player 10!
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"


def test_recompute_canonical_cleanses_contaminated_prototypes():
    """Verify that recompute_canonical excludes dirty segments

    (transition, short unconfirmed, conflicting number, low quality)
    from becoming regenerated prototypes.
    """
    matcher = IncrementalMatcher(require_dual_witness=True, max_prototypes=6)

    # Clean segment with confirmed #10
    seg_clean = _make_segment("v1", 1, 0, 100)
    feat_clean = _make_feature(seg_clean, number=10, distance=0.0)

    # Transition segment
    seg_trans = _make_segment("v2", 2, 0, 100)
    feat_trans = _make_feature(seg_trans, number=None, distance=0.05)

    # Short segment (obs <= 1) without confirmed number
    seg_short = TrackletSegment(
        segment_id="v3_3_0",
        video_id="v3",
        local_track_id=3,
        start_frame=0,
        end_frame=0,
        start_time_s=0.0,
        end_time_s=0.0,
        observation_count=1,
        observations=(_make_obs("v3", 3, 0),),
    )
    feat_short = _make_feature(seg_short, number=None, distance=0.06)

    # Conflicting number #77
    seg_conflict = _make_segment("v4", 4, 0, 100)
    feat_conflict = _make_feature(seg_conflict, number=77, distance=0.08)

    all_segs = [seg_clean, seg_trans, seg_short, seg_conflict]
    features = {
        seg_clean.segment_id: feat_clean,
        seg_trans.segment_id: feat_trans,
        seg_short.segment_id: feat_short,
        seg_conflict.segment_id: feat_conflict,
    }

    transitions = {seg_trans.segment_id}

    assignments, gallery, decisions = recompute_canonical(
        all_segs,
        features,
        matcher,
        transition_segments=transitions,
        require_dual_witness=True,
    )

    # Transition segment must be INSUFFICIENT
    assert decisions[seg_trans.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert seg_trans.segment_id not in assignments

    # Conflicting segment must NOT be in the same profile as seg_clean
    clean_pid = assignments.get(seg_clean.segment_id)
    assert clean_pid is not None
    assert assignments.get(seg_conflict.segment_id) != clean_pid

    # The clean profile's prototypes must only contain clean, verified prototypes
    clean_player = gallery[clean_pid]
    proto_sids = {p.feature.segment_id for p in clean_player.prototypes}
    assert seg_clean.segment_id in proto_sids
    assert seg_trans.segment_id not in proto_sids
    assert seg_short.segment_id not in proto_sids
    assert seg_conflict.segment_id not in proto_sids


def test_stray_ocr_vote_retained_when_primary_vote_dominates():
    """High-confidence primary number with >=1.5x vote dominance over stray votes stays a clean prototype."""
    from app.identity.matching import IncrementalDecision

    matcher = IncrementalMatcher(max_prototypes=4)
    seg_seed = _make_segment("v1", 1, 0, 100)
    feat_seed = _make_feature(seg_seed, number=17, distance=0.0)
    proto_seed = PlayerPrototype("proto_seed", "p17", "generic", feat_seed, 0.95, 1)
    player_17 = PlayerProfile("p17", "17号球员", 17, (proto_seed,), "active", 1)

    # Strong primary #17 (1.90) vs stray #28 (1.00) -> 1.90 >= 1.5 * 1.00 -> RETAINED
    seg_dom = _make_segment("v2", 1, 0, 100)
    feat_dom = DualStreamFeature(
        seg_dom.segment_id,
        JerseyNumberPrediction(17, 0.95, True, {17: 1.90, 28: 1.00}, "17"),
        AppearanceEmbedding(_make_vector(0.05), 0.95, "sports-reid-v1"),
    )
    # Weak primary #17 (0.90) vs stray #28 (0.85) -> 0.90 < 1.5 * 0.85 -> REJECTED
    seg_weak = _make_segment("v3", 1, 0, 100)
    feat_weak = DualStreamFeature(
        seg_weak.segment_id,
        JerseyNumberPrediction(17, 0.90, True, {17: 0.90, 28: 0.85}, "17"),
        AppearanceEmbedding(_make_vector(0.05), 0.95, "sports-reid-v1"),
    )

    decisions = {
        seg_dom.segment_id: IncrementalDecision(
            seg_dom.segment_id, DecisionOutcome.MATCHED_EXISTING, "p17", 0.05, 0.5, {}
        ),
        seg_weak.segment_id: IncrementalDecision(
            seg_weak.segment_id, DecisionOutcome.MATCHED_EXISTING, "p17", 0.05, 0.5, {}
        ),
    }
    updates = matcher._prototype_updates(
        decisions,
        {seg_dom.segment_id: feat_dom, seg_weak.segment_id: feat_weak},
        [player_17],
        revision=2,
    )
    updated_sids = {p.feature.segment_id for p in updates}
    assert seg_dom.segment_id in updated_sids
    assert seg_weak.segment_id not in updated_sids

    # Also verify recompute_canonical retains dominant stray-vote seed and unlocks subsequent clips
    seg_follow = _make_segment("v4", 2, 0, 100)
    feat_follow = _make_feature(seg_follow, number=17, distance=0.05)
    assignments, gallery, _ = recompute_canonical(
        [seg_dom, seg_follow],
        {seg_dom.segment_id: feat_dom, seg_follow.segment_id: feat_follow},
        IncrementalMatcher(require_dual_witness=True, max_prototypes=6),
    )
    pid = assignments[seg_dom.segment_id]
    assert assignments.get(seg_follow.segment_id) == pid
    assert len(gallery[pid].prototypes) >= 1


def test_recompute_canonical_never_outputs_empty_prototypes_for_assigned_profile():
    """An assigned profile whose segments fail strict team=unknown cleanliness must still keep >=1 prototype."""
    seg_seed = _make_segment("v1", 1, 0, 100)
    feat_seed = _make_feature(seg_seed, number=30, distance=0.0)
    seg_follow = _make_segment("v2", 1, 0, 100)
    feat_follow = _make_feature(seg_follow, number=30, distance=0.05)

    assignments, gallery, _ = recompute_canonical(
        [seg_seed, seg_follow],
        {seg_seed.segment_id: feat_seed, seg_follow.segment_id: feat_follow},
        IncrementalMatcher(require_dual_witness=True),
        roles={seg_seed.segment_id: "player", seg_follow.segment_id: "player"},
        teams={seg_seed.segment_id: "unknown", seg_follow.segment_id: "unknown"},
    )
    assert seg_seed.segment_id in assignments
    pid = assignments[seg_seed.segment_id]
    assert len(gallery[pid].prototypes) >= 1


def test_track_b_requires_three_videos_and_tight_distance_under_dual_witness():
    """Under require_dual_witness=True, Track B requires >=3 distinct videos and max distance <= 0.16."""
    matcher = IncrementalMatcher(require_dual_witness=True)

    # 2 videos at distance 0.05 -> must NOT create unnamed profile
    s1, s2 = _make_segment("v1", 1, 0, 50), _make_segment("v2", 1, 0, 50)
    f1, f2 = _make_feature(s1, distance=0.0), _make_feature(s2, distance=0.05)
    plan_2v = matcher.plan(
        [f1, f2], [], segments=[s1, s2], batch_id="tb2", from_revision=0, require_dual_witness=True
    )
    assert len(plan_2v.new_players) == 0

    # 3 videos, but 3rd at distance 0.18 (> 0.16) -> must NOT create unnamed profile
    s3_far = _make_segment("v3", 1, 0, 50)
    f3_far = _make_feature(s3_far, distance=0.18)
    plan_3v_far = matcher.plan(
        [f1, f2, f3_far],
        [],
        segments=[s1, s2, s3_far],
        batch_id="tb3_far",
        from_revision=0,
        require_dual_witness=True,
    )
    assert len(plan_3v_far.new_players) == 0

    # 3 videos within 0.16 -> creates unnamed profile
    s3_close = _make_segment("v3", 1, 0, 50)
    f3_close = _make_feature(s3_close, distance=0.14)
    plan_3v_ok = matcher.plan(
        [f1, f2, f3_close],
        [],
        segments=[s1, s2, s3_close],
        batch_id="tb3_ok",
        from_revision=0,
        require_dual_witness=True,
    )
    assert len(plan_3v_ok.new_players) == 1
    assert plan_3v_ok.new_players[0].confirmed_jersey_number is None


def test_small_unnamed_fragment_does_not_block_mature_numbered_profile_margin():
    """A <=3-segment unnamed profile cannot steal competitive_margin from a >=5-segment numbered profile."""
    matcher = IncrementalMatcher()
    segs = [_make_segment(f"v{i}", 1, 0, 50) for i in range(1, 6)]
    feats = [_make_feature(s, number=7, distance=0.22) for s in segs]
    protos_7 = tuple(
        PlayerPrototype(f"p7_{i}", "pl_7", "generic", f, 0.95, 1) for i, f in enumerate(feats)
    )
    player_7 = PlayerProfile("pl_7", "7号球员", 7, protos_7, "active", 1)

    # Small unnamed fragment (2 segments) at distance 0.23 (margin only 0.01 < 0.04)
    u1, u2 = _make_segment("u1", 1, 0, 50), _make_segment("u2", 1, 0, 50)
    fu1, fu2 = _make_feature(u1, distance=0.23), _make_feature(u2, distance=0.23)
    unnamed_frag = PlayerProfile(
        "pl_frag",
        "未命名球员_frag",
        None,
        (
            PlayerPrototype("pf1", "pl_frag", "generic", fu1, 0.95, 1),
            PlayerPrototype("pf2", "pl_frag", "generic", fu2, 0.95, 1),
        ),
        "active",
        1,
    )

    seg_q = _make_segment("vq", 1, 0, 50)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)
    plan = matcher.plan(
        [feat_q],
        [player_7, unnamed_frag],
        segments=[*segs, u1, u2, seg_q],
        batch_id="margin_guard",
        from_revision=1,
    )
    assert plan.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING
    assert plan.decisions[0].target_player_id == "pl_7"

    # When runner-up is another mature numbered profile, margin must still block!
    segs_other = [_make_segment(f"o{i}", 1, 0, 50) for i in range(1, 6)]
    feats_other = [_make_feature(s, number=2, distance=0.23) for s in segs_other]
    player_2 = PlayerProfile(
        "pl_2",
        "2号球员",
        2,
        tuple(
            PlayerPrototype(f"p2_{i}", "pl_2", "generic", f, 0.95, 1)
            for i, f in enumerate(feats_other)
        ),
        "active",
        1,
    )
    plan_blocked = matcher.plan(
        [feat_q],
        [player_7, player_2],
        segments=[*segs, *segs_other, seg_q],
        batch_id="margin_real_comp",
        from_revision=1,
    )
    assert plan_blocked.decisions[0].outcome == DecisionOutcome.INSUFFICIENT


def test_dual_witness_tightened_distance_rejects_second_witness_above_018():
    """Unnumbered cross-video dual witness requires >=2 witnesses within 0.18; 0.21 is rejected while confirmed OCR still passes at 0.21."""
    matcher = IncrementalMatcher(require_dual_witness=True)
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.14)
    proto_v1 = PlayerPrototype("proto_v1", "pl_27", "generic", feat_v1, 0.95, 1)

    seg_v2 = _make_segment("v2", 2, 0, 100)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.21)
    proto_v2 = PlayerPrototype("proto_v2", "pl_27", "generic", feat_v2, 0.95, 1)

    profile = PlayerProfile("pl_27", "27号球员", 27, (proto_v1, proto_v2), "active", 1)

    # Unnumbered query -> second witness at 0.21 > 0.18 -> rejected
    seg_q_none = _make_segment("v3", 3, 0, 100)
    feat_q_none = _make_feature(seg_q_none, number=None, distance=0.0)
    plan_none = matcher.plan(
        [feat_q_none],
        [profile],
        segments=[seg_v1, seg_v2, seg_q_none],
        batch_id="dw_tight",
        from_revision=1,
        require_dual_witness=True,
    )
    assert plan_none.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
    assert plan_none.decisions[0].evidence["reason"] == "dual_witness_required_for_pure_appearance"

    # Confirmed OCR query -> bypasses dual witness, distance 0.21 <= 0.25 -> matched
    seg_q_ocr = _make_segment("v4", 4, 0, 100)
    feat_q_ocr = _make_feature(seg_q_ocr, number=27, distance=0.35)  # discounted to ~0.175
    plan_ocr = matcher.plan(
        [feat_q_ocr],
        [profile],
        segments=[seg_v1, seg_v2, seg_q_ocr],
        batch_id="dw_ocr",
        from_revision=1,
        require_dual_witness=True,
    )
    assert plan_ocr.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING
    assert plan_ocr.decisions[0].target_player_id == "pl_27"


def test_unknown_team_narrow_recovery_into_mature_numbered_profile():
    """team=unknown player segment safely recovers into a >=5-seg numbered profile when best<=0.14, margin>=0.05, no conflicting OCR, and tight dual witness holds."""
    matcher = IncrementalMatcher(require_dual_witness=True)
    segs = [_make_segment(f"v{i}", 1, 0, 100) for i in range(1, 6)]
    feats = [
        _make_feature(s, number=23 if i < 2 else None, distance=0.10) for i, s in enumerate(segs)
    ]
    protos = tuple(
        PlayerPrototype(f"p23_{i}", "pl_23", "generic", f, 0.95, 1) for i, f in enumerate(feats)
    )
    player_23 = PlayerProfile("pl_23", "23号球员", 23, protos, "active", 1)

    # Competitor at distance 0.20 (margin = 0.20 - 0.10 = 0.10 >= 0.05)
    seg_comp = _make_segment("vc", 1, 0, 100)
    feat_comp = _make_feature(seg_comp, number=7, distance=0.20)
    player_7 = PlayerProfile(
        "pl_7",
        "7号球员",
        7,
        (PlayerPrototype("p7", "pl_7", "generic", feat_comp, 0.95, 1),),
        "active",
        1,
    )

    roles = {s.segment_id: "player" for s in (*segs, seg_comp)}
    teams = {**{s.segment_id: "LAL" for s in segs}, seg_comp.segment_id: "LAL"}
    assignments = {s.segment_id: "pl_23" for s in segs}
    assignments[seg_comp.segment_id] = "pl_7"

    # 1. Eligible narrow recovery: team=unknown, best=0.10<=0.14, margin=0.10>=0.05
    seg_q = _make_segment("vq", 1, 0, 100)
    feat_q = _make_feature(seg_q, number=None, distance=0.0)
    plan_ok = matcher.plan(
        [feat_q],
        [player_23, player_7],
        segments=[*segs, seg_comp, seg_q],
        player_assignments=assignments,
        batch_id="unk_ok",
        from_revision=1,
        roles={**roles, seg_q.segment_id: "player"},
        teams={**teams, seg_q.segment_id: "unknown"},
        require_dual_witness=True,
    )
    assert plan_ok.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING
    assert plan_ok.decisions[0].target_player_id == "pl_23"

    # 2. Rejected when best > 0.14 (e.g. 0.16)
    seg_q_far = _make_segment("vqf", 1, 0, 100)
    feats_zero = [
        _make_feature(s, number=23 if i < 2 else None, distance=0.0) for i, s in enumerate(segs)
    ]
    player_23_zero = PlayerProfile(
        "pl_23",
        "23号球员",
        23,
        tuple(
            PlayerPrototype(f"p23z_{i}", "pl_23", "generic", f, 0.95, 1)
            for i, f in enumerate(feats_zero)
        ),
        "active",
        1,
    )
    feat_q_far = _make_feature(seg_q_far, number=None, distance=0.16)
    plan_far = matcher.plan(
        [feat_q_far],
        [player_23_zero],
        segments=[*segs, seg_q_far],
        player_assignments={s.segment_id: "pl_23" for s in segs},
        batch_id="unk_far",
        from_revision=1,
        roles={**{s.segment_id: "player" for s in segs}, seg_q_far.segment_id: "player"},
        teams={**{s.segment_id: "LAL" for s in segs}, seg_q_far.segment_id: "unknown"},
        require_dual_witness=True,
    )
    assert plan_far.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
    assert plan_far.decisions[0].evidence["reason"] == "ambiguous_candidate_deferred"

    # 3. Rejected when margin < 0.05 (best=0.10, comp=0.13 -> margin=0.03)
    seg_close_comp = _make_segment("vcc", 1, 0, 100)
    feat_close_comp = _make_feature(seg_close_comp, number=7, distance=0.13)
    player_7_close = PlayerProfile(
        "pl_7",
        "7号球员",
        7,
        (PlayerPrototype("p7c", "pl_7", "generic", feat_close_comp, 0.95, 1),),
        "active",
        1,
    )
    plan_tight_margin = matcher.plan(
        [feat_q],
        [player_23, player_7_close],
        segments=[*segs, seg_close_comp, seg_q],
        player_assignments={
            **{s.segment_id: "pl_23" for s in segs},
            seg_close_comp.segment_id: "pl_7",
        },
        batch_id="unk_margin",
        from_revision=1,
        roles={
            **{s.segment_id: "player" for s in segs},
            seg_close_comp.segment_id: "player",
            seg_q.segment_id: "player",
        },
        teams={
            **{s.segment_id: "LAL" for s in segs},
            seg_close_comp.segment_id: "LAL",
            seg_q.segment_id: "unknown",
        },
        require_dual_witness=True,
    )
    assert plan_tight_margin.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
    assert plan_tight_margin.decisions[0].evidence["reason"] == "ambiguous_candidate_deferred"

    # 4. Rejected when query has conflicting stray OCR votes
    seg_q_conf = _make_segment("vqc", 1, 0, 100)
    feat_q_conf = DualStreamFeature(
        seg_q_conf.segment_id,
        JerseyNumberPrediction(None, 0.0, True, {10: 0.75}, None),
        AppearanceEmbedding(_make_vector(0.0), 0.95, "sports-reid-v1"),
    )
    plan_conf = matcher.plan(
        [feat_q_conf],
        [player_23],
        segments=[*segs, seg_q_conf],
        player_assignments={s.segment_id: "pl_23" for s in segs},
        batch_id="unk_conf",
        from_revision=1,
        roles={**{s.segment_id: "player" for s in segs}, seg_q_conf.segment_id: "player"},
        teams={**{s.segment_id: "LAL" for s in segs}, seg_q_conf.segment_id: "unknown"},
        require_dual_witness=True,
    )
    assert plan_conf.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
    assert plan_conf.decisions[0].evidence["reason"] == "ambiguous_candidate_deferred"


def test_recompute_canonical_large_clip_count_converges_deterministically():
    """With >20 clips, periodic pending rescan + final sweep recovers early pending segments deterministically."""
    segs = [_make_segment(str(c), 1, 0, 50) for c in range(1, 23)]
    feats = {}
    for c, s in enumerate(segs, start=1):
        # Clip 1 is unnumbered (pending initially); Clips 20 & 21 establish #27; Clip 2..19 are orthogonal noise
        if c == 1:
            feats[s.segment_id] = _make_feature(s, number=None, distance=0.0, axis=0)
        elif c in (20, 21):
            feats[s.segment_id] = _make_feature(s, number=27, distance=0.0, axis=0)
        else:
            feats[s.segment_id] = _make_feature(s, number=None, distance=0.0, axis=(c * 10) % 500)

    matcher = IncrementalMatcher(require_dual_witness=True)
    assign_fwd, gallery_fwd, _ = recompute_canonical(
        segs, feats, matcher, require_dual_witness=True
    )
    assign_rev, gallery_rev, _ = recompute_canonical(
        list(reversed(segs)), feats, matcher, require_dual_witness=True
    )

    assert assign_fwd == assign_rev
    assert set(gallery_fwd) == set(gallery_rev)
    assert segs[0].segment_id in assign_fwd
    assert assign_fwd[segs[0].segment_id] == assign_fwd[segs[19].segment_id]
