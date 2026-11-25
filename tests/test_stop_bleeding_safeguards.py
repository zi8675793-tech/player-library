"""Dedicated unit tests for matcher stop-bleeding safeguards:
1. Abolish aggressive single-digit inclusion (e.g. 2 vs 23 or 27).
2. Block single-frame OCR false evidence triggering distance reduction.
3. Completely isolate transition segments from active prototypes and gallery.
4. Tightened active prototype admission gate.
"""

import math

import numpy as np

from app.features.dual_stream import (
    AppearanceEmbedding,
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
    _has_conflicting_numbers,
    _has_matching_ocr,
    _is_digit_compatible,
    recompute_canonical,
)


def _make_obs(
    video_id: str,
    track_id: int,
    frame_idx: int,
    bbox: tuple[float, float, float, float] = (10.0, 10.0, 50.0, 100.0),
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


def _unit_vector(angle_deg: float = 0.0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    rad = math.radians(angle_deg)
    v[0] = math.cos(rad)
    v[1] = math.sin(rad)
    return v / np.linalg.norm(v)


def _make_segment(
    video_id: str, track_id: int, start_frame: int, end_frame: int
) -> TrackletSegment:
    obs = tuple(
        TrackObservation(
            video_id=video_id,
            local_track_id=track_id,
            frame_idx=f,
            timestamp_s=f / 60.0,
            bbox_xyxy=(10.0, 10.0, 50.0, 100.0),
            confidence=0.95,
        )
        for f in range(start_frame, end_frame + 1, 5)
    )
    first, last = obs[0], obs[-1]
    return TrackletSegment(
        segment_id=f"{video_id}_{track_id}_{first.frame_idx}",
        video_id=video_id,
        local_track_id=track_id,
        start_frame=first.frame_idx,
        end_frame=last.frame_idx,
        start_time_s=first.timestamp_s,
        end_time_s=last.timestamp_s,
        observation_count=len(obs),
        observations=obs,
    )


def _make_feature(
    segment_id: str,
    *,
    number: int | None = None,
    confidence: float = 0.95,
    votes: dict[int, float] | None = None,
    angle: float = 0.0,
    quality: float = 0.90,
) -> DualStreamFeature:
    if votes is None:
        votes = {number: confidence * 2.0} if number is not None else {}
    jersey = JerseyNumberPrediction(
        number=number,
        confidence=confidence if number is not None else 0.0,
        legible=number is not None or bool(votes),
        votes=votes,
        raw_text=str(number) if number is not None else None,
    )
    appearance = AppearanceEmbedding(
        vector=_unit_vector(angle),
        quality_score=quality,
        model_name="sportsmot-osnet",
    )
    return DualStreamFeature(
        segment_id=segment_id,
        jersey=jersey,
        appearance=appearance,
    )


def test_single_digit_strictly_conflicts_with_two_digit_numbers():
    """Basketball single digits are legal jersey numbers and strictly conflict with two digits."""
    # Strict conflict across single digit and two-digit numbers
    assert not _is_digit_compatible(2, 23)
    assert not _is_digit_compatible(2, 27)
    assert not _is_digit_compatible(5, 15)
    assert not _is_digit_compatible(0, 10)
    assert not _is_digit_compatible(3, 23)
    assert not _is_digit_compatible(7, 27)
    assert not _is_digit_compatible(7, 77)
    assert not _is_digit_compatible(8, 28)
    assert not _is_digit_compatible(9, 29)

    # Reflexive and None compatibility
    assert _is_digit_compatible(2, 2)
    assert _is_digit_compatible(23, 23)
    assert _is_digit_compatible(None, 23)
    assert _is_digit_compatible(23, None)
    assert _is_digit_compatible(None, None)

    # Sets containing distinct numbers strictly conflict
    assert _has_conflicting_numbers({2, 23})
    assert _has_conflicting_numbers({2, 27})
    assert _has_conflicting_numbers({5, 15})
    assert not _has_conflicting_numbers({2})
    assert not _has_conflicting_numbers({27})
    assert not _has_conflicting_numbers(set())


def test_matcher_blocks_single_digit_merging_into_two_digit_profile():
    """Lakers #2 candidate must strictly be blocked from matching Lakers #23 or #27 profile."""
    matcher = IncrementalMatcher()
    seg_proto = _make_segment("1", 1, 0, 100)
    feat_proto = _make_feature(seg_proto.segment_id, number=23, angle=0.0)
    proto = PlayerPrototype("proto-p1", "p1", "generic", feat_proto, 0.95, 1)
    player23 = PlayerProfile("p1", "Player 23", 23, (proto,), "active", 1)

    # Query has confirmed #2, very close appearance angle (e.g. 5 degrees -> distance ~ 0.0038)
    seg_query = _make_segment("2", 1, 0, 100)
    feat_query = _make_feature(seg_query.segment_id, number=2, angle=5.0)

    plan = matcher.plan(
        [feat_query],
        [player23],
        segments=[seg_proto, seg_query],
        batch_id="batch-2",
        from_revision=1,
    )
    dec = plan.decisions[0]
    assert dec.outcome != DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id is None
    assert math.isinf(dec.best_distance)
    score_p1 = dec.evidence["player_scores"]["p1"]
    assert score_p1["blocked_by"] == "jersey_conflict"


def test_single_frame_ocr_noise_does_not_trigger_distance_reduction():
    """Bench track with unconfirmed number and single-frame noise must not get distance discount."""
    matcher = IncrementalMatcher()
    seg_proto = _make_segment("1", 5, 0, 100)
    feat_proto = _make_feature(seg_proto.segment_id, number=5, angle=0.0)
    proto = PlayerPrototype("proto-p5", "p5", "generic", feat_proto, 0.95, 1)
    player5 = PlayerProfile("p5", "Player 5", 5, (proto,), "active", 1)

    # Bench track 1_41_870: unconfirmed number (number=None), but single-frame OCR vote for 5 with score 0.85
    seg_bench = _make_segment("1", 41, 870, 950)
    # Angle 55 degrees gives cosine distance ~ 0.426 (> 0.25 threshold, <= 0.45 compatible appearance bound)
    feat_bench = _make_feature(
        seg_bench.segment_id,
        number=None,
        confidence=0.0,
        votes={5: 0.85},
        angle=55.0,
    )

    # _has_matching_ocr must reject unconfirmed track
    assert not _has_matching_ocr(feat_bench, 5)

    plan = matcher.plan(
        [feat_bench],
        [player5],
        segments=[seg_proto, seg_bench],
        batch_id="batch-bench",
        from_revision=1,
    )
    dec = plan.decisions[0]
    # Without distance discount, distance remains ~0.426 > 0.25, so it must NOT match player 5!
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.best_distance > matcher.distance_threshold
    assert abs(dec.best_distance - 0.426) < 0.05


def test_confirmed_multi_frame_number_receives_distance_reduction():
    """Track with confirmed number and high confidence receives 0.5 distance discount."""
    matcher = IncrementalMatcher()
    seg_proto = _make_segment("1", 5, 0, 100)
    feat_proto = _make_feature(seg_proto.segment_id, number=5, angle=0.0)
    proto = PlayerPrototype("proto-p5", "p5", "generic", feat_proto, 0.95, 1)
    player5 = PlayerProfile("p5", "Player 5", 5, (proto,), "active", 1)

    # Confirmed track with number=5, confidence=0.95, multi-frame votes
    seg_clean = _make_segment("2", 5, 0, 100)
    # Angle 45 degrees gives raw cosine distance ~ 0.293
    feat_clean = _make_feature(
        seg_clean.segment_id,
        number=5,
        confidence=0.95,
        votes={5: 1.9},
        angle=45.0,
    )

    assert _has_matching_ocr(feat_clean, 5)

    plan = matcher.plan(
        [feat_clean],
        [player5],
        segments=[seg_proto, seg_clean],
        batch_id="batch-clean",
        from_revision=1,
    )
    dec = plan.decisions[0]
    # Raw distance is ~0.293; discounted by 0.5 factor -> ~0.146 <= 0.25 threshold
    assert dec.outcome == DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id == "p5"
    assert dec.best_distance <= 0.20


def test_transition_segment_strictly_isolated_and_never_enters_prototypes():
    """Transition segments marked with role == 'transition' must remain insufficient and never become prototypes."""
    matcher = IncrementalMatcher()
    seg_normal = _make_segment("1", 1, 0, 50)
    seg_trans = _make_segment("1", 1, 51, 100)
    feat_normal = _make_feature(seg_normal.segment_id, number=23, angle=0.0, quality=0.9)
    feat_trans = _make_feature(seg_trans.segment_id, number=23, angle=0.0, quality=0.9)

    # Register seg_trans as transition segment
    matcher.register_transition_segments([seg_trans.segment_id])

    plan = matcher.plan(
        [feat_normal, feat_trans],
        [],
        segments=[seg_normal, seg_trans],
        batch_id="batch-1",
        from_revision=0,
    )

    dec_trans = next(d for d in plan.decisions if d.segment_id == seg_trans.segment_id)
    assert dec_trans.outcome == DecisionOutcome.INSUFFICIENT
    assert dec_trans.target_player_id is None
    assert dec_trans.evidence.get("reason") == "transition_segment_isolated"

    # Transition segment must NOT become an active prototype or new player seed
    assert not any(p.feature.segment_id == seg_trans.segment_id for p in plan.updated_prototypes)
    for p in plan.new_players:
        assert not any(proto.feature.segment_id == seg_trans.segment_id for proto in p.prototypes)


def test_recompute_canonical_strictly_excludes_transition_segments():
    """recompute_canonical must isolate transition segments from gallery and prototypes."""
    matcher = IncrementalMatcher()
    seg1 = _make_segment("1", 1, 0, 100)
    seg_trans = _make_segment("1", 1, 101, 200)
    seg2 = _make_segment("2", 1, 0, 100)

    feat1 = _make_feature(seg1.segment_id, number=23, angle=0.0, quality=0.95)
    feat_trans = _make_feature(seg_trans.segment_id, number=23, angle=0.0, quality=0.98)
    feat2 = _make_feature(seg2.segment_id, number=23, angle=0.0, quality=0.92)

    matcher.register_transition_segments([seg_trans.segment_id])

    segments = [seg1, seg_trans, seg2]
    features = {s.segment_id: f for s, f in zip(segments, [feat1, feat_trans, feat2], strict=True)}

    assignments, gallery, decisions = recompute_canonical(
        segments,
        features,
        matcher,
        transition_segments=[seg_trans.segment_id],
    )

    # seg_trans must NOT be assigned to any player in gallery
    assert seg_trans.segment_id not in assignments
    assert decisions[seg_trans.segment_id].outcome == DecisionOutcome.INSUFFICIENT

    # No prototype in gallery may contain seg_trans
    for player in gallery.values():
        for proto in player.prototypes:
            assert proto.feature.segment_id != seg_trans.segment_id


def test_tightened_active_prototype_admission():
    """Active prototypes must reject unverified/conflicting segments and prioritize confirmed numbers."""
    matcher = IncrementalMatcher(max_prototypes=2)
    seg_proto = _make_segment("1", 1, 0, 100)
    feat_proto = _make_feature(seg_proto.segment_id, number=27, angle=0.0, quality=0.85)
    proto = PlayerPrototype("proto-27", "p27", "generic", feat_proto, 0.85, 1)
    player27 = PlayerProfile("p27", "Player 27", 27, (proto,), "active", 1)

    # Candidate A: Confirmed matching number 27, moderate quality 0.80
    seg_a = _make_segment("2", 1, 0, 100)
    feat_a = _make_feature(seg_a.segment_id, number=27, angle=0.0, quality=0.80)

    # Candidate B: Unnumbered segment, higher appearance quality 0.95, no conflicting votes
    seg_b = _make_segment("3", 1, 0, 100)
    feat_b = _make_feature(seg_b.segment_id, number=None, votes={}, angle=0.0, quality=0.95)

    # Candidate C: Unnumbered segment, but strong OCR votes for 10 (conflicting with 27!)
    seg_c = _make_segment("4", 1, 0, 100)
    feat_c = _make_feature(seg_c.segment_id, number=None, votes={10: 0.90}, angle=0.0, quality=0.92)

    queries = {
        seg_a.segment_id: feat_a,
        seg_b.segment_id: feat_b,
        seg_c.segment_id: feat_c,
    }

    # Simulate decisions where all 3 matched player27 on appearance
    from app.identity.matching import IncrementalDecision

    decisions = {
        sid: IncrementalDecision(
            sid,
            DecisionOutcome.MATCHED_EXISTING,
            "p27",
            0.05,
            0.5,
            {"reason": "matched_existing"},
        )
        for sid in queries
    }

    updates = matcher._prototype_updates(decisions, queries, [player27], revision=2)

    # Candidate C must be REJECTED because votes={10: 0.90} conflicts with player #27!
    updated_sids = [p.feature.segment_id for p in updates]
    assert seg_c.segment_id not in updated_sids

    # Candidate A (confirmed #27) must be included
    assert seg_a.segment_id in updated_sids


def test_independent_dual_witness_requires_both_witnesses_close():
    """True dual-witness requires BOTH historical prototypes from distinct videos to independently satisfy dist <= threshold."""
    matcher = IncrementalMatcher(require_dual_witness=True)
    # Target profile has prototypes from video 1 and video 2
    seg_v1 = _make_segment("v1", 1, 0, 100)
    feat_v1 = _make_feature(seg_v1.segment_id, angle=0.0)
    proto_v1 = PlayerPrototype("proto_v1", "target_p", "generic", feat_v1, 0.95, 1)

    # proto_v2 is at angle 60 deg -> distance ~ 0.50 (> 0.25 threshold!)
    seg_v2 = _make_segment("v2", 1, 0, 100)
    feat_v2 = _make_feature(seg_v2.segment_id, angle=60.0)
    proto_v2 = PlayerPrototype("proto_v2", "target_p", "generic", feat_v2, 0.95, 1)

    profile = PlayerProfile(
        player_id="target_p",
        display_name="Player Target",
        confirmed_jersey_number=None,
        prototypes=(proto_v1, proto_v2),
        status="active",
        created_at_revision=1,
    )

    # Query from video 3: matches proto_v1 closely (angle 0.0, dist ~ 0.0), but far from proto_v2
    seg_query = _make_segment("v3", 1, 0, 100)
    feat_query = _make_feature(seg_query.segment_id, angle=0.0)

    engine = SpatioTemporalConstraintEngine([seg_v1, seg_v2, seg_query])

    plan = matcher.plan(
        [feat_query],
        [profile],
        segments=[seg_v1, seg_v2, seg_query],
        engine=engine,
        batch_id="batch-v3",
        from_revision=1,
        require_dual_witness=True,
    )

    dec = plan.decisions[0]
    # Even though proto_v1 is distance 0.0, proto_v2 is distance ~0.50, so only 1 witness passes!
    # Dual witness must fail and output INSUFFICIENT
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence.get("reason") == "dual_witness_required_for_pure_appearance"


def test_single_frame_unconfirmed_segment_deferred_and_cannot_seed():
    """Single frame unconfirmed track (obs <= 1) is strictly deferred and cannot seed a new profile."""
    matcher = IncrementalMatcher()
    obs = _make_obs("v1", 99, 200)
    seg_single = TrackletSegment(
        segment_id="v1_99_200",
        video_id="v1",
        local_track_id=99,
        start_frame=200,
        end_frame=200,
        start_time_s=200 / 60.0,
        end_time_s=200 / 60.0,
        observation_count=1,
        observations=(obs,),
    )
    feat_single = _make_feature(seg_single.segment_id, number=None, votes={}, angle=0.0)

    # Target profile with identical feature (dist 0.0)
    seg_proto = _make_segment("v1", 1, 0, 100)
    feat_proto = _make_feature(seg_proto.segment_id, number=None, votes={}, angle=0.0)
    proto = PlayerPrototype("proto_1", "p1", "generic", feat_proto, 0.95, 1)
    player1 = PlayerProfile("p1", "Player 1", None, (proto,), "active", 1)

    plan = matcher.plan(
        [feat_single],
        [player1],
        segments=[seg_proto, seg_single],
        batch_id="batch-single",
        from_revision=1,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.evidence.get("reason") == "single_frame_unconfirmed_deferred"
    # Cannot seed a new profile either
    assert len(plan.new_players) == 0


def test_short_unconfirmed_segment_barred_from_active_prototypes():
    """Segments with obs < 3 and no confirmed jersey number cannot become active prototypes."""
    matcher = IncrementalMatcher()
    # Seg with 2 observations
    obs1 = _make_obs("v1", 88, 10)
    obs2 = _make_obs("v1", 88, 11)
    seg_short = TrackletSegment(
        segment_id="v1_88_10",
        video_id="v1",
        local_track_id=88,
        start_frame=10,
        end_frame=11,
        start_time_s=10 / 60.0,
        end_time_s=11 / 60.0,
        observation_count=2,
        observations=(obs1, obs2),
    )
    feat_short = _make_feature(seg_short.segment_id, number=None, votes={}, angle=0.0)

    proto_seed = PlayerPrototype("proto_seed", "p1", "generic", feat_short, 0.95, 1)
    player1 = PlayerProfile("p1", "Player 1", None, (proto_seed,), "active", 1)

    from app.identity.matching import IncrementalDecision

    decisions = {
        seg_short.segment_id: IncrementalDecision(
            seg_short.segment_id,
            DecisionOutcome.MATCHED_EXISTING,
            "p1",
            0.05,
            0.5,
            {"reason": "matched_existing"},
        )
    }

    engine = SpatioTemporalConstraintEngine([seg_short])
    updates = matcher._prototype_updates(
        decisions,
        {seg_short.segment_id: feat_short},
        [player1],
        revision=2,
        engine=engine,
    )
    # seg_short must NOT be admitted to prototypes because obs < 3 and no confirmed number!
    assert not any(p.feature.segment_id == seg_short.segment_id for p in updates)
