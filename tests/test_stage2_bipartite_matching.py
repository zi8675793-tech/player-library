"""Stage 2 unit & adversarial tests: clip-level minimum-cost bipartite matching
with deferral dummies, 1-to-1 court exclusivity disambiguation, non-overlapping split
segment handling, and order independence.
"""

from __future__ import annotations

import math

import numpy as np

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)


def _vec(angle_deg: float = 0.0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    rad = math.radians(angle_deg)
    v[0] = math.cos(rad)
    v[1] = math.sin(rad)
    return v / np.linalg.norm(v)


def _seg(
    video: str,
    track: int = 1,
    start: int = 0,
    count: int = 25,
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 160.0, 260.0),
) -> TrackletSegment:
    obs = tuple(
        TrackObservation(video, track, start + i, (start + i) / 60.0, bbox, 0.95)
        for i in range(count)
    )
    return TrackletSegment(
        f"{video}_{track}_{start}",
        video,
        track,
        start,
        obs[-1].frame_idx,
        obs[0].timestamp_s,
        obs[-1].timestamp_s,
        len(obs),
        obs,
    )


def _feat(
    seg: TrackletSegment,
    angle_deg: float = 0.0,
    *,
    quality: float = 0.9,
    number: int | None = None,
    conf: float = 0.0,
    votes: dict[int, float] | None = None,
) -> DualStreamFeature:
    j_votes = votes if votes is not None else ({number: conf * 2.0} if number is not None else {})
    return DualStreamFeature(
        seg.segment_id,
        JerseyNumberPrediction(
            number=number,
            confidence=conf if number is not None else 0.0,
            legible=number is not None or bool(j_votes),
            votes=j_votes,
            raw_text=str(number) if number is not None else None,
        ),
        AppearanceEmbedding(_vec(angle_deg), quality, "sportsmot-osnet"),
    )


def _profile(
    pid: str,
    number: int | None,
    protos: tuple[tuple[str, DualStreamFeature, str], ...],
) -> PlayerProfile:
    display = f"#{number}" if number is not None else pid
    return PlayerProfile(
        player_id=pid,
        display_name=display,
        confirmed_jersey_number=number,
        prototypes=tuple(
            PlayerPrototype(pr_id, pid, view, feat, 0.9, 1) for pr_id, feat, view in protos
        ),
        status="active",
        created_at_revision=1,
    )


def test_bipartite_prevents_weak_fragment_from_stealing_strong_long_track_regardless_of_order():
    """Overlapping weak early track must not steal P1 seat from stronger overlapping track."""
    p1_s0 = _seg("01", 1, 0, 30)
    p1_s1 = _seg("02", 1, 0, 30)
    p1_f0 = _feat(p1_s0, 0.0, number=10, conf=0.95, votes={10: 5.0})
    p1_f1 = _feat(p1_s1, 2.0, number=10, conf=0.95, votes={10: 5.0})
    p1 = _profile(
        "player-10",
        10,
        (("proto-1", p1_f0, "frontal"), ("proto-2", p1_f1, "dorsal_with_number")),
    )

    p2_s0 = _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0))
    p2_f0 = _feat(p2_s0, 45.0, number=20, conf=0.95, votes={20: 5.0})
    p2 = _profile("player-20", 20, (("proto-3", p2_f0, "frontal"),))

    q_weak = _seg("03", 1, 0, 10, bbox=(100.0, 100.0, 160.0, 260.0))
    q_strong = _seg("03", 2, 0, 80, bbox=(220.0, 100.0, 280.0, 260.0))
    fq_weak = _feat(q_weak, 22.0, quality=0.8)
    fq_strong = _feat(q_strong, 1.0, quality=0.95)

    matcher = IncrementalMatcher(require_dual_witness=False)
    segs = (p1_s0, p1_s1, p2_s0, q_weak, q_strong)
    assigns = {
        p1_s0.segment_id: "player-10",
        p1_s1.segment_id: "player-10",
        p2_s0.segment_id: "player-20",
    }

    for q_order in ((fq_weak, fq_strong), (fq_strong, fq_weak)):
        plan = matcher.plan(
            q_order,
            (p1, p2),
            segments=segs,
            batch_id="clip-03",
            from_revision=1,
            player_assignments=assigns,
            require_dual_witness=False,
        )
        decs = {d.segment_id: d for d in plan.decisions}
        assert decs[q_strong.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
        assert decs[q_strong.segment_id].target_player_id == "player-10"


def test_bipartite_1to1_exclusivity_unlocks_low_margin_teammate_on_court():
    """When P2 is cleanly occupied by co-occurring q_b, P2 is eliminated as rival for q_a."""
    p1_s = _seg("01", 1, 0, 30)
    p2_s = _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0))
    p3_s = _seg("01", 3, 0, 30, bbox=(500.0, 100.0, 560.0, 260.0))
    p1_f = _feat(p1_s, 0.0, number=5, conf=0.95, votes={5: 5.0})
    p2_f = _feat(p2_s, 22.0, number=8, conf=0.95, votes={8: 5.0})
    p3_f = _feat(p3_s, 80.0, number=12, conf=0.95, votes={12: 5.0})

    p1 = _profile("p1", 5, (("pr1", p1_f, "frontal"),))
    p2 = _profile("p2", 8, (("pr2", p2_f, "frontal"),))
    p3 = _profile("p3", 12, (("pr3", p3_f, "frontal"),))

    q_a = _seg("02", 1, 0, 40, bbox=(100.0, 100.0, 160.0, 260.0))
    q_b = _seg("02", 2, 0, 40, bbox=(300.0, 100.0, 360.0, 260.0))
    fq_a = _feat(q_a, 10.0)
    fq_b = _feat(q_b, 22.5)

    matcher = IncrementalMatcher(
        distance_threshold=0.20,
        high_confidence_distance=0.14,
        competitive_margin=0.04,
        high_confidence_margin=0.02,
        require_dual_witness=False,
    )
    segs = (p1_s, p2_s, p3_s, q_a, q_b)
    assigns = {p1_s.segment_id: "p1", p2_s.segment_id: "p2", p3_s.segment_id: "p3"}

    solo_plan = matcher.plan(
        (fq_a,),
        (p1, p2, p3),
        segments=segs,
        batch_id="solo",
        from_revision=1,
        player_assignments=assigns,
        require_dual_witness=False,
    )
    assert solo_plan.decisions[0].outcome == DecisionOutcome.INSUFFICIENT

    joint_plan = matcher.plan(
        (fq_a, fq_b),
        (p1, p2, p3),
        segments=segs,
        batch_id="joint",
        from_revision=1,
        player_assignments=assigns,
        require_dual_witness=False,
    )
    decs = {d.segment_id: d for d in joint_plan.decisions}
    assert decs[q_b.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_b.segment_id].target_player_id == "p2"
    assert decs[q_a.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_a.segment_id].target_player_id == "p1"
    assert "bipartite_disambiguation" in decs[q_a.segment_id].evidence


def test_bipartite_allows_non_overlapping_split_segments_of_same_player_across_rounds():
    """Two chronological segments of same player without temporal overlap must BOTH match."""
    p1_s = _seg("01", 1, 0, 30)
    p1_f = _feat(p1_s, 0.0, number=7, conf=0.95, votes={7: 5.0})
    p1 = _profile("p1", 7, (("pr1", p1_f, "frontal"),))

    q_early = _seg("02", 1, 0, 25)
    q_late = _seg("02", 2, 100, 25)
    fq_early = _feat(q_early, 1.0)
    fq_late = _feat(q_late, 2.0)

    matcher = IncrementalMatcher(require_dual_witness=False)
    plan = matcher.plan(
        (fq_early, fq_late),
        (p1,),
        segments=(p1_s, q_early, q_late),
        batch_id="split",
        from_revision=1,
        player_assignments={p1_s.segment_id: "p1"},
        require_dual_witness=False,
    )
    decs = {d.segment_id: d for d in plan.decisions}
    assert decs[q_early.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_late.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_early.segment_id].target_player_id == "p1"
    assert decs[q_late.segment_id].target_player_id == "p1"


def test_bipartite_dummy_node_defers_strangers_beyond_threshold():
    """Unmatched stranger beyond distance_threshold must route to Dummy -> INSUFFICIENT."""
    p1_s = _seg("01", 1, 0, 30)
    p2_s = _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0))
    p1 = _profile("p1", 1, (("pr1", _feat(p1_s, 0.0, number=1, conf=0.95), "frontal"),))
    p2 = _profile("p2", 2, (("pr2", _feat(p2_s, 45.0, number=2, conf=0.95), "frontal"),))

    q1 = _seg("02", 1, 0, 30)
    q_stranger = _seg("02", 2, 0, 30, bbox=(500.0, 100.0, 560.0, 260.0))
    fq1 = _feat(q1, 1.0)
    fq_stranger = _feat(q_stranger, 120.0)

    matcher = IncrementalMatcher(distance_threshold=0.20, require_dual_witness=False)
    plan = matcher.plan(
        (fq1, fq_stranger),
        (p1, p2),
        segments=(p1_s, p2_s, q1, q_stranger),
        batch_id="stranger",
        from_revision=1,
        player_assignments={p1_s.segment_id: "p1", p2_s.segment_id: "p2"},
        require_dual_witness=False,
    )
    decs = {d.segment_id: d for d in plan.decisions}
    assert decs[q1.segment_id].target_player_id == "p1"
    assert decs[q_stranger.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert decs[q_stranger.segment_id].target_player_id is None


def test_bipartite_joint_mutual_pair_disambiguation_breaks_symmetric_tie():
    """Two overlapping ambiguous teammates resolve jointly when bipartite swap gain >= margin."""
    p1_s = _seg("01", 1, 0, 30)
    p2_s = _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0))
    p3_s = _seg("01", 3, 0, 30, bbox=(500.0, 100.0, 560.0, 260.0))
    p1 = _profile("p1", 4, (("pr1", _feat(p1_s, 0.0, number=4, conf=0.95), "frontal"),))
    p2 = _profile("p2", 9, (("pr2", _feat(p2_s, 24.0, number=9, conf=0.95), "frontal"),))
    p3 = _profile("p3", 15, (("pr3", _feat(p3_s, 90.0, number=15, conf=0.95), "frontal"),))

    q_a = _seg("02", 1, 0, 40, bbox=(100.0, 100.0, 160.0, 260.0))
    q_b = _seg("02", 2, 0, 40, bbox=(300.0, 100.0, 360.0, 260.0))
    fq_a = _feat(q_a, 9.5)
    fq_b = _feat(q_b, 14.5)

    matcher = IncrementalMatcher(
        distance_threshold=0.20,
        high_confidence_distance=0.14,
        competitive_margin=0.04,
        high_confidence_margin=0.025,
        require_dual_witness=False,
    )
    segs = (p1_s, p2_s, p3_s, q_a, q_b)
    assigns = {p1_s.segment_id: "p1", p2_s.segment_id: "p2", p3_s.segment_id: "p3"}

    solo_a = matcher.plan(
        (fq_a,),
        (p1, p2, p3),
        segments=segs,
        batch_id="solo-a",
        from_revision=1,
        player_assignments=assigns,
        require_dual_witness=False,
    )
    assert solo_a.decisions[0].outcome == DecisionOutcome.INSUFFICIENT

    plan = matcher.plan(
        (fq_a, fq_b),
        (p1, p2, p3),
        segments=segs,
        batch_id="mutual",
        from_revision=1,
        player_assignments=assigns,
        require_dual_witness=False,
    )
    decs = {d.segment_id: d for d in plan.decisions}
    assert decs[q_a.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_a.segment_id].target_player_id == "p1"
    assert decs[q_b.segment_id].outcome == DecisionOutcome.MATCHED_EXISTING
    assert decs[q_b.segment_id].target_player_id == "p2"
