"""Stage 3 unit & adversarial tests: global 2-opt blocker eviction, pairwise swap,
constrained residual long-track clustering, and permutation invariance.
"""

from __future__ import annotations

import math
import random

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
    IncrementalDecision,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
    _cluster_residual_long_tracks,
    _global_swap_2opt,
    recompute_canonical,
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
            confidence=conf if number is not None else (0.75 if j_votes else 0.0),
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


def test_global_swap_2opt_evicts_weak_short_blocker_for_cannot_link_long_track():
    """6-frame blocker occupying #27 via cannot_link is evicted in favor of 779-frame true #27."""
    # Establish #27 across 3 historical clips
    h1 = _seg("01", 1, 0, 50)
    h2 = _seg("02", 1, 0, 50)
    h3 = _seg("03", 1, 0, 50)
    fh1 = _feat(h1, 0.0, number=27, conf=0.95, votes={27: 5.0})
    fh2 = _feat(h2, 1.0, number=27, conf=0.95, votes={27: 5.0})
    fh3 = _feat(h3, 2.0, number=27, conf=0.95, votes={27: 5.0})

    # Clip 06: 6-frame weak blocker overlapped with 779-frame real #27
    s_weak = _seg("06", 16, 331, 6, bbox=(100.0, 100.0, 150.0, 220.0))
    s_long = _seg("06", 4, 0, 779, bbox=(400.0, 100.0, 460.0, 260.0))
    f_weak = _feat(s_weak, 31.0, quality=0.72, number=None, votes={28: 0.976})
    f_long = _feat(s_long, 10.0, quality=0.92, number=None, votes={27: 0.808})

    p27 = _profile(
        "p27",
        27,
        (
            ("pr1", fh1, "frontal"),
            ("pr2", fh2, "dorsal_with_number"),
            ("pr3", fh3, "frontal"),
            ("pr4", f_weak, "generic"),
        ),
    )
    segs = (h1, h2, h3, s_weak, s_long)
    feats = {f.segment_id: f for f in (fh1, fh2, fh3, f_weak, f_long)}
    assignments = {
        h1.segment_id: "p27",
        h2.segment_id: "p27",
        h3.segment_id: "p27",
        s_weak.segment_id: "p27",
    }
    p_segs = {"p27": [h1.segment_id, h2.segment_id, h3.segment_id, s_weak.segment_id]}
    gallery = {"p27": p27}
    decisions = {
        s_long.segment_id: IncrementalDecision(
            s_long.segment_id,
            DecisionOutcome.INSUFFICIENT,
            None,
            0.05,
            0.0,
            {"reason": "cannot_link"},
        ),
        s_weak.segment_id: IncrementalDecision(
            s_weak.segment_id,
            DecisionOutcome.MATCHED_EXISTING,
            "p27",
            0.145,
            0.5,
            {"reason": "matched_existing"},
        ),
    }

    matcher = IncrementalMatcher(
        distance_threshold=0.20, high_confidence_distance=0.14, require_dual_witness=True
    )
    eng = SpatioTemporalConstraintEngine(segments=segs, player_assignments=assignments)
    unit_vecs = {
        sid: f.appearance.vector / np.linalg.norm(f.appearance.vector) for sid, f in feats.items()
    }

    def _refresh() -> None:
        return None

    changed, _ = _global_swap_2opt(
        segs,
        feats,
        matcher,
        base_engine=eng,
        assignments=assignments,
        player_segments=p_segs,
        gallery=gallery,
        decisions=decisions,
        isolated_sids=set(),
        transitions=set(),
        all_roles={s.segment_id: "player" for s in segs},
        all_teams={s.segment_id: "TEAM_A" for s in segs},
        use_dual_witness=True,
        effective_track_a=1,
        unit_vecs=unit_vecs,
        num_clips=6,
        edge_neighbors={},
        rev=1,
        refresh_gallery_fn=_refresh,
    )
    assert changed is True
    assert assignments.get(s_long.segment_id) == "p27"
    assert s_weak.segment_id not in assignments
    assert decisions[s_weak.segment_id].outcome == DecisionOutcome.INSUFFICIENT


def test_global_swap_2opt_pairwise_swaps_crossed_borderline_segments():
    """Pairwise 2-opt swaps misassigned borderline segments s_a <-> s_b when joint cost drops."""
    # Player A near 0 deg, Player B near 60 deg
    a1, a2 = _seg("01", 1, 0, 30), _seg("02", 1, 0, 30)
    b1, b2 = (
        _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0)),
        _seg("02", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0)),
    )
    fa1, fa2 = _feat(a1, 0.0, number=1, conf=0.95), _feat(a2, 1.0, number=1, conf=0.95)
    fb1, fb2 = _feat(b1, 60.0, number=2, conf=0.95), _feat(b2, 61.0, number=2, conf=0.95)

    # Misassigned borderline segments in clips 03 & 04: s_a (actually B at 60 deg) sits in pA; s_b (actually A at 0 deg) sits in pB!
    s_a = _seg("03", 9, 0, 35)
    s_b = _seg("04", 9, 0, 35)
    fs_a = _feat(s_a, 59.0)  # d(pB)=0.00015 vs d(pA)=0.485 -> misassigned to pA
    fs_b = _feat(s_b, 2.0)  # d(pA)=0.00015 vs d(pB)=0.470 -> misassigned to pB

    p_a = _profile(
        "pA", 1, (("pa1", fa1, "frontal"), ("pa2", fa2, "frontal"), ("psa", fs_a, "generic"))
    )
    p_b = _profile(
        "pB", 2, (("pb1", fb1, "frontal"), ("pb2", fb2, "frontal"), ("psb", fs_b, "generic"))
    )

    segs = (a1, a2, b1, b2, s_a, s_b)
    feats = {f.segment_id: f for f in (fa1, fa2, fb1, fb2, fs_a, fs_b)}
    assignments = {
        a1.segment_id: "pA",
        a2.segment_id: "pA",
        s_a.segment_id: "pA",
        b1.segment_id: "pB",
        b2.segment_id: "pB",
        s_b.segment_id: "pB",
    }
    p_segs = {
        "pA": [a1.segment_id, a2.segment_id, s_a.segment_id],
        "pB": [b1.segment_id, b2.segment_id, s_b.segment_id],
    }
    gallery = {"pA": p_a, "pB": p_b}
    decisions = {
        s.segment_id: IncrementalDecision(
            s.segment_id, DecisionOutcome.MATCHED_EXISTING, assignments[s.segment_id], 0.15, 0.1, {}
        )
        for s in segs
    }

    matcher = IncrementalMatcher(
        distance_threshold=0.20, high_confidence_distance=0.14, require_dual_witness=True
    )
    eng = SpatioTemporalConstraintEngine(segments=segs, player_assignments=assignments)
    unit_vecs = {
        sid: f.appearance.vector / np.linalg.norm(f.appearance.vector) for sid, f in feats.items()
    }

    changed, _ = _global_swap_2opt(
        segs,
        feats,
        matcher,
        base_engine=eng,
        assignments=assignments,
        player_segments=p_segs,
        gallery=gallery,
        decisions=decisions,
        isolated_sids=set(),
        transitions=set(),
        all_roles={s.segment_id: "player" for s in segs},
        all_teams={s.segment_id: "TEAM_A" for s in segs},
        use_dual_witness=True,
        effective_track_a=1,
        unit_vecs=unit_vecs,
        num_clips=4,
        edge_neighbors={},
        rev=1,
        refresh_gallery_fn=lambda: None,
    )
    assert changed is True
    assert assignments[s_a.segment_id] == "pB"
    assert assignments[s_b.segment_id] == "pA"


def test_cluster_residual_long_tracks_discovers_missed_unnumbered_starter():
    """High-quality residual unnumbered starter tracks across 4 clips form separated profile without duplicating existing profiles."""
    # Existing starter p1 at 0 deg across clips 01..04
    e_segs = [_seg(f"0{i}", 1, 0, 40) for i in range(1, 5)]
    e_feats = [_feat(s, 0.0, number=15, conf=0.95) for s in e_segs]
    p1 = _profile(
        "p1",
        15,
        tuple((f"pe{i}", e_feats[i], "frontal") for i in range(4)),
    )

    # Missed unnumbered starter #1 at 80 deg (pure appearance, 6 clips, obs >= 30 each, same frame overlap -> cannot_link with p1!)
    m_segs = [_seg(f"0{i}", 2, 0, 30, bbox=(400.0, 100.0, 460.0, 260.0)) for i in range(1, 7)]
    m_feats = [_feat(s, 80.0 + i * 0.5, quality=0.88) for i, s in enumerate(m_segs)]

    all_segs = tuple(e_segs + m_segs)
    feats = {f.segment_id: f for f in (e_feats + m_feats)}
    assignments = {s.segment_id: "p1" for s in e_segs}
    p_segs = {"p1": [s.segment_id for s in e_segs]}
    gallery = {"p1": p1}
    decisions = {
        **{
            s.segment_id: IncrementalDecision(
                s.segment_id, DecisionOutcome.MATCHED_EXISTING, "p1", 0.01, 0.5, {}
            )
            for s in e_segs
        },
        **{
            s.segment_id: IncrementalDecision(
                s.segment_id,
                DecisionOutcome.INSUFFICIENT,
                None,
                0.8,
                0.0,
                {"reason": "insufficient_evidence"},
            )
            for s in m_segs
        },
    }

    matcher = IncrementalMatcher(require_dual_witness=True)
    eng = SpatioTemporalConstraintEngine(segments=all_segs, player_assignments=assignments)
    unit_vecs = {
        sid: f.appearance.vector / np.linalg.norm(f.appearance.vector) for sid, f in feats.items()
    }

    created, _ = _cluster_residual_long_tracks(
        all_segs,
        feats,
        matcher,
        base_engine=eng,
        assignments=assignments,
        player_segments=p_segs,
        gallery=gallery,
        decisions=decisions,
        isolated_sids=set(),
        all_roles={s.segment_id: "player" for s in all_segs},
        all_teams={s.segment_id: "TEAM_A" for s in all_segs},
        use_dual_witness=True,
        effective_track_a=1,
        unit_vecs=unit_vecs,
        num_clips=25,
        rev=1,
    )
    assert created is True
    assert len(gallery) == 2
    new_pids = [pid for pid in gallery if pid != "p1"]
    assert len(new_pids) == 1
    assert all(assignments.get(s.segment_id) == new_pids[0] for s in m_segs)


def test_recompute_canonical_is_permutation_invariant_with_stages_1_2_3():
    """recompute_canonical produces identical partitions under random input segment shuffles."""
    s1a, s1b = _seg("01", 1, 0, 30), _seg("02", 1, 0, 30)
    s2a, s2b = (
        _seg("01", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0)),
        _seg("02", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0)),
    )
    s1c = _seg("03", 1, 0, 30)
    s2c = _seg("03", 2, 0, 30, bbox=(300.0, 100.0, 360.0, 260.0))

    segs = [s1a, s1b, s2a, s2b, s1c, s2c]
    feats = {
        s1a.segment_id: _feat(s1a, 0.0, number=10, conf=0.95),
        s1b.segment_id: _feat(s1b, 1.0, number=10, conf=0.95),
        s1c.segment_id: _feat(s1c, 2.0),
        s2a.segment_id: _feat(s2a, 50.0, number=20, conf=0.95),
        s2b.segment_id: _feat(s2b, 51.0, number=20, conf=0.95),
        s2c.segment_id: _feat(s2c, 52.0),
    }
    matcher = IncrementalMatcher(require_dual_witness=True)
    roles = {s.segment_id: "player" for s in segs}
    teams = {s.segment_id: "TEAM_A" for s in segs}

    a1, g1, _ = recompute_canonical(segs, feats, matcher, roles=roles, teams=teams)
    rng = random.Random(42)
    shuffled = list(segs)
    rng.shuffle(shuffled)
    a2, g2, _ = recompute_canonical(shuffled, feats, matcher, roles=roles, teams=teams)

    assert a1 == a2
    assert set(g1.keys()) == set(g2.keys())
