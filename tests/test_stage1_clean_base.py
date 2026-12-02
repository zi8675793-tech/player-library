"""Stage 1 unit & adversarial tests: clean role_team, semantic consolidation, OCR stray veto,
duplicate shadow suppression, prototype view diversity, and low-OCR starter discovery.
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
from app.features.role_team import classify_corpus_roles_and_teams
from app.features.stitch import find_duplicate_long_track_candidates
from app.identity.consolidation import consolidate_canonical_gallery
from app.identity.matching import (
    DecisionOutcome,
    IncrementalDecision,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
    recompute_canonical,
    select_canonical_prototypes,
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
    sid: str,
    *,
    number: int | None = None,
    votes: dict[int, float] | None = None,
    conf: float = 0.95,
    angle: float = 0.0,
    quality: float = 0.90,
) -> DualStreamFeature:
    if votes is None:
        votes = {number: conf * 2.0} if number is not None else {}
    j = JerseyNumberPrediction(
        number=number,
        confidence=conf if number is not None else (0.85 if votes else 0.0),
        legible=number is not None or bool(votes),
        votes=votes,
        raw_text=str(number) if number is not None else None,
    )
    return DualStreamFeature(sid, j, AppearanceEmbedding(_vec(angle), quality, "sportsmot-osnet"))


def test_corpus_role_team_separates_dark_near_referee_saturated_player_and_shadowed_white() -> None:
    """Dark-near grey referee stays referee, dark-saturated player stays player, shadowed white does not flip."""

    def _crop(
        torso_bgr: tuple[int, int, int],
        thigh_bgr: tuple[int, int, int],
        shin_bgr: tuple[int, int, int],
        *,
        upper_bgr: tuple[int, int, int] | None = None,
        lower_torso_bgr: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        img = np.zeros((160, 80, 3), dtype=np.uint8)
        img[24:90, :] = torso_bgr
        if upper_bgr is not None:
            img[24:62, :] = upper_bgr
        if lower_torso_bgr is not None:
            img[62:92, :] = lower_torso_bgr
        img[90:124, :] = thigh_bgr
        img[124:154, :] = shin_bgr
        return img

    crops = {}
    # TEAM_A: Dark navy/black jersey with high HSV saturation (sat ~ 140) + dark shorts/tights
    for i in range(6):
        crops[f"dark_p_{i}"] = [_crop((55, 32, 22), (25, 25, 25), (28, 28, 28))]
    # TEAM_B: Bright white jersey + bare calves
    for i in range(6):
        crops[f"white_p_{i}"] = [_crop((215, 215, 215), (200, 200, 200), (110, 145, 195))]
    # Shadowed/occluded white jersey: upper chest white, lower torso dark occlusion pulling median Lab dark
    crops["shadow_white"] = [
        _crop(
            (210, 210, 210),
            (190, 190, 190),
            (110, 145, 195),
            upper_bgr=(215, 215, 215),
            lower_torso_bgr=(35, 35, 35),
        )
    ]
    # Charcoal-grey referee close to dark team in luminance (L~82, chroma<5, sat<20) + dark trousers
    crops["charcoal_ref"] = [_crop((76, 76, 76), (22, 22, 22), (22, 22, 22))]

    preds = classify_corpus_roles_and_teams(crops)
    assert preds["charcoal_ref"].role == "referee"
    assert preds["charcoal_ref"].team == "unknown"
    for i in range(6):
        assert preds[f"dark_p_{i}"].role == "player"
        assert preds[f"white_p_{i}"].role == "player"
        assert preds[f"dark_p_{i}"].team != preds[f"white_p_{i}"].team
    # Shadowed white jersey must NOT flip to the dark team
    dark_team = preds["dark_p_0"].team
    assert preds["shadow_white"].team != dark_team


def test_consolidation_enforces_semantic_cannot_link_when_enabled() -> None:
    """With enforce_semantic_cannot_link=True, cross-role same-number profiles must not merge."""
    segs = [_seg(f"c{i}", 1, 0, 10) for i in range(60)]
    feats = {
        s.segment_id: _feat(
            s.segment_id,
            number=58 if i < 25 else None,
            votes={58: 4.0} if i < 25 else {},
            angle=0.0,
        )
        for i, s in enumerate(segs)
    }
    roles = {
        s.segment_id: ("referee" if i < 20 else ("player" if i < 24 else "unknown_role"))
        for i, s in enumerate(segs)
    }
    teams = {s.segment_id: ("TEAM_A" if 20 <= i < 24 else "unknown") for i, s in enumerate(segs)}
    assignments = {}
    for i in range(20):
        assignments[segs[i].segment_id] = "ref58"
    for i in range(20, 24):
        assignments[segs[i].segment_id] = "fake_p58"
    decisions = {
        sid: IncrementalDecision(sid, DecisionOutcome.MATCHED_EXISTING, pid, 0.05, 0.2, {})
        for sid, pid in assignments.items()
    }
    gallery = {
        "ref58": PlayerProfile(
            "ref58",
            "58号裁判",
            58,
            tuple(
                PlayerPrototype(f"pr_{i}", "ref58", "generic", feats[segs[i].segment_id], 0.9, 1)
                for i in range(2)
            ),
            "active",
            1,
        ),
        "fake_p58": PlayerProfile(
            "fake_p58",
            "58号球员",
            58,
            tuple(
                PlayerPrototype(f"pf_{i}", "fake_p58", "generic", feats[segs[i].segment_id], 0.9, 1)
                for i in range(20, 22)
            ),
            "active",
            1,
        ),
    }
    matcher = IncrementalMatcher(roles=roles, teams=teams, require_dual_witness=True)
    new_assign, new_gal, _ = consolidate_canonical_gallery(
        segs,
        feats,
        assignments,
        gallery,
        decisions,
        matcher=matcher,
        revision=2,
        roles=roles,
        teams=teams,
        enforce_semantic_cannot_link=True,
    )
    assert "ref58" in new_gal and "fake_p58" in new_gal
    assert new_assign[segs[20].segment_id] == "fake_p58"


def test_strong_non_target_stray_ocr_blocks_shared_digit_false_merges() -> None:
    """Unconfirmed strong votes for '32' must block #3, and '27' must block #32 despite shared digit."""
    s3 = _seg("v1", 1, 0, 30)
    s32 = _seg("v2", 1, 0, 30)
    p3 = PlayerProfile(
        "p3",
        "3号球员",
        3,
        (
            PlayerPrototype(
                "pr3", "p3", "generic", _feat(s3.segment_id, number=3, angle=0.0), 0.9, 1
            ),
        ),
        "active",
        1,
    )
    p32 = PlayerProfile(
        "p32",
        "32号球员",
        32,
        (
            PlayerPrototype(
                "pr32", "p32", "generic", _feat(s32.segment_id, number=32, angle=65.0), 0.9, 1
            ),
        ),
        "active",
        1,
    )

    q_32_into_3 = _seg("v3", 1, 0, 30)
    f_32_into_3 = _feat(q_32_into_3.segment_id, number=None, votes={32: 5.76}, angle=0.0)
    q_3_32_into_3 = _seg("v4", 1, 0, 30)
    f_3_32_into_3 = _feat(
        q_3_32_into_3.segment_id, number=None, votes={3: 0.99, 32: 4.01}, angle=0.0
    )
    q_27_into_32 = _seg("v5", 1, 0, 30)
    f_27_into_32 = _feat(q_27_into_32.segment_id, number=None, votes={27: 4.59}, angle=65.0)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [f_32_into_3, f_3_32_into_3, f_27_into_32],
        [p3, p32],
        segments=[s3, s32, q_32_into_3, q_3_32_into_3, q_27_into_32],
        batch_id="b-stray",
        from_revision=1,
    )
    by_id = {d.segment_id: d for d in plan.decisions}
    assert by_id[q_32_into_3.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert (
        by_id[q_32_into_3.segment_id].evidence["player_scores"]["p3"]["blocked_by"]
        == "jersey_conflict"
    )
    assert by_id[q_3_32_into_3.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert (
        by_id[q_3_32_into_3.segment_id].evidence["player_scores"]["p3"]["blocked_by"]
        == "jersey_conflict"
    )
    assert by_id[q_27_into_32.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert (
        by_id[q_27_into_32.segment_id].evidence["player_scores"]["p32"]["blocked_by"]
        == "jersey_conflict"
    )


def test_unknown_team_recovery_blocks_weak_or_unnumbered_cross_team_leak() -> None:
    """team=unknown with single weak OCR vote or unnumbered segment at dist=0.13 must stay deferred."""
    s_min = _seg("v1", 1, 0, 30)
    p_min = PlayerProfile(
        "p_min_5",
        "5号球员",
        5,
        (
            PlayerPrototype(
                "pr5", "p_min_5", "generic", _feat(s_min.segment_id, number=5, angle=0.0), 0.9, 1
            ),
        ),
        "active",
        1,
    )
    q_weak = _seg("v2", 1, 0, 30)
    # Single weak vote {5: 0.4} at angle 28 deg (dist ~ 0.117 <= 0.18)
    f_weak = _feat(q_weak.segment_id, number=None, votes={5: 0.4}, angle=28.0)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [f_weak],
        [p_min],
        segments=[s_min, q_weak],
        batch_id="b-unk",
        from_revision=1,
        roles={s_min.segment_id: "player", q_weak.segment_id: "player"},
        teams={s_min.segment_id: "MIN", q_weak.segment_id: "unknown"},
    )
    assert plan.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
    assert plan.decisions[0].evidence["reason"] == "ambiguous_candidate_deferred"


def test_duplicate_box_shadow_suppression_protects_master_long_track() -> None:
    """High-IoU short duplicate box must be suppressed so master long track keeps the slot."""
    s_anchor1 = _seg("v1", 1, 0, 30)
    s_anchor2 = _seg("v2", 1, 0, 30)
    s_master = _seg("v3", 4, 0, 120, bbox=(100.0, 100.0, 160.0, 260.0))
    s_shadow = _seg("v3", 16, 20, 6, bbox=(102.0, 101.0, 159.0, 258.0))

    feats = {
        s_anchor1.segment_id: _feat(s_anchor1.segment_id, number=27, angle=0.0, quality=0.92),
        s_anchor2.segment_id: _feat(s_anchor2.segment_id, number=27, angle=2.0, quality=0.91),
        s_master.segment_id: _feat(
            s_master.segment_id, number=None, votes={27: 0.81}, angle=4.0, quality=0.90
        ),
        s_shadow.segment_id: _feat(
            s_shadow.segment_id, number=None, votes={28: 0.98}, angle=8.0, quality=0.86
        ),
    }
    raw_tracks = {
        4: [{"frame_idx": o.frame_idx, "bbox_xyxy": o.bbox_xyxy} for o in s_master.observations],
        16: [{"frame_idx": o.frame_idx, "bbox_xyxy": o.bbox_xyxy} for o in s_shadow.observations],
    }
    dup_cands = find_duplicate_long_track_candidates(raw_tracks)
    assert any(sh == 16 and ma == 4 for sh, ma, _, _ in dup_cands)

    matcher = IncrementalMatcher(require_dual_witness=True, max_prototypes=12)
    assign, _, decs = recompute_canonical(
        [s_anchor1, s_anchor2, s_master, s_shadow], feats, matcher
    )
    assert s_master.segment_id in assign
    assert s_shadow.segment_id not in assign
    assert decs[s_shadow.segment_id].evidence["reason"] == "duplicate_box_suppressed"


def test_prototype_view_diversity_and_high_ocr_vid_frontal_fallback_and_low_ocr_discovery() -> None:
    """Prototypes keep non-OCR views, >14 OCR vids still unlock frontal fallback, and tight starter discovers."""
    # 1. Prototype diversity: 12 OCR segments + 4 non-OCR high-quality segments -> reserves non-OCR slots
    segs = [_seg(f"c{i}", 1, 0, 30) for i in range(16)]
    feats = {
        s.segment_id: _feat(
            s.segment_id, number=15 if i < 12 else None, angle=0.0, quality=0.95 - 0.005 * i
        )
        for i, s in enumerate(segs)
    }
    p15 = PlayerProfile("p15", "15号球员", 15, (), "active", 1)
    matcher = IncrementalMatcher(max_prototypes=12, require_dual_witness=True)
    protos = select_canonical_prototypes(
        p15,
        [s.segment_id for s in segs],
        feats,
        max_prototypes=12,
        min_quality=0.5,
        min_prototype_weight=0.1,
        transition_segments=(),
        segments_by_id={s.segment_id: s for s in segs},
        all_roles={},
        all_teams={},
        assignments={s.segment_id: "p15" for s in segs},
        player_to_segments={"p15": [s.segment_id for s in segs]},
        prototype_factory=matcher._prototype,
        revision=2,
    )
    assert len(protos) == 12
    non_ocr_protos = [
        pr for pr in protos if pr.feature.jersey is None or pr.feature.jersey.number is None
    ]
    assert len(non_ocr_protos) >= 3

    # 2. _evaluate_dual_witness allows tight_frontal_fallback when total_ocr_vids = 20 (> 14)
    ocr_segs = [_seg(f"o{i}", 1, 0, 20) for i in range(20)]
    front_segs = [_seg(f"f{i}", 1, 0, 20) for i in range(4)]
    q_seg = _seg("qf", 1, 0, 25)
    all_segs = ocr_segs + front_segs + [q_seg]
    all_feats = {}
    for s in ocr_segs:
        all_feats[s.segment_id] = _feat(s.segment_id, number=15, angle=45.0, quality=0.90)
    for s in front_segs:
        all_feats[s.segment_id] = _feat(
            s.segment_id, number=None, votes={}, angle=0.0, quality=0.88
        )
    all_feats[q_seg.segment_id] = _feat(
        q_seg.segment_id, number=None, votes={}, angle=3.0, quality=0.88
    )

    p15_full = PlayerProfile(
        "p15",
        "15号球员",
        15,
        tuple(
            PlayerPrototype(f"po_{i}", "p15", "generic", all_feats[s.segment_id], 0.9, 1)
            for i, s in enumerate(ocr_segs[:8])
        )
        + tuple(
            PlayerPrototype(f"pf_{i}", "p15", "generic", all_feats[s.segment_id], 0.88, 1)
            for i, s in enumerate(front_segs)
        ),
        "active",
        1,
    )
    eng = matcher.plan(
        [all_feats[q_seg.segment_id]],
        [p15_full],
        segments=all_segs,
        batch_id="b-front",
        from_revision=1,
        feature_index=all_feats,
        player_assignments={s.segment_id: "p15" for s in ocr_segs + front_segs},
    )
    assert eng.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING

    # 3. Low-OCR tight 4-clip starter cluster (with weak unconfirmed votes {1: 1.6}) discovers cleanly
    starter_segs = [_seg(f"s{i}", 1, 0, 25) for i in range(5)]
    filler_segs = [_seg(f"fill{i}", 9, 0, 25) for i in range(20)]
    s_feats = [
        _feat(
            s.segment_id,
            number=None,
            votes={1: 1.6} if idx < 2 else {},
            angle=idx * 1.5,
            quality=0.85,
        )
        for idx, s in enumerate(starter_segs)
    ]
    plan_s = matcher.plan(
        s_feats,
        [],
        segments=starter_segs + filler_segs,
        batch_id="b-starter",
        from_revision=1,
        require_dual_witness=True,
    )
    assert len(plan_s.new_players) == 1
    assert all(d.outcome == DecisionOutcome.CREATED_NEW for d in plan_s.decisions)
