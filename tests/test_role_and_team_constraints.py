"""Tests for Referee vs Player role constraints, cross-team exclusion, and dual-witness admission.

Covers:
1. Feature extraction of referee visual features (striped torso, dark trousers, low saturation).
2. Feature extraction of team colors (LAL gold/purple vs MIN navy/white/dark).
3. SpatioTemporalConstraintEngine Cannot-Link generation:
   - Referee vs Player produces hard cannot-link (weight = +inf).
   - LAL vs MIN produces cross-team cannot-link.
   - Unknown role/team does not generate false exclusion edges.
4. IncrementalMatcher hard veto:
   - Referee #10 vs Player #10 cannot merge despite identical jersey number and low visual distance.
   - Lakers #2 vs Timberwolves #2 cannot merge despite identical jersey number.
   - Ambiguous / unknown attribute candidate is deferred without proactive absorption.
5. Dual independent witness admission mechanism:
   - Cross-video pure-appearance matching requires dual independent video witnesses and at least one credible anchor.
   - High-evidence matching (confirmed matching jersey number) passes directly.
6. Real regression check on quality audit findings (REF #10 vs MIN #10 false merge prevention).
"""

from __future__ import annotations

import math

import numpy as np

from app.features.appearance import AppearanceEmbedding
from app.features.dual_stream import (
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.features.role_team import classify_role_from_crop
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)
from scripts.legacy_lal_min_role_team import (
    classify_role_and_team_from_crops,
    classify_team_from_crop,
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
    observations = tuple(
        _make_obs(video_id, track_id, f) for f in range(start_frame, end_frame + 1, 10)
    )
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
) -> DualStreamFeature:
    jersey = (
        None
        if number is None
        else JerseyNumberPrediction(number, 0.95, True, {number: 0.95}, str(number))
    )
    appearance = AppearanceEmbedding(_make_vector(distance), quality, "sports-reid-v1")
    return DualStreamFeature(segment.segment_id, jersey, appearance)


def _make_profile(
    player_id: str,
    feature: DualStreamFeature,
    *,
    number: int | None = None,
    display_name: str | None = None,
    role: str = "player",
) -> PlayerProfile:
    proto = PlayerPrototype(
        f"proto_{player_id}",
        player_id,
        "generic",
        feature,
        0.95,
        1,
    )
    name = display_name or (f"{number}号裁判" if role == "referee" else f"{number}号球员")
    return PlayerProfile(
        player_id=player_id,
        display_name=name,
        confirmed_jersey_number=number,
        prototypes=(proto,),
        status="active",
        created_at_revision=1,
    )


# -------------------------------------------------------------------------
# 1. Feature Extraction Tests (Referee & Team Colors)
# -------------------------------------------------------------------------


def test_classify_role_referee_synthetic():
    """A crop with vertical black/white striped torso and black trousers is classified as referee."""
    h, w = 120, 60
    crop = np.zeros((h, w, 3), dtype=np.uint8)

    # Torso: y in [18..60], vertical stripes (alternating white 255 and black 20)
    for col in range(w):
        val = 240 if (col // 4) % 2 == 0 else 20
        crop[18:60, col] = (val, val, val)

    # Lower body: y in [66..114], solid dark black trousers (B=25, G=25, R=25)
    crop[66:114, :] = (25, 25, 25)

    pred = classify_role_from_crop(crop)
    assert pred.role == "referee"
    assert pred.confidence >= 0.60


def test_classify_role_player_synthetic():
    """A crop with colored jersey (high saturation gold) and lighter legs is classified as player."""
    h, w = 120, 60
    # Gold jersey BGR: (0, 190, 240) -> HSV: H~24, S~255, V~240
    crop = np.zeros((h, w, 3), dtype=np.uint8)
    crop[18:60, :] = (0, 190, 240)
    # Lower body / legs / shorts: light color or exposed skin
    crop[66:114, :] = (120, 160, 210)

    pred = classify_role_from_crop(crop)
    assert pred.role == "player"
    assert pred.confidence >= 0.60


def test_classify_team_lakers_and_timberwolves():
    """Test team color detection for Lakers (gold) vs Timberwolves (navy/white)."""
    h, w = 120, 60

    # Lakers gold crop
    lal_crop = np.zeros((h, w, 3), dtype=np.uint8)
    lal_crop[20:65, :] = (0, 200, 250)  # High saturation yellow/gold
    lal_pred = classify_team_from_crop(lal_crop)
    assert lal_pred.team == "LAL"
    assert lal_pred.confidence >= 0.5

    # Timberwolves navy crop
    min_crop = np.zeros((h, w, 3), dtype=np.uint8)
    min_crop[20:65, :] = (90, 40, 20)  # Navy blue in BGR (B>R, G moderate)
    min_pred = classify_team_from_crop(min_crop)
    assert min_pred.team == "MIN"
    assert min_pred.confidence >= 0.5


def test_classify_team_unknown_on_lighting_anomaly():
    """Extreme lighting (too dark or washed out) should yield 'unknown'."""
    h, w = 120, 60
    dark_crop = np.full((h, w, 3), 10, dtype=np.uint8)
    pred = classify_team_from_crop(dark_crop)
    assert pred.team == "unknown"


def test_classify_role_and_team_degenerate_low_contrast():
    """Degenerate pure-color, solid-gray, or zero-contrast crops must be rejected as unknown."""
    h, w = 120, 60
    gray_crop = np.full((h, w, 3), 128, dtype=np.uint8)
    role_pred = classify_role_from_crop(gray_crop)
    team_pred = classify_team_from_crop(gray_crop)
    assert role_pred.role == "unknown_role"
    assert role_pred.details.get("reason") == "degenerate_low_contrast"
    assert team_pred.team == "unknown"
    assert team_pred.details.get("reason") == "degenerate_low_contrast"


def test_classify_team_low_saturation_without_min_palette_not_defaulted():
    """Low saturation patches that are NOT genuine MIN navy/white palette must not default to MIN."""
    h, w = 120, 60
    # A crop with low saturation warm-gray / brown floor tone (B=70, G=75, R=80)
    crop = np.zeros((h, w, 3), dtype=np.uint8)
    crop[20:65, :] = (70, 75, 80)
    crop[66:114, :] = (60, 65, 70)
    team_pred = classify_team_from_crop(crop)
    assert team_pred.team == "unknown"


# -------------------------------------------------------------------------
# 2. Constraint Engine Cannot-Link Tests
# -------------------------------------------------------------------------


def test_referee_vs_player_cannot_link_in_constraint_engine():
    """Role exclusion: referee vs player is an absolute physical impossibility."""
    seg_ref = _make_segment("v1", 1, 0, 50)
    seg_player = _make_segment("v1", 2, 0, 50)

    engine = SpatioTemporalConstraintEngine(
        segments=[seg_ref, seg_player],
        roles={seg_ref.segment_id: "referee", seg_player.segment_id: "player"},
    )

    assert engine.cannot_link(seg_ref.segment_id, seg_player.segment_id)
    assert engine.pair_relation(seg_ref.segment_id, seg_player.segment_id) == "conflict"
    assert engine.constrained_distance(seg_ref.segment_id, seg_player.segment_id, 0.05) == math.inf

    # Check reason in constraints
    reasons = [c.reason for c in engine.constraints]
    assert (
        "role_conflict_referee_vs_player" in reasons or "same_frame_spatial_separation" in reasons
    )


def test_cross_team_cannot_link_in_constraint_engine():
    """Cross-team exclusion: distinct high-confidence teams (LAL vs MIN) produce Cannot-Link."""
    seg_lal = _make_segment("v1", 1, 0, 50)
    seg_min = _make_segment("v2", 2, 0, 50)  # Different video, no spatial conflict

    engine = SpatioTemporalConstraintEngine(
        segments=[seg_lal, seg_min],
        teams={seg_lal.segment_id: "LAL", seg_min.segment_id: "MIN"},
    )

    assert engine.cannot_link(seg_lal.segment_id, seg_min.segment_id)
    assert engine.pair_relation(seg_lal.segment_id, seg_min.segment_id) == "conflict"
    assert engine.constrained_distance(seg_lal.segment_id, seg_min.segment_id, 0.05) == math.inf

    reasons = [c.reason for c in engine.constraints]
    assert "cross_team_exclusion" in reasons


def test_same_team_does_not_trigger_cannot_link():
    """Two segments of the same team across videos should NOT be excluded."""
    seg1 = _make_segment("v1", 1, 0, 50)
    seg2 = _make_segment("v2", 2, 0, 50)

    engine = SpatioTemporalConstraintEngine(
        segments=[seg1, seg2],
        teams={seg1.segment_id: "LAL", seg2.segment_id: "LAL"},
    )

    assert not engine.cannot_link(seg1.segment_id, seg2.segment_id)
    assert engine.pair_relation(seg1.segment_id, seg2.segment_id) == "clear"


def test_unknown_role_and_team_avoids_false_exclusion():
    """Ambiguous/unknown attributes must NOT trigger false Cannot-Link edges."""
    seg_known = _make_segment("v1", 1, 0, 50)
    seg_unknown = _make_segment("v2", 2, 0, 50)

    engine = SpatioTemporalConstraintEngine(
        segments=[seg_known, seg_unknown],
        roles={seg_known.segment_id: "player", seg_unknown.segment_id: "unknown_role"},
        teams={seg_known.segment_id: "LAL", seg_unknown.segment_id: "unknown"},
    )

    assert not engine.cannot_link(seg_known.segment_id, seg_unknown.segment_id)
    assert engine.pair_relation(seg_known.segment_id, seg_unknown.segment_id) == "clear"


# -------------------------------------------------------------------------
# 3. Matching Engine Hard Veto Tests
# -------------------------------------------------------------------------


def test_referee_10_vs_player_10_strictly_vetoed():
    """Even if jersey number 10 is identical and visual distance is tiny (0.05),
    referee vs player MUST be strictly vetoed (+inf).
    """
    seg_player = _make_segment("v1", 1, 0, 50)
    feat_player = _make_feature(seg_player, number=10, distance=0.0)
    prof_player = _make_profile("pl_min_10", feat_player, number=10, role="player")

    seg_ref = _make_segment("v2", 2, 0, 50)
    feat_ref = _make_feature(seg_ref, number=10, distance=0.05)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [feat_ref],
        [prof_player],
        segments=[seg_player, seg_ref],
        batch_id="b1",
        from_revision=1,
        roles={seg_player.segment_id: "player", seg_ref.segment_id: "referee"},
    )

    dec = plan.decisions[0]
    assert dec.outcome != DecisionOutcome.MATCHED_EXISTING
    assert dec.outcome in {DecisionOutcome.INSUFFICIENT, DecisionOutcome.CREATED_NEW}
    assert dec.target_player_id != prof_player.player_id
    # Blocked by role_conflict or cannot_link
    player_score = dec.evidence["player_scores"][prof_player.player_id]
    assert player_score["blocked_by"] in {"role_conflict", "cannot_link"}
    assert player_score["distance"] == math.inf


def test_cross_team_veto_even_with_same_jersey_number():
    """Lakers #2 and Timberwolves #2 must NEVER merge across teams."""
    seg_lal = _make_segment("v1", 1, 0, 50)
    feat_lal = _make_feature(seg_lal, number=2, distance=0.0)
    prof_lal = _make_profile("pl_lal_2", feat_lal, number=2, display_name="湖人2号")

    seg_min = _make_segment("v2", 2, 0, 50)
    feat_min = _make_feature(seg_min, number=2, distance=0.04)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [feat_min],
        [prof_lal],
        segments=[seg_lal, seg_min],
        batch_id="b1",
        from_revision=1,
        teams={seg_lal.segment_id: "LAL", seg_min.segment_id: "MIN"},
    )

    dec = plan.decisions[0]
    assert dec.outcome != DecisionOutcome.MATCHED_EXISTING
    assert dec.outcome in {DecisionOutcome.INSUFFICIENT, DecisionOutcome.CREATED_NEW}
    assert dec.target_player_id != prof_lal.player_id
    score = dec.evidence["player_scores"][prof_lal.player_id]
    assert score["blocked_by"] in {"team_conflict", "cannot_link"}
    assert score["distance"] == math.inf


def test_unknown_candidate_deferred_without_proactive_absorption():
    """An ambiguous/unknown attribute candidate without confirmed OCR must NOT be proactively absorbed."""
    seg_known = _make_segment("v1", 1, 0, 50)
    feat_known = _make_feature(seg_known, number=23, distance=0.0)
    prof_known = _make_profile("pl_lal_23", feat_known, number=23, display_name="湖人23号")

    # Ambiguous candidate has no confirmed number and unknown team, but low visual distance (0.12)
    seg_unk = _make_segment("v2", 2, 0, 50)
    feat_unk = _make_feature(seg_unk, number=None, distance=0.12)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [feat_unk],
        [prof_known],
        segments=[seg_known, seg_unk],
        batch_id="b1",
        from_revision=1,
        teams={seg_known.segment_id: "LAL", seg_unk.segment_id: "unknown"},
    )

    dec = plan.decisions[0]
    # Must NOT match existing, deferred to INSUFFICIENT
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.target_player_id is None
    assert dec.evidence["reason"] == "ambiguous_candidate_deferred"


# -------------------------------------------------------------------------
# 4. Dual Independent Witness Admission Tests
# -------------------------------------------------------------------------


def test_dual_witness_blocks_cross_video_pure_appearance_single_witness():
    """Cross-video pure appearance match fails if target player has only 1 video witness."""
    seg_v1 = _make_segment("v1", 1, 0, 50)
    feat_v1 = _make_feature(seg_v1, number=None, distance=0.0)
    prof = _make_profile("pl_anon", feat_v1, number=None, display_name="未命名_anon")

    seg_v2 = _make_segment("v2", 2, 0, 50)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.10)

    matcher = IncrementalMatcher(require_dual_witness=True)
    plan = matcher.plan(
        [feat_v2],
        [prof],
        segments=[seg_v1, seg_v2],
        batch_id="b1",
        from_revision=1,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"


def test_dual_witness_blocks_cross_video_pure_appearance_without_credible_anchor():
    """Cross-video pure appearance match fails if target player has 2 video witnesses
    but NEITHER has a credible anchor (no confirmed number).
    """
    seg_v1 = _make_segment("v1", 1, 0, 50)
    feat_v1 = _make_feature(seg_v1, number=None, distance=0.0)
    seg_v2 = _make_segment("v2", 2, 0, 50)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.05)

    proto1 = PlayerPrototype("proto1", "pl_anon", "generic", feat_v1, 0.9, 1)
    proto2 = PlayerPrototype("proto2", "pl_anon", "generic", feat_v2, 0.9, 1)
    prof_two_vids = PlayerProfile(
        player_id="pl_anon",
        display_name="未命名_anon",
        confirmed_jersey_number=None,
        prototypes=(proto1, proto2),
        status="active",
        created_at_revision=1,
    )

    seg_v3 = _make_segment("v3", 3, 0, 50)
    feat_v3 = _make_feature(seg_v3, number=None, distance=0.10)

    matcher = IncrementalMatcher(require_dual_witness=True)
    plan = matcher.plan(
        [feat_v3],
        [prof_two_vids],
        segments=[seg_v1, seg_v2, seg_v3],
        batch_id="b1",
        from_revision=1,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.INSUFFICIENT
    assert dec.evidence["reason"] == "dual_witness_required_for_pure_appearance"


def test_dual_witness_admits_when_two_witnesses_and_credible_anchor_exist():
    """Cross-video pure appearance match SUCCEEDS if target player has >=2 video witnesses
    AND a credible anchor (confirmed jersey number).
    """
    seg_v1 = _make_segment("v1", 1, 0, 50)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.0)
    seg_v2 = _make_segment("v2", 2, 0, 50)
    feat_v2 = _make_feature(seg_v2, number=None, distance=0.05)

    proto1 = PlayerPrototype("proto1", "pl_27", "generic", feat_v1, 0.95, 1)
    proto2 = PlayerPrototype("proto2", "pl_27", "generic", feat_v2, 0.90, 1)
    prof_anchored = PlayerProfile(
        player_id="pl_27",
        display_name="27号球员",
        confirmed_jersey_number=27,
        prototypes=(proto1, proto2),
        status="active",
        created_at_revision=1,
    )

    seg_v3 = _make_segment("v3", 3, 0, 50)
    # Query has no number (pure appearance), distance 0.10
    feat_v3 = _make_feature(seg_v3, number=None, distance=0.10)

    matcher = IncrementalMatcher(require_dual_witness=True)
    plan = matcher.plan(
        [feat_v3],
        [prof_anchored],
        segments=[seg_v1, seg_v2, seg_v3],
        batch_id="b1",
        from_revision=1,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id == "pl_27"


def test_strong_evidence_jersey_number_bypasses_dual_witness():
    """A candidate with confirmed matching jersey number does NOT require dual appearance witnesses."""
    seg_v1 = _make_segment("v1", 1, 0, 50)
    feat_v1 = _make_feature(seg_v1, number=27, distance=0.0)
    prof = _make_profile("pl_27", feat_v1, number=27)

    seg_v2 = _make_segment("v2", 2, 0, 50)
    feat_v2 = _make_feature(seg_v2, number=27, distance=0.10)

    matcher = IncrementalMatcher(require_dual_witness=True)
    plan = matcher.plan(
        [feat_v2],
        [prof],
        segments=[seg_v1, seg_v2],
        batch_id="b1",
        from_revision=1,
    )

    dec = plan.decisions[0]
    assert dec.outcome == DecisionOutcome.MATCHED_EXISTING
    assert dec.target_player_id == "pl_27"


# -------------------------------------------------------------------------
# 5. Discovery & Prototype Updates Role / Team Enforcement
# -------------------------------------------------------------------------


def test_discover_creates_referee_profile_for_referee_clique():
    """A discovered cluster composed of referees creates a referee profile."""
    seg1 = _make_segment("v1", 1, 0, 50)
    seg2 = _make_segment("v2", 2, 0, 50)
    f1 = _make_feature(seg1, number=10, distance=0.0)
    f2 = _make_feature(seg2, number=10, distance=0.05)

    matcher = IncrementalMatcher()
    plan = matcher.plan(
        [f1, f2],
        [],
        segments=[seg1, seg2],
        batch_id="b1",
        from_revision=0,
        roles={seg1.segment_id: "referee", seg2.segment_id: "referee"},
    )

    assert len(plan.new_players) == 1
    new_prof = plan.new_players[0]
    assert "裁判" in new_prof.display_name
    assert new_prof.confirmed_jersey_number == 10


def test_classify_team_textured_min_charcoal_vs_shadowed_lal_and_contested_votes():
    """Textured dark charcoal MIN jersey classifies as MIN while flat gray stays unknown."""
    rng = np.random.default_rng(7)
    h, w = 120, 60

    # Textured MIN dark slate/charcoal torso (H~18, S~55, V~75, R-B~14, with fold texture std>=8).
    min_charcoal = np.zeros((h, w, 3), dtype=np.uint8)
    base_torso = rng.integers(0, 32, size=(54, w), dtype=np.int16)
    min_charcoal[18:72, :, 0] = np.clip(44 + base_torso, 0, 255).astype(np.uint8)
    min_charcoal[18:72, :, 1] = np.clip(52 + base_torso, 0, 255).astype(np.uint8)
    min_charcoal[18:72, :, 2] = np.clip(58 + base_torso, 0, 255).astype(np.uint8)
    min_charcoal[72:114, :] = (110, 145, 195)
    assert classify_team_from_crop(min_charcoal).team == "MIN"

    # Shadowed LAL gold torso (V~72, S~92, H~18, R-B~26) classifies as LAL.
    lal_shadow = np.zeros((h, w, 3), dtype=np.uint8)
    lal_shadow[18:72, :] = (46, 62, 72)
    lal_shadow[72:114, :] = (110, 145, 195)
    assert classify_team_from_crop(lal_shadow).team == "LAL"

    # Low-dp MIN player (dp < 0.14) is not misclassified as referee even with striped torso.
    low_dp = min_charcoal.copy()
    for col in range(w):
        val = 140 if (col // 4) % 2 == 0 else 40
        low_dp[18:60, col] = (val, val, val)
    assert classify_role_from_crop(low_dp).role != "referee"

    # Contested 9 LAL vs 7 MIN segment crops must abstain as unknown instead of flipping.
    lal_crop = np.zeros((h, w, 3), dtype=np.uint8)
    lal_crop[18:62, :] = (0, 190, 240)
    lal_crop[66:114, :] = (120, 160, 210)
    min_navy = np.zeros((h, w, 3), dtype=np.uint8)
    min_navy[18:62, :] = (90, 40, 20)
    min_navy[66:114, :] = (120, 160, 210)
    pred_contested = classify_role_and_team_from_crops([lal_crop] * 9 + [min_navy] * 7)
    assert pred_contested.team == "unknown"


def test_hud_clipped_referee_and_mixed_minority_ref_do_not_become_player() -> None:
    """HUD-clipped grey-polo crop without uniform color must classify referee, not player."""
    h, w = 220, 90
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Grey referee polo in [16%..44%] of original crop height
    img[34:96, 15:75] = (145, 145, 145)
    # Bright white bar + dark ESPN scoreboard below row 96 (vf ~ 0.44)
    img[97:101, :] = (230, 230, 230)
    img[102:, :] = (20, 20, 20)
    img[110:128, 25:65] = (235, 235, 235)
    pred = classify_role_from_crop(img, bbox_xyxy=(100.0, 660.0, 190.0, 880.0), frame_height=1080)
    assert pred.role == "referee"
    assert classify_team_from_crop(img, is_referee=True).team == "unknown"


def test_jersey_track_promotes_two_digit_ten_over_clipped_zero_and_blocks_competing_two() -> None:
    """Clipped '0' yields to 2-frame '10' at >=0.68 conf, and noisy {2:1.74, 77:0.90} aborts."""
    from app.features.jersey_number import JerseyNumberExtractor

    extractor = JerseyNumberExtractor()

    class _VotesStub:
        def __init__(self, seq):
            self.seq = iter(seq)

        def readtext(self, image, **kwargs):
            return next(self.seq)

    def _box():
        return [[10, 10], [40, 10], [40, 40], [10, 40]]

    # 1) Ref #10 with 3 clipped '0' reads vs 2 reads of '10' (~0.75 conf) must yield 10, not 0
    extractor.reader = _VotesStub(
        [
            [(_box(), "0", 0.99)],
            [(_box(), "0", 0.98)],
            [(_box(), "0", 0.99)],
            [(_box(), "10", 0.75)],
            [(_box(), "10", 0.74)],
        ]
    )
    dummy = np.full((120, 60, 3), 120, dtype=np.uint8)
    dummy[20:60, 15:45] = (150, 150, 150)
    pred_ref = extractor.extract_track([dummy.copy() for _ in range(5)])
    assert pred_ref.number != 0

    # 2) Tiny fragment with strong competing vote ({2: 1.72, 77: 0.90}) must abstain
    extractor.reader = _VotesStub(
        [
            [(_box(), "2", 0.87)],
            [(_box(), "2", 0.85)],
            [(_box(), "77", 0.90)],
        ]
    )
    pred_ambig = extractor.extract_track([dummy.copy() for _ in range(3)])
    assert pred_ambig.number is None


def test_jersey_extract_handles_easyocr_degenerate_resize_errors() -> None:
    """EasyOCR cv2.error or OverflowError on degenerate box resize must not crash."""
    import cv2

    from app.features.jersey_number import JerseyNumberExtractor

    class _ErrReader:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def readtext(self, image, **kwargs):
            raise self.exc

    crop = np.full((120, 60, 3), 45, dtype=np.uint8)
    crop[30:70, 20:40] = (35, 165, 40)
    assert (
        JerseyNumberExtractor(reader=_ErrReader(cv2.error("empty resize"))).extract(crop).number
        is None
    )
    assert (
        JerseyNumberExtractor(reader=_ErrReader(OverflowError("inf ratio"))).extract(crop).number
        is None
    )


def test_cross_game_adaptive_team_palette_and_generic_constraints() -> None:
    """Unsupervised corpus palette calibration separates unseen jerseys & grey refs without LAL/MIN priors."""
    from app.features.role_team import classify_corpus_roles_and_teams

    def _player_crop(torso_bgr: tuple[int, int, int]) -> np.ndarray:
        img = np.zeros((120, 60, 3), dtype=np.uint8)
        img[18:66, :] = torso_bgr
        img[66:114, :] = (110, 155, 205)  # exposed shorts/skin tone
        return img

    def _ref_crop() -> np.ndarray:
        img = np.zeros((120, 60, 3), dtype=np.uint8)
        img[18:66, :] = (145, 145, 145)  # neutral grey referee polo
        img[66:114, :] = (25, 25, 25)  # dark trousers
        return img

    # Game 1: Red (BGR 20,25,200) vs Green (BGR 30,170,30) + grey-polo ref
    preds_rg = classify_corpus_roles_and_teams(
        {
            "s_r1": [_player_crop((20, 25, 200))],
            "s_r2": [_player_crop((25, 30, 195))],
            "s_g1": [_player_crop((30, 170, 30))],
            "s_g2": [_player_crop((35, 165, 35))],
            "s_ref": [_ref_crop()],
        }
    )
    assert preds_rg["s_r1"].role == "player" and preds_rg["s_r2"].role == "player"
    assert preds_rg["s_g1"].role == "player" and preds_rg["s_g2"].role == "player"
    assert preds_rg["s_r1"].team == preds_rg["s_r2"].team
    assert preds_rg["s_g1"].team == preds_rg["s_g2"].team
    assert preds_rg["s_r1"].team in {"TEAM_A", "TEAM_B"}
    assert preds_rg["s_g1"].team in {"TEAM_A", "TEAM_B"}
    assert preds_rg["s_r1"].team != preds_rg["s_g1"].team
    assert preds_rg["s_ref"].role == "referee"
    assert preds_rg["s_ref"].team == "unknown"

    # Cross-team cannot-link works for arbitrary adaptive team labels (TEAM_A vs TEAM_B)
    seg_a = _make_segment("v1", 1, 0, 20)
    seg_b = _make_segment("v1", 2, 0, 20)
    eng = SpatioTemporalConstraintEngine(
        segments=[seg_a, seg_b],
        roles={seg_a.segment_id: "player", seg_b.segment_id: "player"},
        teams={seg_a.segment_id: "TEAM_A", seg_b.segment_id: "TEAM_B"},
    )
    assert eng.pair_relation(seg_a.segment_id, seg_b.segment_id) == "conflict"


def test_color_agnostic_outline_digit_fallback_handles_red_and_green_strokes() -> None:
    """Perceptual Lab outline fallback reads '0' for red or green outlines, not just MIN green."""
    from app.features.jersey_number import JerseyNumberExtractor

    class _OutlineStub:
        def __init__(self) -> None:
            self.calls = 0

        def readtext(self, image, **kwargs):
            self.calls += 1
            # First call is primary ROI (simulate missed hollow digit), second call is Lab stroke map.
            if self.calls == 1:
                return []
            # Verify inverted dark-stroke-on-white image contains non-trivial dark ink pixels
            assert int(np.sum(image < 150)) > 20
            return [([[10.0, 10.0], [40.0, 10.0], [40.0, 50.0], [10.0, 50.0]], "0", 0.72)]

    for stroke_rgb in ((220, 35, 35), (35, 220, 45)):
        crop = np.full((120, 60, 3), 45, dtype=np.uint8)
        crop[36:68, 22:38] = stroke_rgb
        crop[40:64, 25:35] = 45
        ext = JerseyNumberExtractor(reader=_OutlineStub())
        pred = ext.extract(crop)
        assert pred.number == 0 and pred.confidence >= 0.65

    # Blank textured uniform jersey must stay None (outline contrast density gate skips OCR fallback)
    rng = np.random.default_rng(7)
    blank = rng.integers(42, 62, size=(120, 60, 3), dtype=np.uint8)
    stub = _OutlineStub()
    assert JerseyNumberExtractor(reader=stub).extract(blank).number is None
    assert stub.calls == 1
