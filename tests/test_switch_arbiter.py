"""L2 switch arbiter tests: candidates are accepted only on explicit evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace

from app.features.switch_arbiter import (
    SwitchArbiter,
    SwitchCandidate,
    SwitchPolicy,
    merge_candidate_from_stitch,
    split_candidate_from_change_point,
)


@dataclass(frozen=True)
class _ChangePoint:
    transition_start: int
    transition_end: int
    d_cross: float
    left_number: int | None
    right_number: int | None
    reason: str
    left_role: str | None = None
    right_role: str | None = None
    left_team: str | None = None
    right_team: str | None = None
    physical_kind: str = ""
    physical_gap_frames: int = 0
    physical_distance_px: float = 0.0
    physical_iou: float = 0.0
    ocr_support: int = 0
    left_number_source: float = 1.0
    right_number_source: float = 1.0


@dataclass(frozen=True)
class _Stitch:
    short_track_id: int
    target_track_id: int
    gap_frames: int
    extrap_norm_err: float
    reference_frame_idx: int
    same_frame_iou: float = 0.0


def _cp(
    *,
    left=None,
    right=None,
    d_cross=0.44,
    reason="appearance",
    left_role=None,
    right_role=None,
    left_team=None,
    right_team=None,
    physical_kind="",
    physical_gap_frames=0,
    physical_distance_px=0.0,
    physical_iou=0.0,
    ocr_support=0,
    left_number_source=1.0,
    right_number_source=1.0,
):
    return _ChangePoint(
        10,
        20,
        d_cross,
        left,
        right,
        reason,
        left_role,
        right_role,
        left_team=left_team,
        right_team=right_team,
        physical_kind=physical_kind,
        physical_gap_frames=physical_gap_frames,
        physical_distance_px=physical_distance_px,
        physical_iou=physical_iou,
        ocr_support=ocr_support,
        left_number_source=left_number_source,
        right_number_source=right_number_source,
    )


def test_same_team_number_timeline_rescue_stays_pending():
    candidate = split_candidate_from_change_point(
        _cp(
            left=22,
            right=28,
            reason="number_timeline_rescue;number_timeline=22->28",
            left_team="TEAM_A",
            right_team="TEAM_A",
            ocr_support=3,
        ),
        video_id="clip",
        track_id=18,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert decision.rule == "insufficient_confirmation"


def test_cross_team_number_timeline_rescue_is_accepted():
    candidate = split_candidate_from_change_point(
        _cp(
            left=14,
            right=25,
            reason="number_timeline_rescue;number_timeline=14->25",
            left_team="TEAM_A",
            right_team="TEAM_B",
            ocr_support=3,
        ),
        video_id="clip",
        track_id=52,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "number_timeline"


def test_same_team_rescue_with_physical_jump_is_accepted():
    candidate = split_candidate_from_change_point(
        _cp(
            left=2,
            right=4,
            reason="number_timeline_rescue;number_timeline=2->4",
            left_team="TEAM_A",
            right_team="TEAM_A",
            ocr_support=3,
            physical_kind="teleport",
            physical_gap_frames=1,
            physical_distance_px=300.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=17,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule in {"number_timeline", "physical_teleport"}


def test_number_timeline_conflict_accepts_split():
    candidate = split_candidate_from_change_point(
        _cp(left=27, right=10, reason="ocr", ocr_support=3),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "number_timeline"


def test_number_conflict_without_repeated_support_stays_pending():
    candidate = split_candidate_from_change_point(
        _cp(left=48, right=42, reason="ocr", ocr_support=1),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert decision.rule == "insufficient_confirmation"


def test_appearance_plus_role_change_accepts_split():
    candidate = split_candidate_from_change_point(
        _cp(left=None, right=None, d_cross=0.20, reason="appearance;role_shift"),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "appearance_semantics"


def test_two_sided_role_labels_accept_split_without_reason_hint():
    candidate = split_candidate_from_change_point(
        _cp(
            left=None,
            right=None,
            d_cross=0.20,
            reason="appearance",
            left_role="player",
            right_role="referee",
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "role_separation"


def test_unknown_role_is_not_a_role_change():
    candidate = split_candidate_from_change_point(
        _cp(
            left=None,
            right=None,
            d_cross=0.20,
            reason="appearance",
            left_role="unknown_role",
            right_role="player",
        ),
        video_id="clip",
        track_id=3,
    )
    assert SwitchArbiter().decide(candidate).outcome == "pending"


def test_two_sided_team_labels_without_number_stay_pending():
    candidate = split_candidate_from_change_point(
        _cp(
            left=None,
            right=None,
            d_cross=0.20,
            reason="appearance",
            left_team="TEAM_A",
            right_team="TEAM_B",
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert decision.rule == "insufficient_confirmation"


def test_two_sided_team_labels_with_number_conflict_accept():
    candidate = split_candidate_from_change_point(
        _cp(
            left=9,
            right=23,
            d_cross=0.20,
            reason="appearance",
            left_team="TEAM_A",
            right_team="TEAM_B",
            ocr_support=3,
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "number_timeline"


def test_two_sided_team_labels_with_physical_jump_accept():
    candidate = split_candidate_from_change_point(
        _cp(
            left=None,
            right=None,
            d_cross=0.20,
            reason="appearance",
            left_team="TEAM_A",
            right_team="TEAM_B",
            physical_kind="teleport",
            physical_gap_frames=1,
            physical_distance_px=300.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "physical_teleport"


def test_appearance_only_split_is_pending_by_default():
    candidate = split_candidate_from_change_point(
        _cp(d_cross=0.20, reason="appearance"), video_id="clip", track_id=3
    )
    assert SwitchArbiter().decide(candidate).outcome == "pending"


def test_appearance_only_split_can_be_opted_in():
    candidate = split_candidate_from_change_point(
        _cp(d_cross=0.20, reason="appearance"), video_id="clip", track_id=3
    )
    policy = SwitchPolicy(allow_appearance_only_split=True)
    assert SwitchArbiter(policy).decide(candidate).outcome == "accepted"


def test_number_conflict_with_low_center_source_stays_pending():
    candidate = split_candidate_from_change_point(
        _cp(
            left=23,
            right=25,
            reason="ocr",
            ocr_support=3,
            left_number_source=1.0,
            right_number_source=0.0,
        ),
        video_id="clip",
        track_id=59,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert "main-box source" in decision.reason


def test_number_conflict_with_clipped_suffix_stays_pending():
    candidate = split_candidate_from_change_point(
        _cp(left=17, right=7, reason="ocr", ocr_support=3),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert "clipped suffix" in decision.reason


def test_merge_without_team_semantics_waits():
    stitch = _Stitch(1, 2, gap_frames=5, extrap_norm_err=0.05, reference_frame_idx=100)
    candidate = merge_candidate_from_stitch(stitch, video_id="clip", team_known=False)
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert decision.rule == "semantics_not_ready"


def test_merge_with_confirmed_team_conflict_is_rejected():
    stitch = _Stitch(1, 2, gap_frames=5, extrap_norm_err=0.05, reference_frame_idx=100)
    candidate = merge_candidate_from_stitch(
        stitch, video_id="clip", team_known=True, team_conflict=True
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "rejected"
    assert decision.rule == "hard_conflict"


def test_merge_with_team_semantics_and_geometry_accepts():
    stitch = _Stitch(1, 2, gap_frames=5, extrap_norm_err=0.05, reference_frame_idx=100)
    candidate = merge_candidate_from_stitch(stitch, video_id="clip", team_known=True)
    assert SwitchArbiter().decide(candidate).outcome == "accepted"


def test_policy_sha_is_stable_and_changes_with_policy():
    policy = SwitchPolicy()
    assert len(policy.sha256()) == 64
    assert policy.sha256() == SwitchPolicy().sha256()
    assert replace(policy, min_split_score=2.0).sha256() != policy.sha256()


def test_candidates_require_a_source():
    try:
        SwitchCandidate(
            track_key=("clip", 1),
            left_frame=0,
            right_frame=1,
            kind="split",
            sources=(),
            score=1.0,
        )
    except ValueError as exc:
        assert "source" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_guarded_teleport_accepts_split_without_number_or_role():
    candidate = split_candidate_from_change_point(
        _cp(
            d_cross=0.60,
            reason="teleport_split:frames=0,dist=290.0,iou=0.00,vel=290.0",
            physical_kind="teleport",
            physical_gap_frames=0,
            physical_distance_px=290.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "physical_teleport"


def test_guarded_gap_split_accepts_split_without_number_or_role():
    candidate = split_candidate_from_change_point(
        _cp(
            d_cross=0.60,
            reason="gap_split:frames=39,dist=220.0,iou=0.00,d_cos=0.600",
            physical_kind="gap",
            physical_gap_frames=39,
            physical_distance_px=220.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "accepted"
    assert decision.rule == "physical_gap"


def test_extreme_teleport_stays_pending():
    candidate = split_candidate_from_change_point(
        _cp(
            d_cross=0.60,
            reason="teleport_split:frames=0,dist=900.0,iou=0.00,vel=900.0",
            physical_kind="teleport",
            physical_gap_frames=0,
            physical_distance_px=900.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending"
    assert decision.rule == "insufficient_confirmation"


def test_same_number_vetoes_physical_split():
    candidate = split_candidate_from_change_point(
        _cp(
            left=27,
            right=27,
            d_cross=0.60,
            reason="teleport_split:frames=0,dist=290.0,iou=0.00,vel=290.0",
            physical_kind="teleport",
            physical_gap_frames=0,
            physical_distance_px=290.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    assert SwitchArbiter().decide(candidate).outcome == "pending"


def test_physical_fields_are_promoted_into_candidate_evidence():
    candidate = split_candidate_from_change_point(
        _cp(
            reason="gap_split:frames=39,dist=220.0,iou=0.00,d_cos=0.600",
            physical_kind="gap",
            physical_gap_frames=39,
            physical_distance_px=220.0,
            physical_iou=0.0,
        ),
        video_id="clip",
        track_id=3,
    )
    assert candidate.evidence["physical_kind"] == "gap"
    assert candidate.evidence["physical_gap_frames"] == 39
    assert candidate.evidence["physical_distance_px"] == 220.0
