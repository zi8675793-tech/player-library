"""Unified log-odds scoring for one (segment, profile) pair.

S = 1.0 * clip(z_app, -2, +1.10) + l_num + 0.6 * l_team + 0.4 * l_role + 0.3 * c_ctx

The appearance term is capped below the accept line on purpose: a perfect
appearance match plus every context bonus still cannot reach 1.5, so an
identity decision always needs a second kind of evidence (jersey, team, or a
cross-clip witness).  Unknown evidence contributes exactly zero; only
`CONTRADICTED` can veto.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from app.features.segment_evidence import (
    ScoredLabel,
    SegmentEvidence,
    State,
    effective_weight,
    neutral_role,
    unknown_label,
)
from app.identity.decision_policy import UNIFIED_POLICY, DecisionPolicy


@dataclass(frozen=True)
class ProfileStats:
    """Per-identity statistics a score is relative to, not absolute distances."""

    person_id: str
    appearance_512: np.ndarray
    distance_mu: float
    distance_sigma: float
    jersey_number: int | None = None
    jersey_conf: float = 0.0
    team: ScoredLabel = unknown_label()
    role: ScoredLabel = unknown_label()
    support: int = 0

    def __post_init__(self) -> None:
        array = np.asarray(self.appearance_512)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError("appearance_512 must be a finite 1D vector")
        if self.distance_sigma <= 0:
            raise ValueError("distance_sigma must be positive")
        if self.support < 0:
            raise ValueError("support must be non-negative")


@dataclass(frozen=True)
class CandidateContext:
    same_clip: bool
    gap_s: float = 0.0


@dataclass(frozen=True)
class AdmissionEvidence:
    """What a segment can offer if it is proposed as a brand-new identity.

    A negative score only says "nobody in the gallery looks like this".  It does
    not prove the segment is a usable enrolment view.  Without a readable jersey
    number, a blurry or very short crop is just as likely to be a tracker
    fragment, a referee, or a bench distraction; those stay ``pending`` until a
    later revision supplies real evidence.
    """

    jersey_number: int | None = None
    jersey_conf: float = 0.0
    appearance_quality: float = 0.0
    n_crops: int = 0
    duration_s: float = 0.0

    def supports_new(self, policy: DecisionPolicy) -> bool:
        if self.jersey_number is not None and self.jersey_conf >= policy.new_number_conf:
            return True
        return (
            self.appearance_quality >= policy.new_min_appearance_quality
            and self.n_crops >= policy.new_min_crops
            and self.duration_s >= policy.new_min_duration_s
        )


@dataclass(frozen=True)
class ScoreBreakdown:
    total: float
    appearance: float
    number: float
    team: float
    role: float
    context: float
    z_app: float
    number_hit: bool = False
    veto: str | None = None

    @property
    def vetoed(self) -> bool:
        return self.veto is not None


class Action(StrEnum):
    MATCHED = "matched"
    NEW = "new"
    PENDING = "pending"


@dataclass(frozen=True)
class Decision:
    action: Action
    person_id: str | None
    score: float | None
    margin: float | None
    reason: str


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _team_term(
    evidence: ScoredLabel,
    profile: ScoredLabel,
    policy: DecisionPolicy,
) -> tuple[float, str | None]:
    if evidence.state is State.CONTRADICTED or profile.state is State.CONTRADICTED:
        return 0.0, "team:contradicted"
    if evidence.state is State.UNKNOWN or profile.state is State.UNKNOWN:
        return 0.0, None
    agree = evidence.label == profile.label
    reliability = min(effective_weight(evidence), effective_weight(profile))
    if agree:
        if evidence.state is State.CONFIRMED and profile.state is State.CONFIRMED:
            return policy.team_confirmed_agree, None
        return policy.team_probable_agree * reliability, None
    if evidence.state is State.CONFIRMED and profile.state is State.CONFIRMED:
        return policy.team_confirmed_conflict, None
    return policy.team_probable_conflict * reliability, None


def _role_term(
    evidence: ScoredLabel,
    profile: ScoredLabel,
    policy: DecisionPolicy,
) -> tuple[float, str | None]:
    if evidence.state is State.UNKNOWN or profile.state is State.UNKNOWN:
        return 0.0, None
    if evidence.label == profile.label:
        return policy.role_agree, None
    if evidence.state is State.CONFIRMED and profile.state is State.CONFIRMED:
        if {evidence.label, profile.label} == {"referee", "player"}:
            return 0.0, "role:referee_vs_player"
        return policy.role_conflict, None
    return policy.role_conflict * min(effective_weight(evidence), effective_weight(profile)), None


def score_segment(
    evidence: SegmentEvidence,
    profile: ProfileStats,
    context: CandidateContext,
    policy: DecisionPolicy = UNIFIED_POLICY,
) -> ScoreBreakdown:
    """Score one segment against one profile; never raises on missing evidence."""
    distance = 1.0 - float(np.dot(evidence.appearance_512, profile.appearance_512))
    z_app = -(distance - profile.distance_mu) / profile.distance_sigma
    appearance = policy.appearance_weight * _clip(
        z_app, policy.appearance_floor, policy.appearance_cap
    )

    number_hit = False
    number = 0.0
    same_number = (
        evidence.jersey_number is not None
        and profile.jersey_number is not None
        and int(evidence.jersey_number) == int(profile.jersey_number)
    )
    other_number = (
        evidence.jersey_number is not None
        and profile.jersey_number is not None
        and int(evidence.jersey_number) != int(profile.jersey_number)
    )
    if same_number and min(evidence.jersey_conf, profile.jersey_conf) >= policy.number_high_conf:
        number = policy.number_same
        number_hit = True
    elif other_number and min(evidence.jersey_conf, profile.jersey_conf) >= policy.number_high_conf:
        number = policy.number_other

    team, team_veto = _team_term(evidence.label("team"), profile.team, policy)
    role, role_veto = _role_term(neutral_role(evidence), profile.role, policy)

    ctx = 0.0
    if context.same_clip:
        ctx += policy.same_clip_bonus
    else:
        ctx += policy.cross_clip_bonus
    if context.gap_s > policy.long_gap_s:
        ctx += policy.long_gap_penalty
    if evidence.duration < policy.short_segment_s and not number_hit:
        ctx += policy.short_segment_penalty

    total = (
        appearance
        + policy.number_weight * number
        + policy.team_weight * team
        + policy.role_weight * role
        + policy.context_weight * ctx
    )
    veto = team_veto or role_veto
    return ScoreBreakdown(
        total=total,
        appearance=appearance,
        number=policy.number_weight * number,
        team=policy.team_weight * team,
        role=policy.role_weight * role,
        context=policy.context_weight * ctx,
        z_app=z_app,
        number_hit=number_hit,
        veto=veto,
    )


def decide(
    scores: dict[str, ScoreBreakdown],
    *,
    witnesses: int,
    admission: AdmissionEvidence | None = None,
    policy: DecisionPolicy = UNIFIED_POLICY,
) -> Decision:
    """Turn a segment's candidate scores into matched / new / pending.

    ``admission`` gates only the ``new`` branch.  Passing ``None`` preserves the
    pre-P4 behaviour for callers that do not have segment evidence yet; the
    production/shadow path must pass the real packet.
    """
    eligible = {pid: score for pid, score in scores.items() if not score.vetoed}
    ordered = sorted(eligible.items(), key=lambda item: item[1].total, reverse=True)

    admission_ok = admission is None or admission.supports_new(policy)
    if not ordered:
        if witnesses >= policy.new_requires_witnesses and admission_ok:
            return Decision(Action.NEW, None, None, None, "no_eligible_candidate")
        reason = (
            "no_eligible_candidate_weak_admission"
            if witnesses >= policy.new_requires_witnesses
            else "no_eligible_candidate_low_witness"
        )
        return Decision(Action.PENDING, None, None, None, reason)

    best_id, best = ordered[0]
    second = ordered[1][1].total if len(ordered) > 1 else float("-inf")
    margin = best.total - second if len(ordered) > 1 else float("inf")
    if best.total >= policy.accept and margin >= policy.margin:
        return Decision(Action.MATCHED, best_id, best.total, margin, "accepted")
    if best.total <= policy.reject and witnesses >= policy.new_requires_witnesses:
        if admission_ok:
            return Decision(Action.NEW, None, best.total, margin, "all_below_reject")
        return Decision(
            Action.PENDING,
            best_id,
            best.total,
            margin,
            "all_below_reject_weak_admission",
        )
    return Decision(Action.PENDING, best_id, best.total, margin, "ambiguous")
