"""Invariants for the unified decision layer (plan R1-R4).

These tests do not exercise the legacy pipeline.  They pin the arithmetic that
must hold before any gate is rewired: unknown is neutral, only CONTRADICTED
vetoes, appearance alone cannot match, and the three cut points behave.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.features.segment_evidence import (
    ScoredLabel,
    SegmentEvidence,
    State,
    carries_veto,
    effective_weight,
    neutral_role,
    soften,
    unknown_label,
)
from app.identity.decision_policy import DecisionMode, DecisionPolicy
from app.identity.scoring import (
    Action,
    AdmissionEvidence,
    CandidateContext,
    ProfileStats,
    decide,
    score_segment,
)
from app.identity.witness import independent_witness_count


def _evidence(**overrides) -> SegmentEvidence:
    base = dict(
        segment_id="v1_7_0",
        video_id="v1",
        t0=0.0,
        t1=4.0,
        appearance_768=np.array([1.0, 0.0], dtype=np.float32),
        appearance_512=np.array([1.0, 0.0], dtype=np.float32),
        quality=0.8,
        n_crops=5,
    )
    base.update(overrides)
    return SegmentEvidence(**base)


def _profile(**overrides) -> ProfileStats:
    base = dict(
        person_id="p1",
        appearance_512=np.array([1.0, 0.0], dtype=np.float32),
        distance_mu=0.5,
        distance_sigma=0.1,
        support=8,
    )
    base.update(overrides)
    return ProfileStats(**base)


def test_unknown_and_contradicted_have_zero_weight() -> None:
    assert effective_weight(unknown_label()) == 0.0
    contradicted = ScoredLabel("TEAM_A", 0.0, State.CONTRADICTED, reason="pair:7,9")
    assert effective_weight(contradicted) == 0.0
    assert effective_weight(ScoredLabel("TEAM_A", 0.6, State.PROBABLE)) == pytest.approx(0.6)
    assert effective_weight(ScoredLabel("TEAM_A", 1.0, State.CONFIRMED)) == 1.0


def test_only_contradicted_can_veto_and_needs_a_reason() -> None:
    assert not carries_veto(ScoredLabel("TEAM_B", 1.0, State.CONFIRMED))
    assert not carries_veto(ScoredLabel("TEAM_B", 0.0, State.CONTRADICTED))
    assert carries_veto(ScoredLabel("TEAM_B", 0.0, State.CONTRADICTED, reason="pair:1,2"))


def test_collapse_softens_confirmed_without_erasing_it() -> None:
    confirmed = ScoredLabel("TEAM_A", 1.0, State.CONFIRMED)
    softened = soften(confirmed, 0.5, "team_collapse")
    assert softened.state is State.PROBABLE
    assert softened.p == pytest.approx(0.5)
    assert soften(softened, 0.5, "again") == softened


def test_unknown_role_is_a_low_prior_player_not_a_ban() -> None:
    role = neutral_role(_evidence())
    assert role.label == "player"
    assert role.state is State.PROBABLE
    assert 0.0 < effective_weight(role) < 1.0


def test_appearance_alone_cannot_match() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    breakdown = score_segment(
        _evidence(),
        _profile(),
        CandidateContext(same_clip=True),
        policy,
    )
    assert breakdown.appearance == pytest.approx(1.10)
    assert breakdown.number == 0.0 and breakdown.team == 0.0 and breakdown.role == 0.0
    assert breakdown.total < policy.accept
    decision = decide({"p1": breakdown}, witnesses=2, policy=policy)
    assert decision.action is Action.PENDING


def test_appearance_plus_number_matches() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    evidence = _evidence(jersey_number=27, jersey_conf=0.97)
    profile = _profile(jersey_number=27, jersey_conf=0.95)
    breakdown = score_segment(evidence, profile, CandidateContext(same_clip=False), policy)
    assert breakdown.number_hit
    assert breakdown.total >= policy.accept
    decision = decide({"p1": breakdown}, witnesses=2, policy=policy)
    assert decision.action is Action.MATCHED
    assert decision.person_id == "p1"


def test_unknown_fields_contribute_exactly_zero() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    bare = score_segment(_evidence(), _profile(), CandidateContext(same_clip=False), policy)
    assert bare.team == 0.0
    assert bare.number == 0.0
    # unknown role is neutralised to a low-prior player; an explicit UNKNOWN team
    # must still weigh nothing at all.
    assert _profile().team.state is State.UNKNOWN


def test_confirmed_referee_against_player_vetoes() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    referee = ScoredLabel("referee", 1.0, State.CONFIRMED, support=4)
    evidence = _evidence(role=(referee,))
    profile = _profile(role=ScoredLabel("player", 1.0, State.CONFIRMED))
    breakdown = score_segment(evidence, profile, CandidateContext(same_clip=True), policy)
    assert breakdown.veto == "role:referee_vs_player"
    assert breakdown.vetoed
    decision = decide({"p1": breakdown}, witnesses=3, policy=policy)
    assert decision.action is Action.NEW


def test_accept_needs_the_margin() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    evidence = _evidence(jersey_number=27, jersey_conf=0.97)
    first = score_segment(
        evidence, _profile(jersey_number=27, jersey_conf=0.95), CandidateContext(True), policy
    )
    second_profile = _profile(person_id="p2", jersey_number=27, jersey_conf=0.95)
    second = score_segment(evidence, second_profile, CandidateContext(True), policy)
    decision = decide({"p1": first, "p2": second}, witnesses=2, policy=policy)
    assert decision.action is Action.PENDING
    assert decision.reason == "ambiguous"


def test_new_identity_requires_two_witnesses() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    low = score_segment(
        _evidence(jersey_number=3, jersey_conf=0.99),
        _profile(jersey_number=27, jersey_conf=0.98),
        CandidateContext(False),
        policy,
    )
    assert low.total <= policy.reject
    assert decide({"p1": low}, witnesses=1, policy=policy).action is Action.PENDING
    assert decide({"p1": low}, witnesses=2, policy=policy).action is Action.NEW


def test_policy_defaults_to_legacy_and_rejects_appearance_only_accept() -> None:
    assert DecisionPolicy().mode is DecisionMode.LEGACY
    with pytest.raises(ValueError):
        DecisionPolicy(mode=DecisionMode.UNIFIED, accept=1.1)


def test_evidence_is_immutable() -> None:
    evidence = _evidence()
    with pytest.raises(Exception):
        evidence.t1 = 9.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        _evidence(t0=5.0, t1=1.0)


def test_negative_score_without_admission_evidence_stays_pending() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    low = score_segment(
        _evidence(jersey_number=3, jersey_conf=0.99),
        _profile(jersey_number=27, jersey_conf=0.98),
        CandidateContext(False),
        policy,
    )
    weak = AdmissionEvidence(
        jersey_number=None,
        jersey_conf=0.0,
        appearance_quality=0.2,
        n_crops=1,
        duration_s=0.2,
    )
    decision = decide({"p1": low}, witnesses=2, admission=weak, policy=policy)
    assert decision.action is Action.PENDING
    assert decision.reason == "all_below_reject_weak_admission"


def test_new_identity_accepts_high_quality_or_high_confidence_number() -> None:
    policy = DecisionPolicy(mode=DecisionMode.UNIFIED)
    low = score_segment(
        _evidence(jersey_number=3, jersey_conf=0.99),
        _profile(jersey_number=27, jersey_conf=0.98),
        CandidateContext(False),
        policy,
    )
    clean = AdmissionEvidence(
        appearance_quality=0.8,
        n_crops=6,
        duration_s=2.0,
    )
    numbered = AdmissionEvidence(
        jersey_number=3,
        jersey_conf=0.95,
        appearance_quality=0.1,
        n_crops=1,
        duration_s=0.2,
    )
    assert decide({"p1": low}, witnesses=2, admission=clean, policy=policy).action is Action.NEW
    assert decide({"p1": low}, witnesses=2, admission=numbered, policy=policy).action is Action.NEW


def test_independent_witness_count_uses_temporal_blocks() -> None:
    class Seg:
        def __init__(self, video_id: str, start_time_s: float, end_time_s: float) -> None:
            self.video_id = video_id
            self.start_time_s = start_time_s
            self.end_time_s = end_time_s

    assert independent_witness_count([Seg("v1", 0.0, 5.0)]) == 1
    assert independent_witness_count([Seg("v1", 0.0, 5.0), Seg("v1", 2.0, 7.0)]) == 1
    assert independent_witness_count([Seg("v1", 0.0, 5.0), Seg("v1", 8.0, 12.0)]) == 2
    assert independent_witness_count([Seg("v1", 0.0, 5.0), Seg("v2", 1.0, 4.0)]) == 2
