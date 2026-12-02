"""Diagnostics must explain actual gates without changing any decisions."""

import json
from dataclasses import asdict, replace

import pytest
from test_constraints_and_matching import feature, profile, prototype, segment

from app.identity.matching import DecisionOutcome, IncrementalMatcher, recompute_canonical


def run_case(*, enabled=False, distance=0.0, quality=0.95, roles=None, teams=None, number=None):
    query, history = segment("q"), segment("h")
    q = feature(query, distance=distance, quality=quality, number=number)
    h = feature(history, number=10 if number is not None else None)
    player = profile(prototype(h), number=10 if number is not None else None)
    matcher = IncrementalMatcher(
        include_block_reasons=enabled, roles=roles, teams=teams, min_track_a_videos=2
    )
    return matcher.plan([q], [player], segments=[query, history], batch_id="test", from_revision=4)


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"distance": 0.4}, "distance"),
        ({"quality": 0.2}, "admission"),
        ({"teams": {"q_1_0": "TEAM_A", "h_1_0": "TEAM_B"}}, "team_conflict"),
        ({"roles": {"q_1_0": "player", "h_1_0": "referee"}}, "role_conflict"),
        ({"number": 27}, "jersey_conflict"),
    ],
)
def test_candidate_blocks_name_real_gate_and_diagnostics_do_not_change_outcome(kwargs, reason):
    off, on = run_case(**kwargs), run_case(enabled=True, **kwargs)
    old, new = off.decisions[0], on.decisions[0]
    assert old.outcome == new.outcome == DecisionOutcome.INSUFFICIENT
    assert reason in new.evidence["candidate_block_reasons"]["p"]["blocked_by"]
    cleaned = {
        k: v for k, v in new.evidence.items() if k not in {"blocked_by", "candidate_block_reasons"}
    }
    assert replace(new, evidence=cleaned) == old
    assert on.new_players == off.new_players and on.updated_prototypes == off.updated_prototypes


def test_success_has_no_added_evidence_and_default_off_is_exact_serialized_equivalence():
    off, on = run_case(), run_case(enabled=True)
    assert off.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING
    assert json.dumps(asdict(off), default=lambda a: a.tolist(), sort_keys=True) == json.dumps(
        asdict(on), default=lambda a: a.tolist(), sort_keys=True
    )
    assert IncrementalMatcher().include_block_reasons is False


def test_margin_and_witness_are_distinct_from_distance():
    q, h, rival = segment("q"), segment("h"), segment("r")
    feats = [feature(q), feature(h), feature(rival, distance=0.001)]
    players = [profile(prototype(feats[1])), profile(prototype(feats[2], "r"), player_id="r")]
    matcher = IncrementalMatcher(include_block_reasons=True)
    decision = matcher.plan(
        [feats[0]], players, segments=[q, h, rival], batch_id="test", from_revision=4
    ).decisions[0]
    assert "margin" in decision.evidence["blocked_by"]
    matcher = IncrementalMatcher(include_block_reasons=True, require_dual_witness=True)
    decision = matcher.plan(
        [feats[0]], players[:1], segments=[q, h], batch_id="test", from_revision=4
    ).decisions[0]
    assert "witness" in decision.evidence["blocked_by"]


def test_discovery_witness_rejection_and_transition_admission():
    q = segment("q")
    matcher = IncrementalMatcher(include_block_reasons=True)
    result = matcher.plan([feature(q)], [], segments=[q], batch_id="test", from_revision=0)
    assert set(result.decisions[0].evidence["blocked_by"]) == {"admission", "witness"}
    matcher.register_transition_segments([q.segment_id])
    result = matcher.plan([feature(q)], [], segments=[q], batch_id="test", from_revision=0)
    assert result.decisions[0].evidence["blocked_by"] == ["admission"]


def test_canonical_probe_never_changes_assignments_or_profiles():
    parts = [segment("a"), segment("b"), segment("c")]
    feats = {s.segment_id: feature(s) for s in parts}
    off = recompute_canonical(parts, feats, IncrementalMatcher())
    on = recompute_canonical(parts, feats, IncrementalMatcher(include_block_reasons=True))
    assert off[0] == on[0]
    assert [(p, x.display_name) for p, x in off[1].items()] == [
        (p, x.display_name) for p, x in on[1].items()
    ]
    for sid, decision in on[2].items():
        assert decision.outcome == off[2][sid].outcome
        if decision.outcome != DecisionOutcome.INSUFFICIENT:
            assert decision.evidence == off[2][sid].evidence


def test_diagnostic_match_after_canonical_stop_is_reported_but_never_applied(monkeypatch):
    original = IncrementalMatcher.plan

    def probe_match(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if kwargs["batch_id"] == "diagnostic-final-snapshot":
            return replace(
                result,
                decisions=tuple(
                    replace(
                        d, outcome=DecisionOutcome.MATCHED_EXISTING, target_player_id="never-apply"
                    )
                    for d in result.decisions
                ),
            )
        return result

    monkeypatch.setattr(IncrementalMatcher, "plan", probe_match)
    part = segment("one")
    assignments, gallery, decisions = recompute_canonical(
        [part],
        {part.segment_id: feature(part)},
        IncrementalMatcher(include_block_reasons=True),
    )
    assert assignments == {} and gallery == {}
    assert decisions[part.segment_id].outcome == DecisionOutcome.INSUFFICIENT
    assert decisions[part.segment_id].evidence["blocked_by"] == ["canonical_convergence"]
