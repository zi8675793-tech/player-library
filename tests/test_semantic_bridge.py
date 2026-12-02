"""Pure unit tests for the legacy-label -> L0 ``ScoredLabel`` bridge."""

from dataclasses import dataclass

from app.features.segment_evidence import State, effective_weight
from app.identity.semantic_bridge import (
    RELIABILITY_THRESHOLD,
    build_state_labels,
    is_neutral_role_label,
    is_neutral_team_label,
    role_scored_label,
    team_scored_label,
)


@dataclass(frozen=True)
class FakeTeamModel:
    collapsed: bool
    reliability: float


def test_no_model_information_is_unknown_and_never_confirmed():
    labels = build_state_labels({"s1": "TEAM_A", "s2": "TEAM_B"}, {"s1": "player"}, team_model=None)
    for label in labels.teams.values():
        assert label.state is State.UNKNOWN
        assert label.label == "unknown"
        assert label.p == 0.0
        assert effective_weight(label) == 0.0
    # Roles without a calibrated role reliability must not fabricate CONFIRMED either.
    assert labels.roles["s1"].state is State.UNKNOWN
    assert effective_weight(labels.roles["s1"]) == 0.0


def test_neutral_labels_are_unknown_even_with_a_reliable_model():
    model = FakeTeamModel(collapsed=False, reliability=1.0)
    for raw in ("", "UNKNOWN", "NONE", " unknown "):
        label = team_scored_label(raw, model)
        assert label.state is State.UNKNOWN
        assert label.label == "unknown"
        assert effective_weight(label) == 0.0
    assert is_neutral_team_label("unknown")
    assert is_neutral_role_label("unknown_role")


def test_reliable_model_confirms_a_team_label():
    model = FakeTeamModel(collapsed=False, reliability=1.0)
    label = team_scored_label("team_a", model)
    assert label.state is State.CONFIRMED
    assert label.label == "TEAM_A"
    assert label.p == 1.0
    assert effective_weight(label) == 1.0


def test_collapsed_model_softens_confirmed_to_probable_with_scaled_p():
    model = FakeTeamModel(collapsed=True, reliability=0.3)
    label = team_scored_label("TEAM_B", model)
    assert label.state is State.PROBABLE
    assert label.p == 0.3
    assert label.reason == "team_model_collapsed"
    assert effective_weight(label) == 0.3


def test_low_reliability_without_collapse_also_softens():
    model = FakeTeamModel(collapsed=False, reliability=0.42)
    label = team_scored_label("TEAM_A", model)
    assert label.state is State.PROBABLE
    assert label.p == 0.42
    assert label.reason == "team_model_low_reliability"


def test_reliability_threshold_boundary_stays_confirmed():
    at_threshold = FakeTeamModel(collapsed=False, reliability=RELIABILITY_THRESHOLD)
    below_threshold = FakeTeamModel(collapsed=False, reliability=RELIABILITY_THRESHOLD - 1e-6)
    assert team_scored_label("TEAM_A", at_threshold).state is State.CONFIRMED
    assert team_scored_label("TEAM_A", below_threshold).state is State.PROBABLE


def test_role_reliability_uses_the_same_downgrade_rule():
    assert role_scored_label("player", None).state is State.UNKNOWN
    confirmed = role_scored_label("PReferee", 0.9)
    assert confirmed.state is State.CONFIRMED
    assert confirmed.label == "preferee"
    softened = role_scored_label("player", 0.25)
    assert softened.state is State.PROBABLE
    assert softened.p == 0.25


def test_build_state_labels_handles_per_segment_role_reliability_and_keeps_inputs():
    teams = {"s1": "TEAM_A", "s2": "UNKNOWN", "s3": "TEAM_B"}
    roles = {"s1": "player", "s2": "referee", "s3": "unknown_role"}
    snapshot = dict(teams)
    labels = build_state_labels(
        teams,
        roles,
        team_model=FakeTeamModel(collapsed=True, reliability=0.4),
        role_reliability={"s1": 0.9, "s2": 0.2},
    )
    assert teams == snapshot
    assert set(labels.teams) == set(teams)
    assert labels.teams["s1"].state is State.PROBABLE
    assert labels.teams["s2"].state is State.UNKNOWN
    assert labels.roles["s1"].state is State.CONFIRMED
    assert labels.roles["s2"].state is State.PROBABLE
    assert labels.roles["s3"].state is State.UNKNOWN


def test_bridge_is_deterministic_across_calls():
    model = FakeTeamModel(collapsed=True, reliability=0.3)
    first = build_state_labels({"s": "TEAM_A"}, {"s": "player"}, team_model=model)
    second = build_state_labels({"s": "TEAM_A"}, {"s": "player"}, team_model=model)
    assert first == second
