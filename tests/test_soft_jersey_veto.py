"""The opt-in veto changes two profile scores, not the distance admission gates."""

import json
import math
from collections import Counter
from dataclasses import asdict, replace

import numpy as np
import pytest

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
)
from scripts import measure_jersey_veto_cost as measurement


def fixture(*, number=10, same_frame=False):
    def segment(video, track, x):
        observations = tuple(
            TrackObservation(video, track, f, f / 60, (x, 0.0, x + 20, 50.0), 0.9) for f in range(3)
        )
        return TrackletSegment(
            f"{video}_{track}_0", video, track, 0, 2, 0.0, 2 / 60, 3, observations
        )

    old = segment("old", 1, 0.0)
    query = segment("old" if same_frame else "new", 2, 100.0)
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1

    def feature(part, jersey):
        return DualStreamFeature(
            part.segment_id,
            JerseyNumberPrediction(jersey, 0.95, True, {jersey: 0.95})
            if jersey is not None
            else None,
            AppearanceEmbedding(vector.copy(), 0.95, "synthetic-reid-v1"),
        )

    anchor = feature(old, 27)
    player = PlayerProfile(
        "p", "27", 27, (PlayerPrototype("proto", "p", "generic", anchor, 0.95, 1),), "active", 1
    )
    return feature(query, number), player, (old, query)


def score(matcher, query, player, segments):
    return matcher._player_score_details(
        query, player, SpatioTemporalConstraintEngine(segments=segments)
    )


@pytest.mark.parametrize("number", [27, 10, None])
def test_explicit_false_is_byte_identical_to_omitted_flag(number):
    query, player, segments = fixture(number=number)

    def serialized(matcher):
        plan = matcher.plan([query], [player], segments=segments, batch_id="veto", from_revision=2)
        return json.dumps(
            asdict(plan), sort_keys=True, default=lambda value: value.tolist()
        ).encode()

    assert serialized(IncrementalMatcher()) == serialized(
        IncrementalMatcher(soft_jersey_veto=False)
    )
    assert not IncrementalMatcher().soft_jersey_veto


@pytest.mark.parametrize("backup_guard", [False, True])
def test_both_veto_returns_keep_legacy_result_and_offer_finite_score(monkeypatch, backup_guard):
    query, player, segments = fixture()
    if backup_guard:
        # The first predicate currently subsumes the backup guard. Isolate the
        # latter to protect its own opt-in return without changing production.
        monkeypatch.setattr("app.identity.matching._has_conflicting_numbers", lambda _: False)
    assert score(IncrementalMatcher(soft_jersey_veto=False), query, player, segments) == (
        math.inf,
        "jersey_conflict",
        {"top2_mean": math.inf, "clean_vid_count": 0},
    )
    distance, reason, evidence = score(
        IncrementalMatcher(soft_jersey_veto=True), query, player, segments
    )
    assert distance == 6.0 and math.isfinite(distance)
    assert reason == "jersey_conflict"
    assert evidence["soft_veto"] is True


def test_soft_finite_score_still_fails_even_largest_valid_distance_gate():
    query, player, segments = fixture()
    matcher = IncrementalMatcher(
        soft_jersey_veto=True, distance_threshold=2.0, high_confidence_distance=2.0
    )
    decision = matcher.plan(
        [query], [player], segments=segments, batch_id="veto", from_revision=2
    ).decisions[0]
    assert decision.outcome != DecisionOutcome.MATCHED_EXISTING
    assert decision.target_player_id != player.player_id
    assert decision.evidence["player_scores"]["p"]["distance"] == 6.0


def test_soft_switch_keeps_nonconflicting_match():
    query, player, segments = fixture(number=27)
    decision = (
        IncrementalMatcher(soft_jersey_veto=True)
        .plan([query], [player], segments=segments, batch_id="veto", from_revision=2)
        .decisions[0]
    )
    assert decision.outcome == DecisionOutcome.MATCHED_EXISTING
    assert decision.target_player_id == "p"


@pytest.mark.parametrize("constraint", ["physical", "role", "team"])
def test_soft_switch_keeps_other_hard_vetoes(constraint):
    query, player, segments = fixture(same_frame=constraint == "physical")
    kwargs = {}
    if constraint == "role":
        kwargs["roles"] = {segments[0].segment_id: "player", query.segment_id: "referee"}
    if constraint == "team":
        kwargs["teams"] = {segments[0].segment_id: "TEAM_A", query.segment_id: "TEAM_B"}
    distance, reason, evidence = score(
        IncrementalMatcher(soft_jersey_veto=True, **kwargs), query, player, segments
    )
    assert distance == math.inf
    assert (
        reason
        == {"physical": "cannot_link", "role": "role_conflict", "team": "team_conflict"}[constraint]
    )
    assert "soft_veto" not in evidence


def test_soft_switch_leaves_unconfirmed_stray_vote_veto_untouched():
    query, player, segments = fixture(number=None)
    query = replace(query, jersey=JerseyNumberPrediction(None, 0.95, True, {10: 3.0}))
    distance, reason, evidence = score(
        IncrementalMatcher(soft_jersey_veto=True), query, player, segments
    )
    assert distance == math.inf
    assert reason == "jersey_conflict"
    assert "soft_veto" not in evidence


@pytest.mark.parametrize("penalty", [0.30, 0.45, 0.60])
def test_penalty_arm_never_leaks_into_default_path(monkeypatch, penalty):
    query, player, segments = fixture()

    def serialized(matcher):
        plan = matcher.plan([query], [player], segments=segments, batch_id="veto", from_revision=2)
        return json.dumps(asdict(plan), sort_keys=True, default=lambda v: v.tolist()).encode()

    existing_default = IncrementalMatcher()
    expected = serialized(existing_default)
    events, calls = {}, Counter()
    arm_class = measurement.recording_matcher(
        soft_jersey_veto=True, penalty=penalty, events=events, calls=calls
    )
    with monkeypatch.context() as scoped:
        # Exercise the same module-local replacement used by real replay arms.
        scoped.setattr(measurement.replay, "IncrementalMatcher", arm_class)
        distance, reason, evidence = score(
            measurement.replay.IncrementalMatcher(), query, player, segments
        )
        assert (distance, reason) == (penalty, "jersey_conflict")
        assert evidence["penalty"] == penalty
        assert calls["finite_jersey_conflict"] == 1
        assert len(events) == 1
        assert serialized(existing_default) == expected
        assert serialized(IncrementalMatcher()) == expected
        assert not IncrementalMatcher().soft_jersey_veto
    assert measurement.replay.IncrementalMatcher is IncrementalMatcher
    assert serialized(IncrementalMatcher()) == expected
    assert score(IncrementalMatcher(soft_jersey_veto=True), query, player, segments)[0] == 6.0
    hard_class = measurement.recording_matcher(
        soft_jersey_veto=False, penalty=penalty, events={}, calls=Counter()
    )
    assert serialized(hard_class()) == expected


@pytest.mark.parametrize("constraint", ["physical", "role", "team", "stray_vote"])
def test_penalty_override_preserves_untargeted_hard_vetoes(constraint):
    query, player, segments = fixture(same_frame=constraint == "physical")
    kwargs = {}
    if constraint == "role":
        kwargs["roles"] = {segments[0].segment_id: "player", query.segment_id: "referee"}
    if constraint == "team":
        kwargs["teams"] = {segments[0].segment_id: "TEAM_A", query.segment_id: "TEAM_B"}
    if constraint == "stray_vote":
        query = replace(query, jersey=JerseyNumberPrediction(None, 0.95, True, {10: 3.0}))
    arm_class = measurement.recording_matcher(
        soft_jersey_veto=True, penalty=0.30, events={}, calls=Counter()
    )
    assert score(arm_class(**kwargs), query, player, segments) == score(
        IncrementalMatcher(**kwargs), query, player, segments
    )


def test_cli_accepts_multiple_and_repeated_penalty_arguments():
    args = measurement.build_parser().parse_args(
        ["run", "--out", "unused", "--penalty", "0.30", "0.45", "--penalty", "0.60"]
    )
    assert args.penalty == [0.30, 0.45, 0.60]


@pytest.mark.parametrize("penalty", ["nan", "inf", "-0.1"])
def test_cli_rejects_invalid_penalties(penalty):
    with pytest.raises(SystemExit):
        measurement.build_parser().parse_args(["run", "--out", "unused", "--penalty", penalty])
