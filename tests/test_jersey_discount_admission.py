"""Mechanism tests for the jersey-number discount admission knobs.

Covers the two single-variable candidates from the remediation plan: a raw
distance cap on the discount, and a requirement for independent, time-stable,
agreeing team evidence. The default-off path must keep legacy behaviour, and a
same-person cross-camera same-number merge must survive the team gate.
"""

import math

import numpy as np
import pytest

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


def segment(video="v", track=1, frames=(0, 1, 2), *, x=0.0):
    observations = tuple(
        TrackObservation(video, track, frame, frame / 60, (x, 0.0, x + 20, 50.0), 0.9)
        for frame in frames
    )
    return TrackletSegment(
        f"{video}_{track}_{frames[0]}",
        video,
        track,
        frames[0],
        frames[-1],
        frames[0] / 60,
        frames[-1] / 60,
        len(observations),
        observations,
    )


def unit_vector(distance=0.0):
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0 - distance
    vector[1] = math.sqrt(max(0.0, 1 - (1 - distance) ** 2))
    return vector


def feature(part, *, number=27, confidence=0.95, distance=0.0):
    jersey = JerseyNumberPrediction(number, confidence, True, {number: confidence}, str(number))
    appearance = AppearanceEmbedding(unit_vector(distance), 0.95, "synthetic-reid-v1")
    return DualStreamFeature(part.segment_id, jersey, appearance)


def prototype(item, player_id="p", *, view="dorsal_with_number"):
    return PlayerPrototype(f"proto-{player_id}-{item.segment_id}", player_id, view, item, 0.95, 2)


def profile(*items, player_id="p", number=27):
    return PlayerProfile(player_id, player_id, number, tuple(items), "active", 1)


def run(features, players, segments, **matcher_kwargs):
    matcher = IncrementalMatcher(**matcher_kwargs)
    return matcher.plan(
        features,
        players,
        segments=segments,
        batch_id="synthetic-admission",
        from_revision=4,
    )


def test_default_off_preserves_legacy_discount():
    old, query = segment("old"), segment("new")
    player = profile(prototype(feature(old)))
    result = run([feature(query, distance=0.30)], [player], [old, query])
    item = result.decisions[0]
    assert item.outcome == DecisionOutcome.MATCHED_EXISTING
    assert item.best_distance == pytest.approx(0.15, abs=1e-6)


def test_cap_blocks_far_same_number():
    old, query = segment("old"), segment("new")
    player = profile(prototype(feature(old)))
    result = run(
        [feature(query, distance=0.30)], [player], [old, query], jersey_discount_raw_cap=0.25
    )
    assert result.decisions[0].outcome == DecisionOutcome.INSUFFICIENT


def test_cap_keeps_close_same_number():
    old, query = segment("old"), segment("new")
    player = profile(prototype(feature(old)))
    result = run(
        [feature(query, distance=0.20)], [player], [old, query], jersey_discount_raw_cap=0.25
    )
    item = result.decisions[0]
    assert item.outcome == DecisionOutcome.MATCHED_EXISTING
    assert item.best_distance == pytest.approx(0.10, abs=1e-6)


def test_team_gate_blocks_different_team_same_number():
    old, query = segment("old"), segment("new")
    player = profile(prototype(feature(old)))
    result = run(
        [feature(query, distance=0.30)],
        [player],
        [old, query],
        require_team_for_jersey_discount=True,
        teams={old.segment_id: "TEAM_A", query.segment_id: "TEAM_B"},
    )
    item = result.decisions[0]
    assert item.outcome != DecisionOutcome.MATCHED_EXISTING
    assert item.target_player_id != "p"


def test_team_gate_allows_same_team_cross_camera():
    old1, old2, query = segment("a"), segment("b"), segment("new")
    player = profile(prototype(feature(old1)), prototype(feature(old2)))
    result = run(
        [feature(query, distance=0.30)],
        [player],
        [old1, old2, query],
        require_team_for_jersey_discount=True,
        teams={
            old1.segment_id: "TEAM_A",
            old2.segment_id: "TEAM_A",
            query.segment_id: "TEAM_A",
        },
    )
    item = result.decisions[0]
    assert item.outcome == DecisionOutcome.MATCHED_EXISTING
    assert item.best_distance == pytest.approx(0.15, abs=1e-6)


def test_team_gate_unknown_team_keeps_ordinary_appearance_path():
    old, query = segment("old"), segment("new")
    player = profile(prototype(feature(old)))
    close = run(
        [feature(query, distance=0.20)],
        [player],
        [old, query],
        require_team_for_jersey_discount=True,
        teams={old.segment_id: "TEAM_A", query.segment_id: "UNKNOWN"},
    )
    assert close.decisions[0].outcome == DecisionOutcome.MATCHED_EXISTING
    far = run(
        [feature(query, distance=0.30)],
        [player],
        [old, query],
        require_team_for_jersey_discount=True,
        teams={old.segment_id: "TEAM_A", query.segment_id: "UNKNOWN"},
    )
    assert far.decisions[0].outcome == DecisionOutcome.INSUFFICIENT


def test_team_gate_single_frame_team_is_not_stable():
    old, query = segment("old"), segment("new", frames=(5,))
    player = profile(prototype(feature(old)))
    result = run(
        [feature(query, distance=0.30)],
        [player],
        [old, query],
        require_team_for_jersey_discount=True,
        teams={old.segment_id: "TEAM_A", query.segment_id: "TEAM_A"},
    )
    assert result.decisions[0].outcome == DecisionOutcome.INSUFFICIENT
