"""Integration checks for segment role/team admission into matching and storage."""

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
from app.features.jersey_team import MatchTeamModel
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)
from app.storage.database import connect, transaction
from app.storage.dual_stream import put_match_team_model, read_match_team_model
from app.storage.repositories import Repository


def _segment(video: str, track: int, frames=(0, 1, 2)) -> TrackletSegment:
    observations = tuple(
        TrackObservation(video, track, frame, frame / 60, (0.0, 0.0, 20.0, 50.0), 0.9)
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


def _vector(distance: float = 0.0) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0 - distance
    vector[1] = math.sqrt(max(0.0, 1 - (1 - distance) ** 2))
    return vector


def _feature(segment: TrackletSegment, *, number: int = 27, distance: float = 0.0):
    jersey = JerseyNumberPrediction(number, 0.95, True, {number: 0.95}, str(number))
    appearance = AppearanceEmbedding(_vector(distance), 0.95, "synthetic-reid-v1")
    return DualStreamFeature(segment.segment_id, jersey, appearance)


def _profile(
    *segments: TrackletSegment, name: str = "player-27", number: int = 27
) -> PlayerProfile:
    prototypes = tuple(
        PlayerPrototype(
            f"proto-{segment.segment_id}",
            "p",
            "dorsal_with_number",
            _feature(segment, number=number),
            0.95,
            2,
        )
        for segment in segments
    )
    return PlayerProfile("p", name, number, prototypes, "active", 1)


def _run(features, players, segments, **kwargs):
    matcher = IncrementalMatcher(**kwargs)
    return matcher.plan(features, players, segments=segments, batch_id="role-team", from_revision=4)


def test_unknown_role_segment_cannot_join_referee_profile() -> None:
    referee = _segment("ref", 1)
    query = _segment("q", 2)
    profile = _profile(referee, name="裁判 10", number=10)
    result = _run(
        [_feature(query, number=10, distance=0.10)],
        [profile],
        [referee, query],
        roles={referee.segment_id: "referee", query.segment_id: "unknown_role"},
    )
    decision = result.decisions[0]
    assert decision.outcome != DecisionOutcome.MATCHED_EXISTING
    assert decision.target_player_id != "p"


def test_cross_team_and_referee_blocks_use_relative_labels() -> None:
    left = _segment("a", 1)
    right = _segment("b", 2)
    profile = _profile(left)
    result = _run(
        [_feature(right, distance=0.10)],
        [profile],
        [left, right],
        roles={left.segment_id: "player", right.segment_id: "player"},
        teams={left.segment_id: "TEAM_A", right.segment_id: "TEAM_B"},
    )
    assert result.decisions[0].outcome != DecisionOutcome.MATCHED_EXISTING


def test_non_player_segment_is_isolated_before_it_can_enter_gallery() -> None:
    from run_real_batches import _role_team_admission_round

    matcher = IncrementalMatcher()
    _model, ledger, _review, _counts = _role_team_admission_round(
        matcher=matcher,
        team_model=None,
        semantics={
            "ref": [{"role": "referee"}],
            "ply": [{"role": "player"}],
        },
        team_store={},
        current_ids=["ref", "ply"],
        clip="x",
    )
    assert matcher.transition_segments == {"ref"}
    assert ledger["isolated_non_player"] == ["ref"]
    assert ledger["roles"] == {"player": 1, "referee": 1, "unknown_role": 0}


def test_collapsed_model_preserves_previous_teams_and_keeps_high_confidence(
    monkeypatch,
) -> None:
    from dataclasses import replace

    import run_real_batches as pipeline
    from app.features.jersey_team import extract_garment_observation, learn_match_team_model

    def crop(color):
        image = np.zeros((120, 60, 3), dtype=np.uint8)
        image[18:60, :] = color
        image[60:90, :] = color
        image[90:116, :] = (110, 145, 195)
        return image

    observations = [
        extract_garment_observation(crop((20, 25, 200)), frame_idx=i) for i in range(4)
    ] + [extract_garment_observation(crop((30, 170, 30)), frame_idx=i) for i in range(4)]
    observations = [observation for observation in observations if observation is not None]
    model = learn_match_team_model(observations)
    assert model is not None
    degraded = replace(
        model,
        collapsed=True,
        reliability=0.30,
        reasons=("unexplained_signatures",),
    )

    class Decision:
        role = "player"
        team = "TEAM_A"
        team_confidence = 0.80
        needs_resplit = False

    monkeypatch.setattr(
        pipeline,
        "classify_segment_semantics",
        lambda records, model: Decision(),
    )
    matcher = IncrementalMatcher()
    _model, ledger, _review, _counts = pipeline._role_team_admission_round(
        matcher=matcher,
        team_model=degraded,
        semantics={"old": [], "new": []},
        team_store={"old": "TEAM_B"},
        current_ids=["new"],
        clip="x",
    )
    assert matcher.teams["old"] == "TEAM_B"
    assert matcher.teams["new"] == "TEAM_A"
    assert ledger["degraded_team_mode"] is True
    assert ledger["preserved_previous_teams"] == 1


def test_one_sided_visible_segments_do_not_poison_healthy_match_model() -> None:
    from app.features.jersey_team import (
        GarmentObservation,
        extract_garment_observation,
        learn_match_team_model,
    )
    from run_real_batches import _role_team_admission_round

    def records(color):
        image = np.zeros((120, 60, 3), dtype=np.uint8)
        image[18:60, :] = color
        image[60:90, :] = color
        image[90:116, :] = (110, 145, 195)
        observations = [extract_garment_observation(image, frame_idx=index) for index in range(4)]
        assert all(observation is not None for observation in observations)
        return [{"role": "player", **observation.as_record()} for observation in observations]

    red = records((20, 25, 200))
    green = records((30, 170, 30))
    model = learn_match_team_model(
        [GarmentObservation.from_record(record) for record in red + green]
    )
    assert model is not None and model.usable
    semantics = {f"red-{index}": red for index in range(25)}
    updated, ledger, _review, _counts = _role_team_admission_round(
        matcher=IncrementalMatcher(),
        team_model=model,
        semantics=semantics,
        team_store={},
        current_ids=list(semantics),
        clip="one-sided",
    )
    assert ledger["collapse"]["detected"] is True
    assert updated is not None and updated.usable
    assert updated.collapsed is False


def test_low_luminance_team_labels_are_configurable() -> None:
    default = IncrementalMatcher()
    assert default.low_luminance_teams == set()  # no club fallback, no dark-team case
    custom = IncrementalMatcher(low_luminance_teams=("TEAM_B",))
    assert custom.low_luminance_teams == {"TEAM_B"}
    empty = IncrementalMatcher(low_luminance_teams=())
    assert empty.low_luminance_teams == set()


def test_admission_ledger_records_model_low_luminance_set() -> None:
    from run_real_batches import _role_team_admission_round

    model = MatchTeamModel.from_dict(
        {
            "labels": ["TEAM_A", "TEAM_B"],
            "prototypes": [
                [{"centroid": [40.0, 8.0, 20.0, 60.0, 5.0, 10.0, 9.0], "count": 10, "spread": 3.0}],
                [
                    {
                        "centroid": [160.0, 2.0, -12.0, 30.0, 1.0, -6.0, 14.0],
                        "count": 9,
                        "spread": 4.0,
                    }
                ],
            ],
            "inter_team_distance": 120.0,
            "reliability": 0.9,
            "collapsed": False,
            "reasons": [],
            "sample_count": 19,
            "team_counts": [10, 9],
            "accept_radius": 45.0,
            "min_margin": 9.0,
        }
    )
    matcher = IncrementalMatcher()
    _model, ledger, _review, _counts = _role_team_admission_round(
        matcher=matcher,
        team_model=model,
        semantics={},
        team_store={},
        current_ids=[],
        clip="x",
    )
    assert ledger["low_luminance_teams"] == ["TEAM_A"]
    assert matcher.low_luminance_teams == {"TEAM_A"}


def test_team_model_round_trips_through_sqlite(tmp_path) -> None:
    connection = connect(tmp_path / "library.sqlite3")
    try:
        with transaction(connection):
            Repository(connection).ensure_match("m1")
        model = MatchTeamModel.from_dict(
            {
                "labels": ["TEAM_A", "TEAM_B"],
                "prototypes": [
                    [
                        {
                            "centroid": [100.0, 10.0, 40.0, 80.0, 5.0, 20.0, 8.0],
                            "count": 12,
                            "spread": 4.0,
                        }
                    ],
                    [
                        {
                            "centroid": [30.0, 2.0, -15.0, 25.0, 1.0, -8.0, 12.0],
                            "count": 9,
                            "spread": 5.0,
                        }
                    ],
                ],
                "inter_team_distance": 90.0,
                "reliability": 0.8,
                "collapsed": False,
                "reasons": [],
                "sample_count": 21,
                "team_counts": [12, 9],
                "accept_radius": 40.5,
                "min_margin": 9.0,
            }
        )
        with transaction(connection):
            put_match_team_model(connection, "m1", 0, model)
        loaded = read_match_team_model(connection, "m1")
        assert loaded is not None
        assert loaded.labels == ("TEAM_A", "TEAM_B")
        assert loaded.team_counts == (12, 9)
        assert loaded.prototypes[0][0].count == 12
    finally:
        connection.close()


def test_admission_round_registers_learned_teams_and_defers_conflicts() -> None:
    import numpy as np

    from app.features.jersey_team import extract_garment_observation
    from run_real_batches import _role_team_admission_round

    def crop(torso, shorts):
        image = np.zeros((120, 60, 3), dtype=np.uint8)
        image[18:60, :] = torso
        image[60:90, :] = shorts
        image[90:116, :] = (110, 145, 195)
        return image

    def records(colour, count=4):
        result = []
        for index in range(count):
            observation = extract_garment_observation(crop(*colour), frame_idx=index, quality=1.0)
            assert observation is not None
            result.append({"role": "player", **observation.as_record()})
        return result

    red = records(((20, 25, 200), (120, 60, 20)))
    green = records(((30, 170, 30), (20, 130, 20)))
    mixed = red[:3] + green[:3]
    semantics = {"a_1_0": red, "b_1_0": green, "c_1_0": mixed}
    matcher = IncrementalMatcher(max_prototypes=4)
    model, ledger, review, counts = _role_team_admission_round(
        matcher=matcher,
        team_model=None,
        semantics=semantics,
        team_store={},
        current_ids=list(semantics),
        clip="synthetic",
    )
    assert model is not None and model.usable
    assert counts["TEAM_A"] + counts["TEAM_B"] >= 2
    assert matcher.teams["a_1_0"] in {"TEAM_A", "TEAM_B"}
    assert matcher.teams["b_1_0"] in {"TEAM_A", "TEAM_B"}
    assert matcher.teams["a_1_0"] != matcher.teams["b_1_0"]
    assert "c_1_0" in matcher.transition_segments
    assert ledger["resplit_pending"] == ["c_1_0"]
    assert review == []
