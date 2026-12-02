"""L1b fusion tests: 768-view team evidence, track consistency, no hard labels."""

from __future__ import annotations

import numpy as np

from app.features.l1b_semantics import L1aPrior, predict_l1b
from app.features.segment_evidence import SegmentEvidence, State


def _norm(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def _evidence(segment_id: str, vector: np.ndarray, track: int = 0) -> SegmentEvidence:
    return SegmentEvidence(
        segment_id=segment_id,
        video_id=segment_id.split("_")[0],
        t0=0.0,
        t1=1.0,
        appearance_768=_norm(vector),
        appearance_512=_norm(np.ones(512, dtype=np.float32)),
        quality=0.9,
        n_crops=10,
        meta={"local_track_id": track},
    )


def _priors(**overrides):
    base = {
        "1_0_0": L1aPrior("player", 0.9, "TEAM_A", 0.95),
        "1_0_1": L1aPrior("player", 0.9, "TEAM_A", 0.95),
        "2_1_0": L1aPrior("player", 0.9, "TEAM_B", 0.95),
        "2_1_1": L1aPrior("player", 0.9, "TEAM_B", 0.95),
    }
    base.update(overrides)
    return base


def test_team_centroids_and_segment_posteriors():
    a = np.zeros(768, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(768, dtype=np.float32)
    b[1] = 1.0
    evidence = {
        "1_0_0": _evidence("1_0_0", a + 0.01 * np.random.default_rng(1).normal(size=768), 0),
        "1_0_1": _evidence("1_0_1", a + 0.01 * np.random.default_rng(2).normal(size=768), 0),
        "2_1_0": _evidence("2_1_0", b + 0.01 * np.random.default_rng(3).normal(size=768), 1),
        "2_1_1": _evidence("2_1_1", b + 0.01 * np.random.default_rng(4).normal(size=768), 1),
    }
    result = predict_l1b(evidence, _priors())
    assert result.centroids.keys() == {"TEAM_A", "TEAM_B"}
    assert result.centroid_agreement == 1.0
    assert result.centroid_separation is not None and result.centroid_separation > 0.9
    for sid in ("1_0_0", "1_0_1"):
        assert result.posteriors[sid].team.label == "TEAM_A"
        assert result.posteriors[sid].role.label == "player"
        assert result.posteriors[sid].role.state is State.PROBABLE
        assert result.posteriors[sid].on_court.state is State.UNKNOWN
    for sid in ("2_1_0", "2_1_1"):
        assert result.posteriors[sid].team.label == "TEAM_B"


def test_768_view_can_override_a_weak_prior():
    a = np.zeros(768, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(768, dtype=np.float32)
    b[1] = 1.0
    evidence = {
        "1_0_0": _evidence("1_0_0", a, 0),
        "1_0_1": _evidence("1_0_1", b, 0),
        "2_1_0": _evidence("2_1_0", b, 1),
        "2_1_1": _evidence("2_1_1", b, 1),
    }
    # Pipeline says TEAM_A for the segment whose 768 vector is clearly TEAM_B.
    priors = _priors(**{"1_0_1": L1aPrior("player", 0.9, "TEAM_A", 0.9)})
    result = predict_l1b(evidence, priors, prior_strength=0.3, scale=40.0)
    assert result.posteriors["1_0_1"].team.label == "TEAM_B"


def test_without_centroids_everything_stays_unknown():
    evidence = {"1_0_0": _evidence("1_0_0", np.ones(768, dtype=np.float32), 0)}
    result = predict_l1b(evidence, {})
    posterior = result.posteriors["1_0_0"]
    assert posterior.team.label == "unknown"
    assert posterior.role.label == "unknown"
    assert posterior.team.state is State.UNKNOWN


def test_referee_on_player_track_stays_a_downgraded_candidate():
    a = np.zeros(768, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(768, dtype=np.float32)
    b[1] = 1.0
    evidence = {
        "1_0_0": _evidence("1_0_0", a, 0),
        "1_0_1": _evidence("1_0_1", a, 0),
        "2_1_0": _evidence("2_1_0", b, 1),
        "2_1_1": _evidence("2_1_1", b, 1),
    }
    priors = _priors(**{"1_0_1": L1aPrior("referee", 0.9, "TEAM_A", 0.95)})
    result = predict_l1b(evidence, priors)
    # Track 0 is 50/50 player/referee.  The referee stays PROBABLE with a lower
    # p so a single mixed track does not erase the only referee evidence.
    role = result.posteriors["1_0_1"].role
    assert role.label == "referee"
    assert role.state is State.PROBABLE
    assert role.p < 0.8


def test_team_b_prior_pushes_b_not_a():
    a = np.zeros(768, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(768, dtype=np.float32)
    b[1] = 1.0
    evidence = {
        "1_0_0": _evidence("1_0_0", a, 0),
        "1_0_1": _evidence("1_0_1", b, 0),
        "2_1_0": _evidence("2_1_0", b, 1),
        "2_1_1": _evidence("2_1_1", b, 1),
    }
    priors = _priors(
        **{
            "1_0_0": L1aPrior("player", 0.9, "TEAM_B", 0.99),
            "1_0_1": L1aPrior("player", 0.9, "TEAM_B", 0.99),
        }
    )
    result = predict_l1b(evidence, priors)
    assert result.posteriors["1_0_0"].team.label == "TEAM_B"


def _court_result(geometry, prior=None):
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    evidence = {"1_0_0": _evidence("1_0_0", vec, 0)}
    priors = {"1_0_0": prior or L1aPrior("player", 0.95, "TEAM_A", 0.95)}
    return predict_l1b(evidence, priors, geometry={"1_0_0": geometry}).posteriors["1_0_0"]


def test_on_court_from_lower_frame_or_motion():
    from app.features.l1b_semantics import TrackGeometry

    moving = _court_result(TrackGeometry(y_ratio=0.80, speed=0.02, span_s=2.0))
    assert moving.on_court.label == "on_court"
    assert moving.on_court.state is State.PROBABLE

    far_moving = _court_result(TrackGeometry(y_ratio=0.20, speed=0.30, span_s=0.4))
    assert far_moving.on_court.label == "on_court"


def test_off_court_requires_static_top_band():
    from app.features.l1b_semantics import TrackGeometry

    parked = _court_result(TrackGeometry(y_ratio=0.20, speed=0.01, span_s=3.0))
    assert parked.on_court.label == "off_court"
    assert parked.on_court.state is State.PROBABLE

    short_blip = _court_result(TrackGeometry(y_ratio=0.20, speed=0.01, span_s=0.5))
    assert short_blip.on_court.state is State.UNKNOWN


def test_on_court_stays_unknown_without_role_or_geometry():
    from app.features.l1b_semantics import TrackGeometry

    no_role = _court_result(
        TrackGeometry(y_ratio=0.80, speed=0.30, span_s=2.0),
        prior=L1aPrior("unknown_role", 0.0, "unknown", 0.0),
    )
    assert no_role.on_court.state is State.UNKNOWN

    no_geometry = _court_result(None)
    assert no_geometry.on_court.state is State.UNKNOWN
    assert no_geometry.on_court.reason == "no_footpoint_geometry"
