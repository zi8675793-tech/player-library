"""Within-segment evidence gates: fixed boundaries, no target labels or GPU."""

import json
from dataclasses import replace

import numpy as np
import pytest

from app.features.segment_consistency import (
    ConsistencyContext,
    analyze_segment_consistency,
)
from app.features.segment_trim import segment_from_rows
from app.features.split import ChangePoint, split_track_observations
from app.features.switch_arbiter import SwitchPolicy
from app.features.track_drift import StubDriftScorer


def rows(frames=range(10)):
    return [
        dict(
            video_id="clip",
            track_id=6,
            frame_idx=f,
            timestamp_s=f / 30,
            bbox_xyxy=(0, 0, 24, 48),
            det_score=0.9,
        )
        for f in frames
    ]


def analyze(scores, *, frames=None, posteriors=None, numbers=None, policy=None):
    source = rows(range(len(scores)) if frames is None else frames)
    segment = segment_from_rows(source)
    crops = {r["frame_idx"]: np.zeros((48, 24, 3), np.uint8) for r in source}
    return analyze_segment_consistency(
        segment,
        crops,
        drift_scorer=StubDriftScorer(scores),
        team_posteriors=posteriors,
        number_readings=numbers,
        policy=policy,
    )


@pytest.mark.parametrize("count,expected", [(2, False), (3, True), (4, True)])
def test_exact_thirty_percent_inclusive_with_isolated_conflicts(count, expected):
    scores = [0.75 if i in (0, 3, 6, 9)[:count] else 0 for i in range(10)]
    result = analyze(scores)
    assert result.conflict_count == count
    assert bool(result.triggers) is expected
    assert result.max_consecutive == 1


def test_two_real_consecutive_frames_trigger_below_fraction_threshold():
    result = analyze([0, 0.75, 0.75, *([0] * 17)])
    assert result.max_consecutive == 2
    assert result.triggers == ("consecutive_frames",)
    assert not analyze([0, 0.7499, 0.7499, *([0] * 17)]).triggers


def test_adjacent_observations_across_a_gap_are_not_consecutive_frames():
    result = analyze([0.9, 0.9, *([0] * 18)], frames=[0, 2, *range(4, 22)])
    assert result.max_consecutive == 1
    assert not result.triggers


def test_triple_evidence_and_missing_neutrality():
    from app.features.jersey_number import JerseyNumberPrediction

    main = JerseyNumberPrediction(10, 0.95, True, {10: 0.95})
    other = JerseyNumberPrediction(27, 0.95, True, {27: 0.95})
    posteriors = {f: ((0.95, 0.05) if f < 8 else (0.05, 0.95)) for f in range(10)}
    result = analyze(
        [0] * 8 + [0.9, 0.9],
        posteriors=posteriors,
        numbers={f: main if f < 8 else other for f in range(10)},
    )
    frame = result.frames[-1]
    assert frame.drift == 0.9 and frame.team_distance == pytest.approx(0.95)
    assert frame.number_conflict and len(frame.reasons) == 3
    assert result.conflict_count == 2
    unknown = analyze_segment_consistency(segment_from_rows(rows()), {})
    assert not unknown.triggers
    assert all(f.drift is None and f.team_distance is None for f in unknown.frames)


@pytest.mark.parametrize("cuts", [[], [ChangePoint(2, 5, 2, 5, 0, 0, 0, 0, 0)]])
def test_conflicts_only_report_and_preserve_every_source_segment(cuts):
    source = rows()
    context = ConsistencyContext(
        drift={f: 0.9 for f in range(10)},
        team_posteriors={f: ((0.95, 0.05) if f < 8 else (0.05, 0.95)) for f in range(10)},
    )
    expected = split_track_observations(source, cuts)
    children = split_track_observations(
        source, cuts, consistency_gate=True, consistency_context=context
    )
    assert json.dumps(children) == json.dumps(expected)
    assert set(context.audits) == {segment_from_rows(child).segment_id for child in expected}
    assert all(audit["status"] == "report_only" for audit in context.audits.values())
    assert not hasattr(context, "pending_segment_ids")
    assert all("decisions" not in audit for audit in context.audits.values())
    json.dumps(context.audits, allow_nan=False)


@pytest.mark.parametrize("context", [object(), type("NoAudit", (), {"analyze": lambda *a: None})()])
def test_missing_analysis_or_audit_mount_is_an_error(context):
    with pytest.raises(ValueError, match="analyze.*audits"):
        split_track_observations(rows(), [], consistency_gate=True, consistency_context=context)


def test_analyzer_cannot_silently_drop_the_audit_mount():
    class Noop:
        audits = {}

        def analyze(self, source):
            pass

    with pytest.raises(ValueError, match="audit.*missing"):
        split_track_observations(rows(), [], consistency_gate=True, consistency_context=Noop())


def test_default_off_never_reads_context_and_is_byte_identical():
    class Explode:
        def apply(self, rows):
            raise AssertionError("disabled gate consumed evidence")

    source = rows()
    cp = ChangePoint(2, 5, 2, 5, 0, 0, 0, 0, 0)
    baseline = json.dumps(split_track_observations(source, [cp]))
    assert (
        json.dumps(split_track_observations(source, [cp], consistency_context=Explode()))
        == baseline
    )
    assert (
        json.dumps(
            split_track_observations(
                source, [cp], consistency_gate=False, consistency_context=Explode()
            )
        )
        == baseline
    )


def test_enabled_requires_explicit_context():
    with pytest.raises(ValueError, match="consistency_context"):
        split_track_observations(rows(), [], consistency_gate=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("consistency_min_conflict_frames", 3),
        ("consistency_min_conflict_fraction", 0.31),
        ("consistency_drift_threshold", 0.76),
        ("consistency_max_team_distance", 0.96),
        ("consistency_min_number_confidence", 0.81),
        ("consistency_min_dominant_support", 3),
    ],
)
def test_every_consistency_threshold_is_covered_by_policy_sha(field, value):
    assert replace(SwitchPolicy(), **{field: value}).sha256() != SwitchPolicy().sha256()


def test_report_consumes_versioned_thresholds():
    policy = SwitchPolicy(consistency_min_conflict_frames=3, consistency_min_conflict_fraction=0.5)
    assert not analyze([0.9, 0.9, *([0] * 18)], policy=policy).triggers
    assert analyze(
        [0.9, 0.9, *([0] * 18)], policy=replace(policy, consistency_min_conflict_frames=2)
    ).triggers


@pytest.mark.parametrize("p,conflicts", [(0.7999, False), (0.8, True)])
def test_number_confidence_boundary(p, conflicts):
    from app.features.jersey_number import JerseyNumberPrediction

    numbers = {
        f: JerseyNumberPrediction(10 if f < 8 else 27, 0.9 if f < 8 else p, True, {})
        for f in range(10)
    }
    result = analyze([0] * 10, numbers=numbers)
    assert bool(result.triggers) is conflicts


def test_exact_half_team_posterior_is_unknown_and_tied_dominance_is_neutral():
    result = analyze([0] * 10, posteriors={f: (0.5, 0.5) for f in range(10)})
    assert result.dominant_team is None and not result.triggers
    result = analyze(
        [0] * 10,
        posteriors={f: ((0.95, 0.05) if f < 5 else (0.05, 0.95)) for f in range(10)},
    )
    assert result.dominant_team is None and not result.triggers


def test_real_garment_extractor_path_and_rgb_framecrop_coordinates():
    from app.features.jersey_team import MatchTeamModel, TeamPrototype, extract_garment_observation
    from app.features.track_drift import FrameCrop

    rgb_a = np.full((48, 24, 3), (30, 100, 40), np.uint8)
    rgb_b = np.full((48, 24, 3), (220, 200, 30), np.uint8)
    garments = [extract_garment_observation(rgb[:, :, ::-1]) for rgb in (rgb_a, rgb_b)]
    model = MatchTeamModel(
        labels=("TEAM_A", "TEAM_B"),
        prototypes=tuple((TeamPrototype(g.vector(), 10, 1),) for g in garments),
        inter_team_distance=100,
        reliability=1,
        collapsed=False,
        reasons=(),
        sample_count=20,
        team_counts=(10, 10),
        accept_radius=20,
        min_margin=5,
    )
    crops = {}
    for f in range(10):
        full = np.zeros((60, 40, 3), np.uint8)
        full[5:53, 4:28] = rgb_a if f < 8 else rgb_b
        crops[f] = FrameCrop(full, (4, 5, 28, 53))
    result = analyze_segment_consistency(segment_from_rows(rows()), crops, team_model=model)
    assert result.conflict_count == 2 and result.frames[-1].team_distance == 1
    assert result.frames[-1].drift is None


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1])
def test_invalid_scores_are_errors_instead_of_silent_clean_evidence(bad):
    with pytest.raises(ValueError):
        analyze([bad, 0, 0])
