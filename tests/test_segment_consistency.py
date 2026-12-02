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
from app.features.switch_arbiter import (
    SwitchArbiter,
    SwitchPolicy,
    split_candidate_from_consistency,
)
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
    assert bool(result.candidates) is expected
    assert result.max_consecutive == 1


def test_two_real_consecutive_frames_trigger_below_fraction_threshold():
    result = analyze([0, 0.75, 0.75, *([0] * 17)])
    assert result.max_consecutive == 2
    assert [(c.left_frame, c.right_frame) for c in result.candidates] == [(0, 1), (2, 3)]
    assert not analyze([0, 0.7499, 0.7499, *([0] * 17)]).candidates


def test_adjacent_observations_across_a_gap_are_not_consecutive_frames():
    result = analyze([0.9, 0.9, *([0] * 18)], frames=[0, 2, *range(4, 22)])
    assert result.max_consecutive == 1
    assert not result.candidates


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
    assert result.candidates[0].support == 3
    unknown = analyze_segment_consistency(segment_from_rows(rows()), {})
    assert not unknown.candidates
    assert all(f.drift is None and f.team_distance is None for f in unknown.frames)


def test_normalizer_and_new_policy_rule():
    candidate = analyze(
        [0] * 8 + [0.9, 0.9],
        posteriors={f: ((0.95, 0.05) if f < 8 else (0.05, 0.95)) for f in range(10)},
    ).candidates[0]
    normalized = split_candidate_from_consistency(
        candidate, video_id="clip", track_id=6, consistency_gate=True
    )
    assert normalized.sources == ("consistency",)
    decision = SwitchArbiter().decide(normalized)
    assert decision.outcome == "accepted"
    assert decision.rule == "within_segment_consistency"
    strict = SwitchPolicy(min_consistency_support=3)
    assert SwitchArbiter(strict).decide(normalized).outcome != "accepted"


@pytest.mark.parametrize("reject", [False, True])
def test_split_outlet_conserves_rows_and_defers_whole_on_arbiter_refusal(reject):
    source = rows()
    context = ConsistencyContext(
        scorer=StubDriftScorer([0] * 8 + [0.9, 0.9]),
        crops={f: np.zeros((48, 24, 3), np.uint8) for f in range(10)},
        team_posteriors={f: ((0.95, 0.05) if f < 8 else (0.05, 0.95)) for f in range(10)},
        arbiter=SwitchArbiter(SwitchPolicy(min_consistency_support=3 if reject else 2)),
    )
    children = split_track_observations(
        source, [], consistency_gate=True, consistency_context=context
    )
    assert [r for child in children for r in child] == source
    assert len(children) == (1 if reject else 2)
    assert context.pending_segment_ids == ({"clip_6_0"} if reject else set())
    assert context.audits["clip_6_0"]["status"] == ("pending" if reject else "split")
    json.dumps(context.audits, allow_nan=False)


def test_single_stream_is_proposal_only_and_wholly_bad_segment_cannot_split():
    source = rows()
    context = ConsistencyContext(drift={f: 0.9 for f in range(10)})
    assert split_track_observations(
        source, [], consistency_gate=True, consistency_context=context
    ) == [source]
    assert context.pending_segment_ids == {"clip_6_0"}


def test_one_refused_boundary_cancels_all_cuts_for_that_segment():
    class RefuseSecond(SwitchArbiter):
        def decide(self, candidate):
            decision = super().decide(candidate)
            return replace(decision, outcome="rejected") if candidate.left_frame == 3 else decision

    source = rows()
    context = ConsistencyContext(
        drift={f: 0.9 if f in (2, 3) else 0 for f in range(10)},
        team_posteriors={f: ((0.05, 0.95) if f in (2, 3) else (0.95, 0.05)) for f in range(10)},
        arbiter=RefuseSecond(),
    )
    assert split_track_observations(
        source, [], consistency_gate=True, consistency_context=context
    ) == [source]
    assert context.pending_segment_ids == {"clip_6_0"}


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


def test_same_number_veto_and_disabled_branch_cannot_accept_consistency():
    from app.features.jersey_number import JerseyNumberPrediction

    number = JerseyNumberPrediction(10, 0.99, True, {10: 0.99})
    result = analyze(
        [0] * 8 + [0.9, 0.9],
        posteriors={f: ((0.95, 0.05) if f < 8 else (0.05, 0.95)) for f in range(10)},
        numbers=dict.fromkeys(range(10), number),
    )
    candidate = split_candidate_from_consistency(
        result.candidates[0], video_id="clip", track_id=6, consistency_gate=True
    )
    assert candidate.evidence["left_number"] == candidate.evidence["right_number"] == 10
    decision = SwitchArbiter().decide(candidate)
    assert decision.outcome == "pending" and "same_number=True" in decision.reason
    disabled = replace(candidate, evidence={**candidate.evidence, "consistency_gate": False})
    assert SwitchArbiter().decide(disabled).rule != "within_segment_consistency"


@pytest.mark.parametrize(
    "field,value",
    [
        ("consistency_min_conflict_frames", 3),
        ("consistency_min_conflict_fraction", 0.31),
        ("consistency_drift_threshold", 0.76),
        ("consistency_max_team_distance", 0.96),
        ("consistency_min_number_confidence", 0.81),
        ("consistency_min_dominant_support", 3),
        ("min_consistency_support", 3),
    ],
)
def test_every_consistency_threshold_is_covered_by_policy_sha(field, value):
    assert replace(SwitchPolicy(), **{field: value}).sha256() != SwitchPolicy().sha256()


def test_producer_and_arbiter_consume_versioned_thresholds():
    policy = SwitchPolicy(consistency_min_conflict_frames=3, consistency_min_conflict_fraction=0.5)
    assert not analyze([0.9, 0.9, *([0] * 18)], policy=policy).candidates
    policy = replace(policy, consistency_min_conflict_frames=2)
    result = analyze(
        [0.75, 0.75, *([0] * 18)],
        posteriors={f: ((0.05, 0.95) if f < 2 else (0.95, 0.05)) for f in range(20)},
        policy=policy,
    )
    candidate = split_candidate_from_consistency(
        result.candidates[0], video_id="clip", track_id=6, consistency_gate=True
    )
    assert SwitchArbiter(policy).decide(candidate).outcome == "accepted"
    assert (
        SwitchArbiter(replace(policy, consistency_drift_threshold=0.751)).decide(candidate).outcome
        == "pending"
    )
    assert (
        SwitchArbiter(replace(policy, consistency_max_team_distance=0.95)).decide(candidate).outcome
        == "pending"
    )


@pytest.mark.parametrize("p,conflicts", [(0.7999, False), (0.8, True)])
def test_number_confidence_boundary(p, conflicts):
    from app.features.jersey_number import JerseyNumberPrediction

    numbers = {
        f: JerseyNumberPrediction(10 if f < 8 else 27, 0.9 if f < 8 else p, True, {})
        for f in range(10)
    }
    result = analyze([0] * 10, numbers=numbers)
    assert bool(result.candidates) is conflicts


def test_exact_half_team_posterior_is_unknown_and_tied_dominance_is_neutral():
    result = analyze([0] * 10, posteriors={f: (0.5, 0.5) for f in range(10)})
    assert result.dominant_team is None and not result.candidates
    result = analyze(
        [0] * 10,
        posteriors={f: ((0.95, 0.05) if f < 5 else (0.05, 0.95)) for f in range(10)},
    )
    assert result.dominant_team is None and not result.candidates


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


def test_pending_ids_reach_real_matcher_and_prevent_assignment(tmp_path):
    from test_unified_workflow_config import ImageAppearance, ImageJersey, UnifiedPipeline

    from app.features.dual_stream import DualStreamExtractor
    from app.identity.matching import IncrementalMatcher
    from app.storage.database import connect
    from app.workflows.incremental import update_dual_stream

    context = ConsistencyContext(drift={f: 0.9 for f in range(10)})
    split_track_observations(rows(), [], consistency_gate=True, consistency_context=context)
    db_path, crop_root = tmp_path / "gallery.sqlite3", tmp_path / "crops"
    with connect(db_path) as connection:
        extractor = DualStreamExtractor(
            crop_root, appearance_extractor=ImageAppearance(), jersey_extractor=ImageJersey()
        )
        helper = UnifiedPipeline(db_path, crop_root, connection, extractor)
        seg = helper.segment("clip", track=6, number=10)
        matcher = IncrementalMatcher(transition_segments=context.pending_segment_ids)
        update_dual_stream(
            connection,
            match_id="consistency-test",
            batch_id="batch",
            request_id="request",
            expected_revision=0,
            segments=[seg],
            extractor=extractor,
            matcher=matcher,
        )
        decision = json.loads(
            connection.execute("SELECT json FROM dual_stream_decisions").fetchone()[0]
        )
        assert decision["outcome"] == "insufficient_evidence"


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1])
def test_invalid_scores_are_errors_instead_of_silent_clean_evidence(bad):
    with pytest.raises(ValueError):
        analyze([bad, 0, 0])
