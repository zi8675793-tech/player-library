"""Prefer supported internal cuts; drift-only or one-sided runs never hard-cut."""

from dataclasses import asdict, replace

import pytest
from test_segment_consistency import rows

from app.features.jersey_number import JerseyNumberPrediction
from app.features.segment_consistency import (
    ConsistencyContext,
    FrameConsistency,
    analyze_segment_consistency,
)
from app.features.segment_trim import segment_from_rows
from app.features.split import split_track_observations
from app.features.switch_arbiter import (
    SwitchArbiter,
    SwitchCandidate,
    SwitchPolicy,
    split_candidate_from_consistency,
)


def context(*, min_support=2, posteriors=None, numbers=None, enabled=True):
    return ConsistencyContext(
        team_posteriors=posteriors,
        number_readings=numbers,
        arbiter=SwitchArbiter(
            SwitchPolicy(
                prefer_consistency_split=enabled,
                min_side_semantic_support=min_support,
            )
        ),
    )


def flips_at(start, stop, frames=range(10)):
    return {f: (0.05, 0.95) if start <= f < stop else (0.95, 0.05) for f in frames}


def test_supported_internal_colour_run_splits_without_drift_or_ocr_and_conserves_rows():
    source = rows()
    posterior = flips_at(3, 6)
    ctx = context(posteriors=posterior)
    children = split_track_observations(source, [], consistency_gate=True, consistency_context=ctx)
    assert [[c[0]["frame_idx"], c[-1]["frame_idx"]] for c in children] == [[0, 2], [3, 5], [6, 9]]
    assert [r for child in children for r in child] == source
    assert not ctx.pending_segment_ids
    audit = ctx.audits["clip_6_0"]
    assert audit["evidence"]["candidates"][0]["left_support_frames"] == 3
    assert audit["evidence"]["candidates"][0]["right_support_frames"] == 3
    old = context(posteriors=posterior, enabled=False)
    assert split_track_observations(source, [], consistency_gate=True, consistency_context=old) == [
        source
    ]
    assert old.pending_segment_ids == {"clip_6_0"}


@pytest.mark.parametrize("kind", ["short", "contradictory"])
def test_insufficient_or_inconsistent_semantic_sides_defer_whole_segment(kind):
    posterior = flips_at(3, 6)
    nums = None
    if kind == "short":
        minimum = 4
    else:
        minimum = 2
        nums = {f: JerseyNumberPrediction(10 if f % 2 else 27, 0.99, True, {}) for f in range(10)}
    ctx = context(posteriors=posterior, numbers=nums, min_support=minimum)
    source = rows()
    children = split_track_observations(source, [], consistency_gate=True, consistency_context=ctx)
    assert children == [source]
    assert ctx.pending_segment_ids == {"clip_6_0"}


def test_drift_only_internal_run_is_not_a_split_request():
    source = rows()
    ctx = context()
    ctx.drift = {f: 0.9 for f in (3, 4, 5)}
    children = split_track_observations(source, [], consistency_gate=True, consistency_context=ctx)
    assert children == [source]
    assert not ctx.pending_segment_ids
    audit = ctx.audits["clip_6_0"]
    assert audit["status"] == "unchanged"
    assert audit["evidence"]["candidates"] == ()
    assert audit["evidence"]["conflict_count"] == 3
    # Without the preference the same evidence still defers the whole segment.
    old = context(enabled=False)
    old.drift = {f: 0.9 for f in (3, 4, 5)}
    assert split_track_observations(source, [], consistency_gate=True, consistency_context=old) == [
        source
    ]
    assert old.pending_segment_ids == {"clip_6_0"}


def test_supported_edge_run_is_rejected_instead_of_split_or_whole_pending():
    source = rows()
    posterior = flips_at(7, 10)
    ctx = context(posteriors=posterior)
    children = split_track_observations(source, [], consistency_gate=True, consistency_context=ctx)
    assert children == [source]
    assert not ctx.pending_segment_ids
    audit = ctx.audits["clip_6_0"]
    assert audit["status"] == "unchanged"
    assert [d["outcome"] for d in audit["decisions"]] == ["rejected"]
    assert "edge_conflict_needs_trim" in audit["decisions"][0]["reason"]
    # The old default still defers the whole segment.
    old = context(posteriors=posterior, enabled=False)
    assert split_track_observations(source, [], consistency_gate=True, consistency_context=old) == [
        source
    ]
    assert old.pending_segment_ids == {"clip_6_0"}


def test_number_only_self_consistent_internal_run_can_split():
    numbers = {
        f: JerseyNumberPrediction(27 if 3 <= f < 6 else 10, 0.99, True, {}) for f in range(10)
    }
    ctx = context(numbers=numbers)
    assert len(ctx.apply(rows())) == 3
    assert not ctx.pending_segment_ids


def test_arbiter_rejects_drift_only_candidate_even_when_it_is_handed_in():
    frame = dict(
        frame_idx=3,
        drift=0.9,
        team_posterior=None,
        team_distance=None,
        number=None,
        number_confidence=None,
        number_conflict=None,
        conflict=True,
        reasons=("track_drift",),
    )
    candidate = SwitchCandidate(
        track_key=("clip", 6),
        left_frame=2,
        right_frame=3,
        kind="split",
        sources=("consistency",),
        score=1,
        evidence={
            "consistency_gate": True,
            "consistency_frames": (frame,),
            "conflict_frames": (3,),
            "consistency_boundary_usable": True,
            "left_number": None,
            "right_number": None,
        },
    )
    decision = SwitchArbiter(SwitchPolicy(prefer_consistency_split=True)).decide(candidate)
    assert decision.outcome == "rejected"
    assert "drift_only_no_semantic_support" in decision.reason


def test_one_sided_internal_semantic_run_stays_pending():
    frames = tuple(
        FrameConsistency(
            frame_idx=f,
            drift=None,
            team_posterior=None,
            team_distance=None,
            number=27 if 3 <= f < 6 else None,
            number_confidence=0.99 if 3 <= f < 6 else None,
            number_conflict=True if 3 <= f < 6 else None,
            conflict=3 <= f < 6,
            reasons=("jersey_number",) if 3 <= f < 6 else (),
        )
        for f in range(10)
    )
    candidate = SwitchCandidate(
        track_key=("clip", 6),
        left_frame=2,
        right_frame=3,
        kind="split",
        sources=("consistency",),
        score=1,
        evidence={
            "consistency_gate": True,
            "consistency_frames": tuple(asdict(f) for f in frames),
            "conflict_frames": (3, 4, 5),
            "consistency_boundary_usable": True,
            "left_number": None,
            "right_number": 27,
        },
    )
    decision = SwitchArbiter(SwitchPolicy(prefer_consistency_split=True)).decide(candidate)
    assert decision.outcome == "pending"
    assert "side_support=0/3" in decision.reason


def test_same_number_veto_and_policy_sha_cover_preference_and_support():
    posterior = flips_at(3, 6)
    number = JerseyNumberPrediction(10, 0.99, True, {})
    ctx = context(posteriors=posterior, numbers=dict.fromkeys(range(10), number))
    assert ctx.apply(rows()) == [rows()]
    policy = SwitchPolicy()
    assert policy.prefer_consistency_split is False
    assert policy.min_side_semantic_support == 2
    assert replace(policy, prefer_consistency_split=True).sha256() != policy.sha256()
    assert replace(policy, min_side_semantic_support=3).sha256() != policy.sha256()


def test_arbiter_recounts_raw_frames_instead_of_trusting_producer_counts():
    posterior = flips_at(3, 6)
    result = analyze_segment_consistency(segment_from_rows(rows()), {}, team_posteriors=posterior)
    proposal = replace(result.candidates[0], left_support_frames=999, right_support_frames=999)
    candidate = split_candidate_from_consistency(
        proposal, video_id="clip", track_id=6, consistency_gate=True
    )
    assert (
        SwitchArbiter(SwitchPolicy(prefer_consistency_split=True, min_side_semantic_support=4))
        .decide(candidate)
        .outcome
        == "pending"
    )
