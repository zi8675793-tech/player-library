"""Prefer supported internal cuts; missing or contradictory sides stay pending."""

from dataclasses import replace

import pytest
from test_segment_consistency import rows

from app.features.jersey_number import JerseyNumberPrediction
from app.features.segment_consistency import ConsistencyContext, analyze_segment_consistency
from app.features.segment_trim import segment_from_rows
from app.features.split import split_track_observations
from app.features.switch_arbiter import (
    SwitchArbiter,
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
                min_side_conflict_support=min_support,
            )
        ),
    )


def test_supported_internal_colour_run_splits_without_drift_or_ocr_and_conserves_rows():
    source = rows()
    posterior = {f: (0.05, 0.95) if 3 <= f < 6 else (0.95, 0.05) for f in range(10)}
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


@pytest.mark.parametrize("kind", ["unknown", "short", "contradictory"])
def test_insufficient_or_inconsistent_sides_defer_whole_segment(kind):
    posterior = {f: (0.05, 0.95) if 3 <= f < 6 else (0.95, 0.05) for f in range(10)}
    nums = None
    if kind == "unknown":
        posterior = {f: pair for f, pair in posterior.items() if 3 <= f < 6}
        # Drift supplies proposals, but cannot invent semantic side support.
    if kind == "short":
        minimum = 4
    else:
        minimum = 2
    if kind == "contradictory":
        nums = {f: JerseyNumberPrediction(10 if f % 2 else 27, 0.99, True, {}) for f in range(10)}
    ctx = context(posteriors=posterior, numbers=nums, min_support=minimum)
    if kind == "unknown":
        ctx.drift = {f: 0.9 for f in (3, 4, 5)}
    source = rows()
    children = split_track_observations(source, [], consistency_gate=True, consistency_context=ctx)
    assert children == [source]
    assert ctx.pending_segment_ids == {"clip_6_0"}


def test_number_only_self_consistent_internal_run_can_split():
    numbers = {
        f: JerseyNumberPrediction(27 if 3 <= f < 6 else 10, 0.99, True, {}) for f in range(10)
    }
    ctx = context(numbers=numbers)
    assert len(ctx.apply(rows())) == 3
    assert not ctx.pending_segment_ids


def test_same_number_veto_and_policy_sha_cover_preference_and_support():
    posterior = {f: (0.05, 0.95) if 3 <= f < 6 else (0.95, 0.05) for f in range(10)}
    number = JerseyNumberPrediction(10, 0.99, True, {})
    ctx = context(posteriors=posterior, numbers=dict.fromkeys(range(10), number))
    assert ctx.apply(rows()) == [rows()]
    policy = SwitchPolicy()
    assert policy.prefer_consistency_split is False
    assert replace(policy, prefer_consistency_split=True).sha256() != policy.sha256()
    assert replace(policy, min_side_conflict_support=3).sha256() != policy.sha256()


def test_arbiter_recounts_raw_frames_instead_of_trusting_producer_counts():
    posterior = {f: (0.05, 0.95) if 3 <= f < 6 else (0.95, 0.05) for f in range(10)}
    result = analyze_segment_consistency(segment_from_rows(rows()), {}, team_posteriors=posterior)
    proposal = replace(result.candidates[0], left_support_frames=999, right_support_frames=999)
    candidate = split_candidate_from_consistency(
        proposal, video_id="clip", track_id=6, consistency_gate=True
    )
    assert (
        SwitchArbiter(SwitchPolicy(prefer_consistency_split=True, min_side_conflict_support=4))
        .decide(candidate)
        .outcome
        == "pending"
    )
