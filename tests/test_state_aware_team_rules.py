"""State-aware team rules: confirmed conflicts veto, probable conflicts penalise.

The switch must be byte-identical to the legacy behaviour at ``False``; at
``True`` it consumes bridged L0 states instead of the bare label map.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from app.features.arm_config import load_arm
from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.features.run_profile import canonical_profile, profile_sha256
from app.features.switch_registry import (
    BY_NAME,
    manifest_switches,
    validate_manifest_switches,
)
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)

# ADR §4 ℓ_team PROBABLE-conflict magnitude reused by the matcher.
TEAM_CONFLICT_UNIT = 0.8

# Pinned sha of the canonical profile after state_aware_team_rules was added
# (default False). Any profile change must recompute it here.
PROFILE_SHA256 = "29c3b252526865cd7d9a52524aa445582cd907b823c6eda53131b07e8b2de389"


@dataclass(frozen=True)
class FakeTeamModel:
    collapsed: bool
    reliability: float


def _segment(video: str, track: int = 1) -> TrackletSegment:
    frames = (0, 1, 2)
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


def _unit_vector() -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    return vector


def _feature(part: TrackletSegment, *, number: int | None = None) -> DualStreamFeature:
    jersey = (
        None
        if number is None
        else JerseyNumberPrediction(number, 0.95, True, {number: 0.95}, str(number))
    )
    return DualStreamFeature(
        part.segment_id,
        jersey,
        AppearanceEmbedding(_unit_vector(), 0.95, "synthetic-reid-v1"),
    )


def _player(segment_ids: list[str], features: dict[str, DualStreamFeature]) -> PlayerProfile:
    prototypes = tuple(
        PlayerPrototype(f"proto-{sid}", "p", "generic", features[sid], 0.95, 1)
        for sid in segment_ids
    )
    return PlayerProfile("p", "p", None, prototypes, "active", 1)


def _score(
    matcher: IncrementalMatcher,
    query: DualStreamFeature,
    player: PlayerProfile,
    engine: SpatioTemporalConstraintEngine,
    teams: dict[str, str],
):
    return matcher._player_score_details(query, player, engine, teams=teams)


def test_default_switch_is_off():
    assert IncrementalMatcher().state_aware_team_rules is False


def test_disabled_switch_is_byte_equivalent_to_legacy_on_score_details():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    teams = {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"}

    legacy = _score(IncrementalMatcher(), features["vq_1_0"], player, engine, teams)
    explicit_off = _score(
        IncrementalMatcher(state_aware_team_rules=False),
        features["vq_1_0"],
        player,
        engine,
        teams,
    )
    assert legacy == explicit_off
    assert legacy[0] == math.inf and legacy[1] == "team_conflict"


def test_disabled_switch_keeps_discount_helpers_identical():
    a, b = _segment("va"), _segment("vb")
    engine = SpatioTemporalConstraintEngine(segments=[a, b])
    collapsed = FakeTeamModel(collapsed=True, reliability=0.3)
    legacy = IncrementalMatcher(team_model=collapsed)
    explicit_off = IncrementalMatcher(state_aware_team_rules=False, team_model=collapsed)
    assert legacy._jersey_discount_teams_agree(engine, a.segment_id, b.segment_id)
    assert explicit_off._jersey_discount_teams_agree(engine, a.segment_id, b.segment_id)
    assert legacy._jersey_discount_profile_team_agrees(
        engine, a.segment_id, [b.segment_id]
    ) == explicit_off._jersey_discount_profile_team_agrees(engine, a.segment_id, [b.segment_id])


def test_confirmed_team_conflict_still_vetoes():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=False, reliability=1.0),
    )
    best, reason, _ = _score(
        matcher,
        features["vq_1_0"],
        player,
        engine,
        {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"},
    )
    assert best == math.inf
    assert reason == "team_conflict"


def test_probable_team_conflict_is_a_finite_scaled_penalty():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=True, reliability=0.3),
    )
    best, reason, meta = _score(
        matcher,
        features["vq_1_0"],
        player,
        engine,
        {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"},
    )
    assert math.isfinite(best)
    assert reason is None
    assert meta["team_probable_conflict_penalty"] == TEAM_CONFLICT_UNIT * 0.3
    # The identical appearance raw distance was 0.0; the penalty is finite and non-zero.
    assert best == TEAM_CONFLICT_UNIT * 0.3


def test_probable_conflict_scales_with_reliability():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    teams = {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"}

    low = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=True, reliability=0.2),
    )
    high = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=True, reliability=0.4),
    )
    low_best, _, low_meta = _score(low, features["vq_1_0"], player, engine, teams)
    high_best, _, high_meta = _score(high, features["vq_1_0"], player, engine, teams)
    assert math.isfinite(low_best) and math.isfinite(high_best)
    assert low_meta["team_probable_conflict_penalty"] < high_meta["team_probable_conflict_penalty"]
    assert low_best < high_best


def test_same_probable_team_has_no_penalty():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=True, reliability=0.3),
    )
    best, reason, meta = _score(
        matcher,
        features["vq_1_0"],
        player,
        engine,
        {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_A"},
    )
    assert math.isfinite(best)
    assert reason is None
    assert "team_probable_conflict_penalty" not in meta


def test_missing_team_model_keeps_team_evidence_unknown_and_non_blocking():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg])
    matcher = IncrementalMatcher(state_aware_team_rules=True, team_model=None)
    best, reason, meta = _score(
        matcher,
        features["vq_1_0"],
        player,
        engine,
        {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"},
    )
    assert math.isfinite(best)
    assert reason is None
    assert "team_probable_conflict_penalty" not in meta


def test_engine_view_hides_unconfirmed_labels_but_keeps_raw_evidence():
    a, b = _segment("va"), _segment("vb")
    raw = {a.segment_id: "TEAM_A", b.segment_id: "TEAM_B"}
    legacy = IncrementalMatcher(teams=raw)
    aware = IncrementalMatcher(state_aware_team_rules=True, team_model=None, teams=raw)
    assert legacy.teams == raw
    assert aware.raw_teams == raw
    assert set(aware.teams.values()) == {"UNKNOWN"}
    legacy_engine = SpatioTemporalConstraintEngine(segments=[a, b], teams=legacy.teams)
    aware_engine = SpatioTemporalConstraintEngine(segments=[a, b], teams=aware.teams)
    assert legacy_engine.pair_relation(a.segment_id, b.segment_id) == "conflict"
    assert aware_engine.pair_relation(a.segment_id, b.segment_id) == "clear"


def test_reliable_model_keeps_engine_view_equal_to_raw():
    a, b = _segment("va"), _segment("vb")
    raw = {a.segment_id: "TEAM_A", b.segment_id: "TEAM_B"}
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=False, reliability=1.0),
        teams=raw,
    )
    assert matcher.teams == raw


def test_collapsed_engine_view_is_neutral_but_scoring_uses_raw_penalty():
    query_seg = _segment("vq")
    history_seg = _segment("vh")
    features = {"vq_1_0": _feature(query_seg), "vh_1_0": _feature(history_seg)}
    player = _player(["vh_1_0"], features)
    raw = {"vq_1_0": "TEAM_A", "vh_1_0": "TEAM_B"}
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=True, reliability=0.3),
        teams=raw,
    )
    engine = SpatioTemporalConstraintEngine(segments=[query_seg, history_seg], teams=matcher.teams)
    best, reason, meta = _score(matcher, features["vq_1_0"], player, engine, matcher.teams)
    assert math.isfinite(best)
    assert reason is None
    assert meta["team_probable_conflict_penalty"] == TEAM_CONFLICT_UNIT * 0.3


def test_register_teams_refreshes_gated_view():
    a = _segment("va")
    matcher = IncrementalMatcher(state_aware_team_rules=True, team_model=None)
    matcher.register_teams({a.segment_id: "TEAM_A"})
    assert matcher.raw_teams[a.segment_id] == "TEAM_A"
    assert matcher.teams[a.segment_id] == "UNKNOWN"


def test_collapsed_model_closes_jersey_discount():
    a, b = _segment("va"), _segment("vb")
    engine = SpatioTemporalConstraintEngine(segments=[a, b])
    collapsed = FakeTeamModel(collapsed=True, reliability=0.3)
    matcher = IncrementalMatcher(state_aware_team_rules=True, team_model=collapsed)
    assert not matcher._jersey_discount_teams_agree(engine, a.segment_id, b.segment_id)
    assert not matcher._jersey_discount_profile_team_agrees(engine, a.segment_id, [b.segment_id])


def test_missing_model_closes_jersey_discount():
    a, b = _segment("va"), _segment("vb")
    engine = SpatioTemporalConstraintEngine(segments=[a, b])
    matcher = IncrementalMatcher(state_aware_team_rules=True, team_model=None)
    assert not matcher._jersey_discount_teams_agree(engine, a.segment_id, b.segment_id)


def test_reliable_model_keeps_legacy_discount_default():
    a, b = _segment("va"), _segment("vb")
    engine = SpatioTemporalConstraintEngine(segments=[a, b])
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=FakeTeamModel(collapsed=False, reliability=1.0),
    )
    assert matcher._jersey_discount_teams_agree(engine, a.segment_id, b.segment_id)


def test_state_aware_gate_stacks_with_require_team_for_jersey_discount():
    a, b, c = _segment("va"), _segment("vb"), _segment("vc")
    reliable = FakeTeamModel(collapsed=False, reliability=1.0)
    matcher = IncrementalMatcher(
        state_aware_team_rules=True,
        team_model=reliable,
        require_team_for_jersey_discount=True,
    )
    no_team_engine = SpatioTemporalConstraintEngine(segments=[a, b, c])
    # No stable team evidence: the legacy require_team clause still vetoes.
    assert not matcher._jersey_discount_teams_agree(no_team_engine, a.segment_id, b.segment_id)
    agreeing_engine = SpatioTemporalConstraintEngine(
        segments=[a, b, c],
        teams={a.segment_id: "TEAM_A", b.segment_id: "TEAM_A", c.segment_id: "TEAM_A"},
    )
    agreeing_teams = {seg.segment_id: "TEAM_A" for seg in (a, b, c)}
    assert matcher._jersey_discount_teams_agree(
        agreeing_engine, a.segment_id, b.segment_id, agreeing_teams
    )
    assert matcher._jersey_discount_profile_team_agrees(
        agreeing_engine, a.segment_id, [b.segment_id, c.segment_id], agreeing_teams
    )


def test_full_plan_is_identical_between_default_and_explicit_off():
    query_seg = _segment("vq")
    b, c = _segment("vb"), _segment("vc")
    features = {
        "vq_1_0": _feature(query_seg),
        "vb_1_0": _feature(b),
        "vc_1_0": _feature(c),
    }
    player = _player(["vb_1_0", "vc_1_0"], features)
    teams = {"vq_1_0": "TEAM_B", "vb_1_0": "TEAM_A", "vc_1_0": "TEAM_A"}

    def run(matcher: IncrementalMatcher):
        return matcher.plan(
            [features["vq_1_0"]],
            [player],
            segments=[query_seg, b, c],
            batch_id="state-aware-equivalence",
            from_revision=1,
            teams=teams,
        )

    default_plan = run(IncrementalMatcher())
    off_plan = run(IncrementalMatcher(state_aware_team_rules=False))

    def signature(result):
        return [
            (
                item.segment_id,
                item.outcome.value,
                item.target_player_id,
                "inf" if math.isinf(item.best_distance) else item.best_distance,
                item.competitive_margin,
                item.evidence,
            )
            for item in result.decisions
        ]

    assert signature(default_plan) == signature(off_plan)
    assert default_plan.deferred_segments == off_plan.deferred_segments


def _plan_signature(result):
    return [
        (
            item.segment_id,
            item.outcome.value,
            item.target_player_id,
            "inf" if math.isinf(item.best_distance) else item.best_distance,
            item.competitive_margin,
            item.evidence,
        )
        for item in result.decisions
    ]


def test_canonical_profile_pins_the_switch_off_and_plan_is_unchanged():
    profile = canonical_profile()
    assert profile.state_aware_team_rules is False
    kwargs = profile.matcher_kwargs()
    assert kwargs["state_aware_team_rules"] is False

    query_seg = _segment("vq")
    b, c = _segment("vb"), _segment("vc")
    features = {
        "vq_1_0": _feature(query_seg),
        "vb_1_0": _feature(b),
        "vc_1_0": _feature(c),
    }
    player = _player(["vb_1_0", "vc_1_0"], features)
    teams = {"vq_1_0": "TEAM_B", "vb_1_0": "TEAM_A", "vc_1_0": "TEAM_A"}

    def run(matcher: IncrementalMatcher):
        return matcher.plan(
            [features["vq_1_0"]],
            [player],
            segments=[query_seg, b, c],
            batch_id="profile-state-aware-equivalence",
            from_revision=1,
            teams=teams,
        )

    profiled = run(IncrementalMatcher(**kwargs))
    explicit_off = run(IncrementalMatcher(**{**kwargs, "state_aware_team_rules": False}))
    assert _plan_signature(profiled) == _plan_signature(explicit_off)
    assert profiled.deferred_segments == explicit_off.deferred_segments


def test_profile_sha_is_stable_and_changes_with_the_switch():
    profile = canonical_profile()
    assert profile.sha256() == profile_sha256()
    assert profile.sha256() == PROFILE_SHA256
    assert replace(profile, state_aware_team_rules=True).sha256() != PROFILE_SHA256


def test_arm_manifests_record_the_switch_state():
    arm1 = load_arm("arm1-fixed")
    baseline = load_arm("arm-l2g-baseline")
    for script in ("run_real_batches.py", "scripts/ingest_lal_min_162.py"):
        assert arm1.flags_for(script)["--state-aware-team-rules"] is True
        assert baseline.flags_for(script)["--state-aware-team-rules"] is False

        on = manifest_switches(script, {"state_aware_team_rules": True}, {})
        assert on["state_aware_team_rules"] is True
        assert validate_manifest_switches(on, entry=script) == []

        off = manifest_switches(script, {"state_aware_team_rules": False}, {})
        assert off["state_aware_team_rules"] is False
        assert validate_manifest_switches(off, entry=script) == []


def test_registry_exposes_the_switch_for_both_entries():
    spec = BY_NAME["state_aware_team_rules"]
    assert spec.exposed is True
    assert spec.blocked_by == ""
    assert spec.default is False
    for script in ("run_real_batches.py", "scripts/ingest_lal_min_162.py"):
        entry = spec.entry_for(script)
        assert entry is not None
        assert entry.flag == "--state-aware-team-rules"
        assert entry.default is False
