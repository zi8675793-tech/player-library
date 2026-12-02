"""T2: pure Revision-R matching, hard exclusions and conservative discovery.

The T1 dataclasses are imported from their existing public module. The remaining
frozen documentation contracts are defined here, with their exact fields, because
they are not yet present in app/contracts and this task cannot modify that layer.

Call IncrementalMatcher(...).plan(features, profiles, segments=all_segments,
batch_id="batch-1", from_revision=R, pending_features=previously_deferred,
player_assignments=historical_assignments). Supply actual T1 segment metadata for
queries, pending evidence, prototypes and every historically assigned segment.
Missing history blocks that player; source/frame identity is never guessed from
an ID. No files, models, labels or database connections are opened here.

Distances are cosine distances in [0, 2]. Prototype weight and image quality are
admission gates, not multipliers that could make a weak prototype artificially
close. A matching number never bypasses appearance, margin or physical safety.
Threshold defaults are conservative configuration, not benchmark calibration.

Handoff to T3: persist the returned plan atomically against from_revision;
new profiles/prototypes belong to to_revision. CREATED_NEW keeps target_player_id
None as specified; evidence['new_player_id'] links it to plan.new_players.
Pass deferred features back explicitly on subsequent calls. Updated prototypes
are additions for existing players, subject to the configured capacity. Since T1
has no pose/view classifier, all newly proposed prototypes use 'generic'.
Validation: uv run pytest tests/test_constraints_and_matching.py;
uv run ruff check .; uv run ruff format --check .
"""

import json
import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
)
from app.features.segment_evidence import State, effective_weight
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.semantic_bridge import (
    RELIABILITY_THRESHOLD,
    TeamModelLike,
    is_neutral_team_label,
    team_scored_label,
)
from app.identity.witness import independent_witness_count

_EPS = 1e-7  # Float32 embedding precision at inclusive distance/margin boundaries.
_VIEWS = {"frontal", "dorsal_with_number", "lateral", "generic"}
_SUPPORTED_APPEARANCE_DIMS = (512, 768)
_COMPATIBLE_APPEARANCE_MAX_DISTANCE = (
    0.35  # Upper bound for compatible appearance to activate jersey number bonus.
)
_MATCHING_NUMBER_DISTANCE_FACTOR = (
    0.5  # Positive matching discount when confirmed jersey numbers agree.
)
_KNOWN_TEAMS_EXCLUDED = {"", "UNKNOWN", "NONE"}
# ADR §4 ℓ_team assigns a PROBABLE team conflict −0.8·r. Reuse that existing
# magnitude so a softened conflict is a finite penalty, never a new unit.
_TEAM_PROBABLE_CONFLICT_UNIT = 0.8


@dataclass(frozen=True)
class PlayerPrototype:
    prototype_id: str
    player_id: str
    view_type: str
    feature: DualStreamFeature
    weight: float
    created_at_revision: int


@dataclass(frozen=True)
class PlayerProfile:
    player_id: str
    display_name: str
    confirmed_jersey_number: int | None
    prototypes: tuple[PlayerPrototype, ...]
    status: str
    created_at_revision: int


class DecisionOutcome(str, Enum):  # noqa: UP042 - preserve the frozen contract exactly.
    MATCHED_EXISTING = "matched_existing"
    CREATED_NEW = "created_new_identity"
    INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True)
class IncrementalDecision:
    segment_id: str
    outcome: DecisionOutcome
    target_player_id: str | None
    best_distance: float
    competitive_margin: float
    evidence: dict[str, Any]


@dataclass(frozen=True)
class IncrementalPlan:
    batch_id: str
    from_revision: int
    to_revision: int
    decisions: tuple[IncrementalDecision, ...]
    new_players: tuple[PlayerProfile, ...]
    updated_prototypes: tuple[PlayerPrototype, ...]
    deferred_segments: tuple[str, ...]


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _revision(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("revision must be a nonnegative integer")


def _finite(value: float, name: str, low: float, high: float) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")


def _number(value: int | None) -> None:
    if value is not None and (type(value) is not int or not 0 <= value <= 99):
        raise ValueError("jersey number must be None or an integer in [0, 99]")


def _jersey(feature: DualStreamFeature) -> int | None:
    return feature.jersey.number if feature.jersey is not None else None


def _is_digit_compatible(a: int | None, b: int | None) -> bool:
    """Check if jersey numbers match.

    In basketball, single digits (0, 2, 3, 5, 7, 8, 9, etc.) are legal independent
    jersey numbers. In the absence of explicit truncation annotations, single digits
    must never be considered compatible with two-digit numbers (e.g. 2 strictly
    conflicts with 23 and 27).
    """
    if a is None or b is None:
        return True
    return a == b


def _has_conflicting_numbers(numbers: set[int]) -> bool:
    """Return True if the set of jersey numbers contains conflicting distinct players.

    Distinct jersey numbers represent distinct players and strictly conflict.
    """
    return len(numbers) > 1


def observed_numbers(
    player: PlayerProfile,
    assignments: Mapping[str, str] | None = None,
    features: Mapping[str, DualStreamFeature] | None = None,
    *,
    exclude_segment: str | None = None,
    player_to_segments: Mapping[str, Collection[str]] | None = None,
) -> set[int]:
    """Return every jersey number this profile has actually observed.

    Planning and the commit validator must share one definition: the confirmed
    number, the numbers carried by active prototypes, and the numbers of every
    segment currently assigned to the profile. Prototype capacity can hide a
    number from the gallery, but an assigned segment is still physical evidence.
    """
    numbers = {player.confirmed_jersey_number} - {None}
    for prototype in player.prototypes:
        number = _jersey(prototype.feature)
        if number is not None:
            numbers.add(number)
    if assignments and features:
        if player_to_segments is not None:
            assigned_sids = player_to_segments.get(player.player_id, ())
        else:
            assigned_sids = (s for s, p in assignments.items() if p == player.player_id)
        for segment_id in assigned_sids:
            if segment_id == exclude_segment:
                continue
            feature = features.get(segment_id)
            number = _jersey(feature) if feature is not None else None
            if number is not None:
                numbers.add(number)
    return numbers


def _has_matching_ocr(query: DualStreamFeature, target_num: int | None) -> bool:
    """Check if query has a track-confirmed jersey number matching target_num.

    Single-frame OCR noise or unconfirmed tracks must never trigger distance discounts
    or false positive identity merges. Requires a track-level confirmed number, high
    confidence (>= 0.8), and consistent votes.
    """
    if target_num is None or not query.jersey or not query.jersey.votes:
        return False
    if query.jersey.number is None or query.jersey.number != target_num:
        return False
    if query.jersey.confidence < 0.8:
        return False
    votes = query.jersey.votes
    if votes.get(target_num, 0.0) < 0.8:
        return False
    return True


def _has_blocking_stray_votes(feature: DualStreamFeature, confirmed_number: int) -> bool:
    """Return True when stray OCR votes conflict with confirmed_number without strong main dominance.

    Blocks both digit-disjoint stray votes (>= 0.7) and strong non-target full-number
    votes (>= 2.0, even when sharing a digit like '32' vs '3' or '27' vs '32') unless
    the confirmed primary number clearly dominates them.
    """
    if not (feature.jersey and feature.jersey.votes):
        return False
    target_digits = set(str(confirmed_number))
    target_vote = float(feature.jersey.votes.get(confirmed_number, 0.0))
    disjoint_votes = [
        float(v)
        for k, v in feature.jersey.votes.items()
        if float(v) >= 0.7 and str(k).isdigit() and not (set(str(k)) & target_digits)
    ]
    strong_non_target_votes: list[float] = []
    for k, v in feature.jersey.votes.items():
        fv = float(v)
        if fv < 2.0 or not str(k).isdigit():
            continue
        k_int = int(k)
        if k_int == confirmed_number:
            continue
        is_subdigit_of_target = (
            confirmed_number >= 10 and 0 <= k_int <= 9 and str(k) in str(confirmed_number)
        )
        if (
            target_vote < 0.8
            or fv >= 2.2 * target_vote
            or (not is_subdigit_of_target and fv > 1.5 * target_vote)
        ):
            strong_non_target_votes.append(fv)

    all_blocking = disjoint_votes + strong_non_target_votes
    if not all_blocking:
        return False
    num = _jersey(feature)
    if (
        num == confirmed_number
        and feature.jersey.confidence >= 0.8
        and target_vote >= 1.5 * max(all_blocking)
    ):
        return False
    return True


def _profile_role_and_team(
    player: PlayerProfile,
    assignments: Mapping[str, str] | None = None,
    engine: Any = None,
    roles: Mapping[str, str] | None = None,
    teams: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Extract (role, team) tuple for a PlayerProfile based on display name and segment evidence."""
    if "裁判" in (player.display_name or ""):
        return "referee", "UNKNOWN"
    player_sids = {p.feature.segment_id for p in player.prototypes}
    if assignments:
        player_sids |= {s for s, pid in assignments.items() if pid == player.player_id}
    all_roles = dict(getattr(engine, "roles", {}) or {})
    if roles:
        all_roles.update(roles)
    all_teams = dict(getattr(engine, "teams", {}) or {})
    if teams:
        all_teams.update(teams)

    p_roles = {str(all_roles.get(s, "")).lower() for s in player_sids if all_roles.get(s)} - {
        "",
        "unknown",
        "unknown_role",
    }
    is_referee = "referee" in p_roles and "player" not in p_roles
    role = "referee" if is_referee else "player"

    p_teams = {str(all_teams.get(s, "")).upper() for s in player_sids if all_teams.get(s)} - {
        "",
        "UNKNOWN",
        "NONE",
    }
    team = next(iter(p_teams)) if len(p_teams) == 1 else "UNKNOWN"
    return role, team


def _is_number_occupied(
    number: int,
    query_role: str,
    query_team: str,
    occupied_domains: Collection[Any],
) -> bool:
    """Check if number is occupied within the query's role and team namespace."""
    q_role = (query_role or "player").lower()
    q_team = (query_team or "UNKNOWN").upper()
    if q_role in {"", "unknown", "unknown_role"}:
        q_role = "player"
    if q_team in {"", "NONE"}:
        q_team = "UNKNOWN"

    for item in occupied_domains:
        if isinstance(item, int):
            p_role, p_team, p_num = "player", "UNKNOWN", item
        else:
            p_role, p_team, p_num = item
        if not _is_digit_compatible(number, p_num):
            continue
        # Referee and Player are distinct roles; their numbers never collide
        if q_role != p_role:
            continue
        # Within the same role (e.g. player): distinct opposing teams never collide
        if q_role == "player" and q_team != "UNKNOWN" and p_team != "UNKNOWN" and q_team != p_team:
            continue
        return True
    return False


def _validate_feature(feature: DualStreamFeature) -> None:
    if not isinstance(feature, DualStreamFeature):
        raise TypeError("Expected the documented T1 DualStreamFeature")
    _text(feature.segment_id, "segment_id")
    appearance = feature.appearance
    if not isinstance(appearance, AppearanceEmbedding):
        raise TypeError("Expected the documented T1 AppearanceEmbedding")
    vector = appearance.vector
    if (
        not isinstance(vector, np.ndarray)
        or vector.ndim != 1
        or vector.shape[0] not in _SUPPORTED_APPEARANCE_DIMS
        or vector.dtype != np.float32
        or not np.isfinite(vector).all()
        or not np.isclose(np.linalg.norm(vector.astype(np.float64)), 1, rtol=1e-4, atol=1e-5)
    ):
        raise ValueError("appearance must be a finite L2-normalized float32 (512|768,) vector")
    _finite(appearance.quality_score, "quality_score", 0, 1)
    _text(appearance.model_name, "model_name")
    prediction = feature.jersey
    if prediction is not None:
        if not isinstance(prediction, JerseyNumberPrediction):
            raise TypeError("Expected the documented T1 JerseyNumberPrediction")
        _number(prediction.number)
        _finite(prediction.confidence, "jersey confidence", 0, 1)
        if type(prediction.legible) is not bool:
            raise ValueError("jersey legible must be bool")
        if prediction.number is not None and not prediction.legible:
            raise ValueError("A predicted number must be legible")
        if not isinstance(prediction.votes, dict):
            raise ValueError("jersey votes must be a dictionary")
        for number, score in prediction.votes.items():
            _number(number)
            if number is None:
                raise ValueError("jersey vote keys must be integers")
            _finite(score, "jersey vote", 0, math.inf)
        if prediction.raw_text is not None and not isinstance(prediction.raw_text, str):
            raise ValueError("raw_text must be a string or None")


def _copy_feature(feature: DualStreamFeature) -> DualStreamFeature:
    """Own proposed prototype data without changing the caller's numpy flags."""
    vector = feature.appearance.vector.copy()
    vector.setflags(write=False)
    jersey = feature.jersey
    if jersey is not None:
        jersey = replace(jersey, votes=dict(jersey.votes))
    return replace(feature, jersey=jersey, appearance=replace(feature.appearance, vector=vector))


def _cosine(left: DualStreamFeature, right: DualStreamFeature) -> float:
    a = left.appearance.vector
    b = right.appearance.vector
    if a.shape != b.shape:
        raise ValueError(f"Appearance vector dimension mismatch: {a.shape} vs {b.shape}")
    sim = float(np.dot(a, b))
    return max(0.0, min(2.0, 1.0 - sim))


def _stable_id(kind: str, *parts: Any) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps(["basketball-t2", kind, *parts])))


def select_canonical_prototypes(
    player: PlayerProfile,
    assigned_sids: Sequence[str],
    features: Mapping[str, DualStreamFeature],
    *,
    max_prototypes: int,
    min_quality: float,
    min_prototype_weight: float,
    transition_segments: Collection[str],
    segments_by_id: Mapping[str, TrackletSegment],
    all_roles: Mapping[str, str],
    all_teams: Mapping[str, str],
    assignments: Mapping[str, str],
    player_to_segments: Mapping[str, Collection[str]],
    prototype_factory: Any,
    revision: int,
    existing_proto_map: Mapping[tuple[str, str], PlayerPrototype] | None = None,
) -> tuple[PlayerPrototype, ...]:
    """Select clean, diverse canonical prototypes prioritizing confirmed jersey OCR anchors."""
    if not assigned_sids:
        return ()
    pid = player.player_id
    transitions = set(transition_segments)
    min_q = max(min_quality, min_prototype_weight)

    p_teams: set[str] = set()
    if all_teams:
        p_teams = {
            str(all_teams.get(p.feature.segment_id, "")).upper()
            for p in player.prototypes
            if all_teams.get(p.feature.segment_id)
        } - {"", "UNKNOWN", "NONE"}
        if not p_teams:
            p_teams = {
                str(all_teams.get(sid, "")).upper() for sid in assigned_sids if all_teams.get(sid)
            } - {"", "UNKNOWN", "NONE"}

    p_is_ref = "裁判" in player.display_name or any(
        str(all_roles.get(p.feature.segment_id, "")).lower() == "referee" for p in player.prototypes
    )
    if not p_is_ref and all_roles and not player.prototypes:
        role_vals = {
            str(all_roles.get(sid, "")).lower() for sid in assigned_sids if all_roles.get(sid)
        } - {"", "unknown", "unknown_role"}
        p_is_ref = role_vals == {"referee"}

    def is_clean_canonical(sid: str) -> bool:
        if sid in transitions:
            return False
        f = features.get(sid)
        if f is None or f.appearance.quality_score <= 0 or f.appearance.quality_score < min_q:
            return False
        num = _jersey(f)
        if player.confirmed_jersey_number is not None:
            if num is not None and num != player.confirmed_jersey_number:
                return False
            if _has_blocking_stray_votes(f, player.confirmed_jersey_number):
                return False
        elif num is not None:
            known = observed_numbers(
                player,
                assignments,
                features,
                exclude_segment=sid,
                player_to_segments=player_to_segments,
            )
            if known and num not in known:
                return False
        seg = segments_by_id.get(sid)
        if seg is not None:
            obs = seg.observation_count or len(seg.observations or ())
            if obs == 0 and seg.start_frame is not None and seg.end_frame is not None:
                obs = seg.end_frame - seg.start_frame + 1
            has_conf = num is not None or (
                f.jersey is not None and f.jersey.number is not None and f.jersey.confidence >= 0.8
            )
            if obs < 2 and not has_conf:
                return False
            duration = (
                (seg.end_time_s - seg.start_time_s)
                if (seg.start_time_s is not None and seg.end_time_s is not None)
                else 0.0
            )
            if duration > 0 and duration < 0.05 and not has_conf:
                return False
        if all_roles:
            sid_role = str(all_roles.get(sid, "")).lower()
            if sid_role in {"unknown", "unknown_role"}:
                return False
            if p_is_ref and sid_role == "player":
                return False
            if not p_is_ref and sid_role == "referee":
                return False
        if all_teams and not p_is_ref:
            sid_team = str(all_teams.get(sid, "")).upper()
            if sid_team in {"UNKNOWN", "NONE"}:
                return False
            if p_teams and sid_team and any(t != sid_team for t in p_teams):
                return False
        return True

    def canon_rank(sid: str) -> tuple[Any, ...]:
        f = features[sid]
        num = _jersey(f)
        has_num = (
            1
            if (
                player.confirmed_jersey_number is not None
                and num == player.confirmed_jersey_number
                and f.jersey is not None
                and f.jersey.confidence >= 0.8
            )
            else (1 if num is not None else 0)
        )
        seg = segments_by_id.get(sid)
        obs_cnt = (seg.observation_count or len(seg.observations or ())) if seg is not None else 0
        return (-has_num, -obs_cnt, -f.appearance.quality_score, sid)

    clean_assigned = [sid for sid in assigned_sids if is_clean_canonical(sid)]
    ranked = sorted(clean_assigned, key=canon_rank)
    confirmed_ranked = [
        s
        for s in ranked
        if (
            player.confirmed_jersey_number is not None
            and _jersey(features[s]) == player.confirmed_jersey_number
            and features[s].jersey is not None
            and features[s].jersey.confidence >= 0.8
        )
        or (_jersey(features[s]) is not None)
    ]
    confirmed_set = set(confirmed_ranked)
    other_ranked = [s for s in ranked if s not in confirmed_set]

    chosen: list[str] = []
    used_videos: set[str] = set()
    reserve_non_ocr = (
        min(3, max(1, max_prototypes // 4))
        if len(other_ranked) >= 3
        else min(len(other_ranked), max(1, max_prototypes // 4))
    )
    ocr_slot_cap = max(4, max_prototypes - reserve_non_ocr) if other_ranked else max_prototypes
    for sid in confirmed_ranked:
        seg = segments_by_id.get(sid)
        v = seg.video_id if seg is not None else sid.split("_")[0]
        if v not in used_videos and len(chosen) < ocr_slot_cap:
            chosen.append(sid)
            used_videos.add(v)
    for sid in confirmed_ranked:
        if sid not in chosen and len(chosen) < ocr_slot_cap:
            chosen.append(sid)
    for sid in other_ranked:
        seg = segments_by_id.get(sid)
        v = seg.video_id if seg is not None else sid.split("_")[0]
        if v not in used_videos and len(chosen) < max_prototypes:
            chosen.append(sid)
            used_videos.add(v)
    for sid in other_ranked:
        if sid not in chosen and len(chosen) < max_prototypes:
            chosen.append(sid)
    for sid in confirmed_ranked:
        if sid not in chosen and len(chosen) < max_prototypes:
            chosen.append(sid)

    if not chosen:
        fallback = [
            sid
            for sid in assigned_sids
            if sid not in transitions
            and (feat := features.get(sid)) is not None
            and feat.appearance.quality_score > 0
            and (
                player.confirmed_jersey_number is None
                or _jersey(feat) in (None, player.confirmed_jersey_number)
            )
        ]
        if fallback:
            chosen = [sorted(fallback, key=canon_rank)[0]]

    proto_map = existing_proto_map or {}
    protos = tuple(
        proto_map[(pid, sid)]
        if (pid, sid) in proto_map
        else prototype_factory(pid, features[sid], revision)
        for sid in chosen
    )
    if not protos and player.prototypes:
        protos = tuple(p for p in player.prototypes if p.feature.segment_id not in transitions)
    return protos


class IncrementalMatcher:
    """Plan once against a fixed gallery; never admit a new ID mid-batch.

    Pending proximity components must also satisfy all-pairs compatibility. An
    ambiguous bridge is deferred as a whole rather than arbitrarily attaching it
    to either side. Independent witnesses mean distinct video_id values.
    """

    def __init__(
        self,
        *,
        distance_threshold: float = 0.25,
        competitive_margin: float = 0.04,
        min_quality: float = 0.5,
        min_prototype_weight: float = 0.1,
        max_prototypes: int = 6,
        high_confidence_distance: float = 0.18,
        high_confidence_margin: float = 0.010,
        transition_segments: Collection[str] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        require_dual_witness: bool = False,
        witness_min_gap_s: float = 3.0,
        min_track_a_videos: int | None = None,
        jersey_discount_raw_cap: float = _COMPATIBLE_APPEARANCE_MAX_DISTANCE,
        require_team_for_jersey_discount: bool = False,
        low_luminance_teams: Collection[str] | None = None,
        soft_jersey_veto: bool = False,
        state_aware_team_rules: bool = False,
        team_model: TeamModelLike | None = None,
        include_block_reasons: bool = False,
    ) -> None:
        _finite(distance_threshold, "distance_threshold", 0, 2)
        _finite(competitive_margin, "competitive_margin", 0.04, 2)
        _finite(min_quality, "min_quality", 0, 1)
        _finite(min_prototype_weight, "min_prototype_weight", 0, 1)
        if type(max_prototypes) is not int or max_prototypes < 2:
            raise ValueError("max_prototypes must be an integer >= 2")
        _finite(high_confidence_distance, "high_confidence_distance", 0, 2)
        _finite(high_confidence_margin, "high_confidence_margin", 0, 2)
        _finite(jersey_discount_raw_cap, "jersey_discount_raw_cap", 0, 2)
        _finite(witness_min_gap_s, "witness_min_gap_s", 0, 3600)
        self.distance_threshold = float(distance_threshold)
        self.competitive_margin = float(competitive_margin)
        self.min_quality = float(min_quality)
        self.min_prototype_weight = float(min_prototype_weight)
        self.max_prototypes = max_prototypes
        self.high_confidence_distance = float(high_confidence_distance)
        self.high_confidence_margin = float(high_confidence_margin)
        self.transition_segments: set[str] = set(transition_segments or ())
        self.roles: dict[str, str] = dict(roles or {})
        self.raw_teams: dict[str, str] = dict(teams or {})
        self.require_dual_witness: bool = bool(require_dual_witness)
        self.witness_min_gap_s: float = float(witness_min_gap_s)
        self.min_track_a_videos: int | None = min_track_a_videos
        self.jersey_discount_raw_cap: float = float(jersey_discount_raw_cap)
        self.require_team_for_jersey_discount: bool = bool(require_team_for_jersey_discount)
        self.soft_jersey_veto: bool = bool(soft_jersey_veto)
        self.state_aware_team_rules: bool = bool(state_aware_team_rules)
        self.team_model: TeamModelLike | None = team_model
        self.include_block_reasons = bool(include_block_reasons)
        self.teams: dict[str, str] = self._state_aware_team_view(self.raw_teams)
        # None keeps the legacy club-specific default; a set (even empty) comes
        # from the learned per-match model and replaces every fixed team name.
        self.low_luminance_teams: set[str] | None = (
            None
            if low_luminance_teams is None
            else {str(team).upper() for team in low_luminance_teams}
        )

    def _state_aware_team_view(self, teams: Mapping[str, str]) -> dict[str, str]:
        """Bare labels stay hard evidence only when the team model confirms them.

        The constraint engine and the post-reconcile validator both consume a plain
        ``teams`` mapping and turn distinct non-neutral labels into hard edges.
        Under state-aware rules a collapsed/low-reliability/absent model cannot
        vouch for a label, so those entries are exposed as UNKNOWN (no edge);
        the state-aware scoring branch still reads ``raw_teams`` to apply the
        finite PROBABLE penalty.
        """
        if not getattr(self, "state_aware_team_rules", False):
            return dict(teams)
        confirmed = {
            str(sid): str(label)
            for sid, label in teams.items()
            if team_scored_label(label, self.team_model).state is State.CONFIRMED
        }
        return {str(sid): confirmed.get(str(sid), "UNKNOWN") for sid in teams}

    def _state_aware_team_evidence(self, teams: Mapping[str, str] | None) -> dict[str, str]:
        """Raw labels for scoring, plus any non-neutral per-call override.

        Engine-facing callers pass the gated view (unconfirmed labels already
        rewritten to UNKNOWN), so neutral entries cannot erase raw evidence here.
        """
        active = dict(self.raw_teams)
        for sid, label in (teams or {}).items():
            if not is_neutral_team_label(label):
                active[str(sid)] = str(label)
        return active

    def _stable_team(
        self, engine: SpatioTemporalConstraintEngine, sid: str, teams: Mapping[str, str]
    ) -> str | None:
        """Return a team label only when it is known and observed at two or more time points."""
        team = str(teams.get(sid, "")).upper()
        if team in _KNOWN_TEAMS_EXCLUDED:
            return None
        segment = engine.segments_by_id.get(sid)
        if segment is None or len({obs.frame_idx for obs in segment.observations}) < 2:
            return None
        return team

    def _state_aware_team_discount_allowed(self) -> bool:
        """Whether team agreement may still act as agreement in this match.

        A collapsed or low-reliability team model cannot vouch for same-team
        agreement, so the jersey-number discount is off for that match. Without
        any model information the agreement is unknown, hence also off.
        """
        if not self.state_aware_team_rules:
            return True
        if self.team_model is None:
            return False
        return not bool(self.team_model.collapsed) and (
            float(self.team_model.reliability) >= RELIABILITY_THRESHOLD
        )

    def _jersey_discount_teams_agree(
        self,
        engine: SpatioTemporalConstraintEngine,
        left_sid: str,
        right_sid: str,
        teams: Mapping[str, str] | None = None,
    ) -> bool:
        """Require independent, time-stable, agreeing team evidence before the number discount."""
        if not self._state_aware_team_discount_allowed():
            return False
        if not self.require_team_for_jersey_discount:
            return True
        active = (
            self._state_aware_team_evidence(teams)
            if self.state_aware_team_rules
            else (teams if teams is not None else self.teams)
        )
        left_team = self._stable_team(engine, left_sid, active)
        right_team = self._stable_team(engine, right_sid, active)
        return left_team is not None and left_team == right_team

    def _jersey_discount_profile_team_agrees(
        self,
        engine: SpatioTemporalConstraintEngine,
        query_sid: str,
        profile_sids: Collection[str],
        teams: Mapping[str, str] | None = None,
    ) -> bool:
        """Require the query and at least two profile segments to share one stable team."""
        if not self._state_aware_team_discount_allowed():
            return False
        if not self.require_team_for_jersey_discount:
            return True
        active = (
            self._state_aware_team_evidence(teams)
            if self.state_aware_team_rules
            else (teams if teams is not None else self.teams)
        )
        query_team = self._stable_team(engine, query_sid, active)
        if query_team is None:
            return False
        agreed = [
            sid
            for sid in profile_sids
            if sid != query_sid and self._stable_team(engine, sid, active) == query_team
        ]
        return len(agreed) >= 2

    def register_transition_segments(self, segment_ids: Iterable[str]) -> None:
        """Register segments marked as transition zones to isolate them from the active gallery."""
        self.transition_segments.update(segment_ids)

    def register_roles_and_teams(
        self,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
    ) -> None:
        """Register segment-level roles and teams for hard Cannot-Link enforcement."""
        if roles:
            self.roles.update(roles)
        if teams:
            self._register_state_teams(teams)

    def register_roles(self, roles: Mapping[str, str]) -> None:
        """Register segment-level roles."""
        self.roles.update(roles)

    def register_teams(self, teams: Mapping[str, str]) -> None:
        """Register segment-level teams."""
        self._register_state_teams(teams)

    def _register_state_teams(self, teams: Mapping[str, str]) -> None:
        self.raw_teams.update(teams)
        self.teams = self._state_aware_team_view(self.raw_teams)

    def _profiles(self, players: Sequence[PlayerProfile], revision: int) -> list[PlayerProfile]:
        result = []
        player_ids: set[str] = set()
        prototype_ids: set[str] = set()
        for player in players:
            if not isinstance(player, PlayerProfile):
                raise TypeError("Expected PlayerProfile")
            _text(player.player_id, "player_id")
            if player.player_id in player_ids:
                raise ValueError("Duplicate player_id")
            player_ids.add(player.player_id)
            if player.status not in {"active", "merged", "archived"}:
                raise ValueError("Unknown player status")
            _revision(player.created_at_revision)
            if player.created_at_revision > revision:
                raise ValueError("Player is newer than the Revision R snapshot")
            _text(player.display_name, "display_name")
            _number(player.confirmed_jersey_number)
            if not isinstance(player.prototypes, tuple):
                raise ValueError("prototypes must be a tuple")
            numbers = {player.confirmed_jersey_number} - {None}
            for prototype in player.prototypes:
                if not isinstance(prototype, PlayerPrototype):
                    raise TypeError("Expected PlayerPrototype")
                _text(prototype.prototype_id, "prototype_id")
                if prototype.prototype_id in prototype_ids:
                    raise ValueError("Duplicate prototype_id")
                prototype_ids.add(prototype.prototype_id)
                if prototype.player_id != player.player_id or prototype.view_type not in _VIEWS:
                    raise ValueError("Invalid prototype owner or view_type")
                _revision(prototype.created_at_revision)
                if not player.created_at_revision <= prototype.created_at_revision <= revision:
                    raise ValueError("Prototype is outside the Revision R snapshot")
                _finite(prototype.weight, "prototype weight", 0, 1)
                _validate_feature(prototype.feature)
                if _jersey(prototype.feature) is not None:
                    numbers.add(_jersey(prototype.feature))
            if _has_conflicting_numbers(numbers):
                raise ValueError("Conflicting jersey numbers within one PlayerProfile")
            if player.status == "active":
                result.append(player)
        return sorted(result, key=lambda player: player.player_id)

    def _pair_distance(
        self,
        left: DualStreamFeature,
        right: DualStreamFeature,
        engine: SpatioTemporalConstraintEngine,
    ) -> float:
        a, b = _jersey(left), _jersey(right)
        if (
            left.appearance.model_name != right.appearance.model_name
            or left.appearance.vector.shape != right.appearance.vector.shape
            or min(left.appearance.quality_score, right.appearance.quality_score) < self.min_quality
            or engine.pair_relation(left.segment_id, right.segment_id) != "clear"
            or (a is not None and b is not None and a != b)
        ):
            return math.inf
        raw_dist = _cosine(left, right)
        if (
            a is not None
            and b is not None
            and a == b
            and left.jersey is not None
            and left.jersey.confidence >= 0.8
            and right.jersey is not None
            and right.jersey.confidence >= 0.8
            and raw_dist <= self.jersey_discount_raw_cap
            and self._jersey_discount_teams_agree(engine, left.segment_id, right.segment_id)
        ):
            return raw_dist * _MATCHING_NUMBER_DISTANCE_FACTOR
        return raw_dist

    def _is_confirmed_ocr_anchor(
        self,
        feature: DualStreamFeature,
        confirmed_number: int | None,
    ) -> bool:
        if confirmed_number is None:
            return False
        num = _jersey(feature)
        if num == confirmed_number:
            return True
        return bool(
            feature.jersey is not None
            and feature.jersey.number == confirmed_number
            and feature.jersey.confidence >= 0.8
            and feature.jersey.votes.get(feature.jersey.number, 0.0) >= 0.8
        )

    def _build_exemplar_bank(
        self,
        profiles: Sequence[PlayerProfile],
        engine: SpatioTemporalConstraintEngine,
        features: Mapping[str, DualStreamFeature] | None,
        all_transitions: Collection[str],
        all_roles: Mapping[str, str],
        all_teams: Mapping[str, str],
        assignments: Mapping[str, str],
        *,
        unit_vecs: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Build per-player clean exemplar bank combining prototypes with clean assigned segments."""
        min_extra_q = max(self.min_quality, 0.55)
        player_to_segs = getattr(engine, "player_to_segments", None)
        bank: dict[str, dict[str, Any]] = {}
        for player in profiles:
            pid = player.player_id
            items: list[tuple[DualStreamFeature, str, bool]] = []
            seen_sids: set[str] = set()

            for proto in player.prototypes:
                if proto.weight <= 0 or proto.weight < self.min_prototype_weight:
                    continue
                psid = proto.feature.segment_id
                seen_sids.add(psid)
                pseg = engine.segments_by_id.get(psid)
                pvid = (
                    pseg.video_id
                    if pseg is not None
                    else (psid.split("_")[0] if "_" in psid else "")
                )
                items.append(
                    (
                        proto.feature,
                        pvid,
                        self._is_confirmed_ocr_anchor(proto.feature, player.confirmed_jersey_number)
                        or (
                            player.confirmed_jersey_number is None
                            and _jersey(proto.feature) is not None
                        ),
                    )
                )

            anchor_vids = {vid for _, vid, is_anc in items if is_anc and vid}
            p_role, p_team = (
                _profile_role_and_team(player, assignments, engine, all_roles, all_teams)
                if (all_roles or all_teams)
                else ("player", "UNKNOWN")
            )
            if features is not None:
                assigned_sids = (
                    sorted(player_to_segs.get(pid, ()))
                    if player_to_segs is not None
                    else sorted(s for s, owner in assignments.items() if owner == pid)
                )
                extra_candidates: list[tuple[DualStreamFeature, str, bool, int]] = []
                for sid in assigned_sids:
                    if sid in seen_sids or sid in all_transitions:
                        continue
                    f = features.get(sid)
                    if f is None or f.appearance.quality_score < min_extra_q:
                        continue
                    seg = engine.segments_by_id.get(sid)
                    if seg is None:
                        continue
                    obs_cnt = seg.observation_count or len(seg.observations or ())
                    if obs_cnt == 0 and seg.start_frame is not None and seg.end_frame is not None:
                        obs_cnt = seg.end_frame - seg.start_frame + 1
                    has_conf = _jersey(f) is not None or (
                        f.jersey is not None
                        and f.jersey.number is not None
                        and f.jersey.confidence >= 0.8
                    )
                    if obs_cnt < 2 and not has_conf:
                        continue
                    duration = (
                        (seg.end_time_s - seg.start_time_s)
                        if (seg.start_time_s is not None and seg.end_time_s is not None)
                        else 0.0
                    )
                    if duration > 0 and duration < 0.05 and not has_conf:
                        continue
                    if all_roles:
                        srole = str(all_roles.get(sid, "")).lower()
                        if srole in {"unknown", "unknown_role"}:
                            continue
                        if (p_role == "referee" and srole == "player") or (
                            p_role == "player" and srole == "referee"
                        ):
                            continue
                    if all_teams and p_role != "referee":
                        steam = str(all_teams.get(sid, "")).upper()
                        if steam in {"UNKNOWN", "NONE"}:
                            continue
                        if p_team not in {"", "UNKNOWN", "NONE"} and steam and steam != p_team:
                            continue
                    num = _jersey(f)
                    if player.confirmed_jersey_number is not None:
                        if num is not None and num != player.confirmed_jersey_number:
                            continue
                        if _has_blocking_stray_votes(f, player.confirmed_jersey_number):
                            continue
                        is_anc = self._is_confirmed_ocr_anchor(f, player.confirmed_jersey_number)
                    else:
                        is_anc = num is not None
                    vid = seg.video_id
                    if is_anc and vid:
                        anchor_vids.add(vid)
                    extra_candidates.append((f, vid, is_anc, obs_cnt))

                anchor_count = len(anchor_vids)
                for f, vid, is_anc, obs_cnt in extra_candidates:
                    if player.confirmed_jersey_number is not None:
                        if is_anc or (
                            anchor_count >= 4
                            and obs_cnt >= 10
                            and f.appearance.quality_score >= 0.72
                        ):
                            items.append((f, vid, is_anc))
                    elif obs_cnt >= 10 and f.appearance.quality_score >= 0.65:
                        items.append((f, vid, is_anc))

            # Precompute L2-normalized embedding matrix & metadata for O(1) per-query scoring.
            vecs: list[np.ndarray] = []
            vec_dim: int | None = None
            can_stack = bool(items)
            for feat, _, _ in items:
                uvec = unit_vecs.get(feat.segment_id) if unit_vecs is not None else None
                if uvec is None:
                    arr = np.asarray(feat.appearance.vector, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    uvec = arr / norm if norm > 0 else arr
                if vec_dim is None:
                    vec_dim = int(uvec.shape[0])
                elif int(uvec.shape[0]) != vec_dim:
                    can_stack = False
                    break
                vecs.append(uvec)
            unit_matrix = np.stack(vecs) if (can_stack and vecs) else None

            if player_to_segs is not None:
                history_set = set(player_to_segs.get(pid, ()))
            else:
                history_set = {s for s, p in assignments.items() if p == pid}
            history_set.update(proto.feature.segment_id for proto in player.prototypes)
            history_sids = frozenset(history_set)
            history_all_known = history_sids <= engine.segments_by_id.keys()

            p_roles = {str(all_roles.get(s, "")).lower() for s in history_sids if all_roles.get(s)}
            if "裁判" in player.display_name:
                p_roles.add("referee")
            p_teams = {
                str(all_teams.get(s, "")).upper() for s in history_sids if all_teams.get(s)
            } - {"", "UNKNOWN", "NONE"}
            known_nums = frozenset(
                observed_numbers(
                    player,
                    assignments,
                    features,
                    player_to_segments=player_to_segs,
                )
            )
            item_sids = tuple(feat.segment_id for feat, _, _ in items)
            item_vids = tuple(f_vid for _, f_vid, _ in items)
            item_nums = tuple(_jersey(feat) for feat, _, _ in items)
            item_models = tuple(feat.appearance.model_name for feat, _, _ in items)
            item_qualities = tuple(feat.appearance.quality_score for feat, _, _ in items)

            bank[pid] = {
                "items": items,
                "unit_matrix": unit_matrix,
                "ocr_anchor_vids": anchor_vids,
                "p_team": p_team,
                "p_role": p_role,
                "history_sids": history_sids,
                "history_all_known": history_all_known,
                "player_roles": frozenset(p_roles),
                "player_teams": frozenset(p_teams),
                "known_numbers": known_nums,
                "item_sids": item_sids,
                "item_vids": item_vids,
                "item_nums": item_nums,
                "item_models": item_models,
                "item_qualities": item_qualities,
            }
        return bank

    def _pair_relation_fast(
        self,
        sid_a: str,
        sid_b: str,
        engine: SpatioTemporalConstraintEngine,
        *,
        edge_set: Collection[Any] | None = None,
    ) -> str:
        if (
            getattr(engine, "_dual_stream_mode", False)
            and edge_set is not None
            and sid_a in engine.segments_by_id
            and sid_b in engine.segments_by_id
            and sid_a != sid_b
        ):
            seg_a = engine.segments_by_id[sid_a]
            seg_b = engine.segments_by_id[sid_b]
            if seg_a.video_id != seg_b.video_id:
                pair = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
                if pair not in edge_set:
                    if engine.roles:
                        ra = str(engine.roles.get(sid_a, "")).lower()
                        rb = str(engine.roles.get(sid_b, "")).lower()
                        if (ra == "referee" and rb == "player") or (
                            ra == "player" and rb == "referee"
                        ):
                            return "conflict"
                    if engine.teams:
                        ta = str(engine.teams.get(sid_a, "")).upper()
                        tb = str(engine.teams.get(sid_b, "")).upper()
                        if (
                            ta
                            and tb
                            and ta not in {"UNKNOWN", "NONE"}
                            and tb not in {"UNKNOWN", "NONE"}
                            and ta != tb
                        ):
                            return "conflict"
                    return "clear"
        return engine.pair_relation(sid_a, sid_b)

    def _player_score(
        self,
        query: DualStreamFeature,
        player: PlayerProfile,
        engine: SpatioTemporalConstraintEngine,
        features: Mapping[str, DualStreamFeature] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        *,
        bank_entry: Mapping[str, Any] | None = None,
        edge_set: Collection[Any] | None = None,
        edge_neighbors: Mapping[str, set[str]] | None = None,
        unit_vecs: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[float, str | None]:
        best, reason, _ = self._player_score_details(
            query,
            player,
            engine,
            features,
            roles=roles,
            teams=teams,
            bank_entry=bank_entry,
            edge_set=edge_set,
            edge_neighbors=edge_neighbors,
            unit_vecs=unit_vecs,
        )
        return best, reason

    def _player_score_details(
        self,
        query: DualStreamFeature,
        player: PlayerProfile,
        engine: SpatioTemporalConstraintEngine,
        features: Mapping[str, DualStreamFeature] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        *,
        bank_entry: Mapping[str, Any] | None = None,
        edge_set: Collection[Any] | None = None,
        edge_neighbors: Mapping[str, set[str]] | None = None,
        unit_vecs: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[float, str | None, dict[str, Any]]:
        empty_meta: dict[str, Any] = {"top2_mean": math.inf, "clean_vid_count": 0}
        q_sid = query.segment_id
        q_seg = engine.segments_by_id.get(q_sid)
        q_vid = q_seg.video_id if q_seg is not None else ""

        if (
            bank_entry is not None
            and edge_neighbors is not None
            and getattr(engine, "_dual_stream_mode", False)
            and bank_entry["history_all_known"]
            and q_seg is not None
        ):
            history = bank_entry["history_sids"]
            q_edges = edge_neighbors.get(q_sid)
            if q_edges and not q_edges.isdisjoint(history):
                if q_sid in history:
                    if any(s != q_sid for s in q_edges & history):
                        return math.inf, "cannot_link", empty_meta
                else:
                    return math.inf, "cannot_link", empty_meta
            player_roles = bank_entry["player_roles"]
            player_teams = bank_entry["player_teams"]
        else:
            if hasattr(engine, "player_to_segments"):
                history = set(engine.player_to_segments.get(player.player_id, ()))
            else:
                history = {
                    sid for sid, pid in engine.player_assignments.items() if pid == player.player_id
                }
            history.update(proto.feature.segment_id for proto in player.prototypes)
            q_edges = edge_neighbors.get(q_sid) if edge_neighbors is not None else None
            if edge_set is not None and getattr(engine, "_dual_stream_mode", False):
                for sid in history:
                    if sid == q_sid:
                        continue
                    s_seg = engine.segments_by_id.get(sid)
                    if q_seg is not None and s_seg is not None and s_seg.video_id != q_vid:
                        if q_edges is not None:
                            if sid in q_edges:
                                return math.inf, "cannot_link", empty_meta
                        else:
                            pair = (q_sid, sid) if q_sid < sid else (sid, q_sid)
                            if pair in edge_set:
                                return math.inf, "cannot_link", empty_meta
                    else:
                        rel = engine.pair_relation(q_sid, sid)
                        if rel == "conflict":
                            return math.inf, "cannot_link", empty_meta
                        if rel == "unresolved":
                            return math.inf, "missing_history", empty_meta
            else:
                relations = [
                    engine.pair_relation(q_sid, sid) for sid in sorted(history) if sid != q_sid
                ]
                if "conflict" in relations:
                    return math.inf, "cannot_link", empty_meta
                if "unresolved" in relations:
                    return math.inf, "missing_history", empty_meta
            player_roles = None
            player_teams = None

        # Explicit role hard cannot-link: referee vs player is an absolute physical impossibility (+inf)
        if self.roles or roles or "裁判" in player.display_name:
            active_roles = roles if roles is not None else self.roles
            q_role = str(active_roles.get(q_sid, "")).lower()
            if player_roles is None:
                p_roles = {
                    str(active_roles.get(sid, "")).lower()
                    for sid in history
                    if active_roles.get(sid)
                }
                if "裁判" in player.display_name:
                    p_roles.add("referee")
            else:
                p_roles = player_roles
            if (q_role == "referee" and "player" in p_roles) or (
                q_role == "player" and "referee" in p_roles
            ):
                return math.inf, "role_conflict", empty_meta
            # A referees-only profile may not absorb an unconfirmed segment:
            # unknown_role (or a player read) is not referee evidence.
            if "裁判" in player.display_name and q_sid in active_roles and q_role != "referee":
                return math.inf, "role_conflict", empty_meta

        # Explicit team hard cannot-link: distinct high-confidence relative team assignments (TEAM_A vs TEAM_B)
        team_probable_penalty = 0.0
        if self.teams or teams:
            active_teams = (
                self._state_aware_team_evidence(teams)
                if self.state_aware_team_rules
                else (teams if teams is not None else self.teams)
            )
            if self.state_aware_team_rules:
                q_state = team_scored_label(active_teams.get(q_sid, ""), self.team_model)
                p_team_labels = {
                    str(active_teams.get(sid, "")).upper()
                    for sid in history
                    if active_teams.get(sid)
                }
                p_team_labels = {
                    label for label in p_team_labels if not is_neutral_team_label(label)
                }
                hard_team_conflict = False
                for label in p_team_labels:
                    p_state = team_scored_label(label, self.team_model)
                    if p_state.state is State.UNKNOWN or p_state.label == q_state.label:
                        continue
                    if q_state.state is State.CONFIRMED and p_state.state is State.CONFIRMED:
                        hard_team_conflict = True
                        break
                    team_probable_penalty = max(
                        team_probable_penalty,
                        _TEAM_PROBABLE_CONFLICT_UNIT
                        * min(effective_weight(q_state), effective_weight(p_state)),
                    )
                if hard_team_conflict:
                    return math.inf, "team_conflict", empty_meta
            else:
                q_team = str(active_teams.get(q_sid, "")).upper()
                if player_teams is None:
                    p_teams = {
                        str(active_teams.get(sid, "")).upper()
                        for sid in history
                        if active_teams.get(sid)
                    } - {"", "UNKNOWN", "NONE"}
                else:
                    p_teams = player_teams
                if (
                    q_team
                    and q_team not in {"", "UNKNOWN", "NONE"}
                    and p_teams
                    and any(t != q_team for t in p_teams)
                ):
                    return math.inf, "team_conflict", empty_meta

        if bank_entry is not None and q_sid not in bank_entry["history_sids"]:
            known = bank_entry["known_numbers"]
        else:
            known = observed_numbers(
                player,
                engine.player_assignments,
                features,
                exclude_segment=q_sid,
                player_to_segments=getattr(engine, "player_to_segments", None),
            )
        query_number = _jersey(query)
        # A partial digit can fit multiple full readings individually. Keep
        # the complete profile consistent before appearance or OCR weighting.
        if query_number is not None and _has_conflicting_numbers(known | {query_number}):
            if not self.soft_jersey_veto:
                return math.inf, "jersey_conflict", empty_meta
            return 6.0, "jersey_conflict", {**empty_meta, "soft_veto": True}

        if query_number is not None and known and query_number not in known:
            if not self.soft_jersey_veto:
                return math.inf, "jersey_conflict", empty_meta
            return 6.0, "jersey_conflict", {**empty_meta, "soft_veto": True}

        if bank_entry is not None:
            items = bank_entry["items"]
            unit_matrix = bank_entry["unit_matrix"]
            item_sids = bank_entry["item_sids"]
            item_vids = bank_entry["item_vids"]
            item_nums = bank_entry["item_nums"]
            item_models = bank_entry["item_models"]
            item_qualities = bank_entry["item_qualities"]
        else:
            items = [
                (
                    proto.feature,
                    (
                        engine.segments_by_id[proto.feature.segment_id].video_id
                        if proto.feature.segment_id in engine.segments_by_id
                        else ""
                    ),
                    self._is_confirmed_ocr_anchor(proto.feature, player.confirmed_jersey_number),
                )
                for proto in player.prototypes
                if proto.weight > 0 and proto.weight >= self.min_prototype_weight
            ]
            unit_matrix = None
            item_sids = tuple(f.segment_id for f, _, _ in items)
            item_vids = tuple(v for _, v, _ in items)
            item_nums = tuple(_jersey(f) for f, _, _ in items)
            item_models = tuple(f.appearance.model_name for f, _, _ in items)
            item_qualities = tuple(f.appearance.quality_score for f, _, _ in items)

        q_unit = unit_vecs.get(q_sid) if unit_vecs is not None else None
        if q_unit is None:
            q_arr = np.asarray(query.appearance.vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_arr))
            q_unit = q_arr / q_norm if q_norm > 0 else q_arr
        raw_sims = (
            (unit_matrix @ q_unit)
            if (unit_matrix is not None and unit_matrix.shape[1] == q_unit.shape[0])
            else None
        )

        q_model = query.appearance.model_name
        q_shape = query.appearance.vector.shape
        q_qual = query.appearance.quality_score
        min_qual = self.min_quality
        fast_cross_vid_ok = (
            edge_neighbors is not None
            and getattr(engine, "_dual_stream_mode", False)
            and q_seg is not None
        )
        raw_distances: list[float] = []
        valid_pairs: list[tuple[DualStreamFeature, str, int | None, float]] = []
        for idx in range(len(items)):
            f_sid = item_sids[idx]
            if f_sid == q_sid:
                continue
            if (
                q_model != item_models[idx]
                or q_shape != items[idx][0].appearance.vector.shape
                or min(q_qual, item_qualities[idx]) < min_qual
            ):
                continue
            f_vid = item_vids[idx]
            if fast_cross_vid_ok and f_vid and f_vid != q_vid and f_sid in engine.segments_by_id:
                if q_edges is not None and f_sid in q_edges:
                    continue
            elif self._pair_relation_fast(q_sid, f_sid, engine, edge_set=edge_set) != "clear":
                continue
            if raw_sims is not None:
                raw_d = max(0.0, min(2.0, 1.0 - float(raw_sims[idx])))
            else:
                raw_d = _cosine(query, items[idx][0])
            raw_distances.append(raw_d)
            p_num = item_nums[idx]
            if query_number is not None and p_num is not None and query_number != p_num:
                continue
            valid_pairs.append((items[idx][0], f_vid, p_num, raw_d))

        has_ocr_match = player.confirmed_jersey_number is not None and _has_matching_ocr(
            query, player.confirmed_jersey_number
        )

        # Digit-level & strong non-target physical veto:
        # 1) A query whose strong OCR votes (>=0.8) share ZERO digits with confirmed_jersey_number
        #    is physically impossible.
        # 2) An unconfirmed query carrying a strong non-target vote (>=2.0) without reliable
        #    target-number support (or with strong inverse ratio, e.g. '32'->#3, '27'->#32)
        #    is blocked even if it happens to share one digit.
        if player.confirmed_jersey_number is not None and query.jersey and query.jersey.votes:
            target_num = player.confirmed_jersey_number
            target_digits = set(str(target_num))
            target_vote = float(query.jersey.votes.get(target_num, 0.0))
            strong_votes = {
                str(k): float(v)
                for k, v in query.jersey.votes.items()
                if float(v) >= 0.8 and str(k).isdigit() and 1 <= len(str(k)) <= 2
            }
            if strong_votes and not any(set(k) & target_digits for k in strong_votes):
                return math.inf, "jersey_conflict", empty_meta
            if _jersey(query) != target_num and not has_ocr_match:
                if any(not (set(k) & target_digits) for k in strong_votes):
                    return math.inf, "jersey_conflict", empty_meta
                for k_str, v in strong_votes.items():
                    k_int = int(k_str)
                    if k_int == target_num or v < 2.0:
                        continue
                    is_subdigit_of_target = (
                        target_num >= 10 and 0 <= k_int <= 9 and k_str in str(target_num)
                    )
                    if (
                        target_vote < 0.8
                        or v >= 2.2 * target_vote
                        or (not is_subdigit_of_target and v > 1.5 * target_vote)
                    ):
                        return math.inf, "jersey_conflict", empty_meta

        # Distance discount (0.5 factor) strictly requires a track-confirmed jersey number
        # that matches the player's confirmed number (or established known number).
        # Unconfirmed tracks or single-frame noise must NEVER receive distance discounts.
        match_number = (
            query_number is not None
            and query.jersey is not None
            and query.jersey.confidence >= 0.8
            and (
                (
                    player.confirmed_jersey_number is not None
                    and query_number == player.confirmed_jersey_number
                )
                or (player.confirmed_jersey_number is None and known == {query_number})
            )
        )
        q_has_high_ocr = (
            query_number is not None and query.jersey is not None and query.jersey.confidence >= 0.8
        )
        # Guard tiny fragments with competing high-confidence OCR votes (e.g. occluded '23'->'2' + '77')
        # from receiving the 50% number discount: single-digit competing ambiguity disables the discount.
        has_competing_high_vote = False
        if (
            query_number is not None
            and query.jersey is not None
            and query.jersey.votes
            and query.jersey.votes.get(query_number, 0.0) < 2.4
        ):
            for other_num, other_vote in query.jersey.votes.items():
                if (
                    other_num != query_number
                    and other_vote >= 0.85
                    and not _is_digit_compatible(other_num, query_number)
                ):
                    has_competing_high_vote = True
                    break
        max_discount_raw = (
            -1.0
            if (has_competing_high_vote and 0 <= query_number <= 9)
            else (0.20 if has_competing_high_vote else self.jersey_discount_raw_cap)
        )
        profile_sids = {feat.segment_id for feat, _f_vid, _num, _raw in valid_pairs}
        team_discount_ok = self._jersey_discount_profile_team_agrees(
            engine, q_sid, profile_sids, teams
        )
        best = math.inf
        best_by_vid: dict[str, float] = {}
        for feat, f_vid, p_num, raw_d in valid_pairs:
            dist = raw_d
            if (
                q_has_high_ocr
                and p_num is not None
                and query_number == p_num
                and feat.jersey is not None
                and feat.jersey.confidence >= 0.8
                and raw_d <= max_discount_raw
                and team_discount_ok
                and self._jersey_discount_teams_agree(engine, q_sid, feat.segment_id, teams)
            ):
                dist = raw_d * _MATCHING_NUMBER_DISTANCE_FACTOR
            elif (
                match_number
                and raw_d <= max_discount_raw
                and abs(dist - raw_d) < 1e-6
                and team_discount_ok
                and self._jersey_discount_teams_agree(engine, q_sid, feat.segment_id, teams)
            ):
                dist = raw_d * _MATCHING_NUMBER_DISTANCE_FACTOR
            if dist < best:
                best = dist
            if f_vid and f_vid != q_vid:
                prev = best_by_vid.get(f_vid)
                if prev is None or dist < prev:
                    best_by_vid[f_vid] = dist

        if not math.isfinite(best):
            return math.inf, "no_comparable_prototype", empty_meta
        if team_probable_penalty > 0.0:
            best += team_probable_penalty
            best_by_vid = {vid: dist + team_probable_penalty for vid, dist in best_by_vid.items()}
        vid_ds = sorted(best_by_vid.values())
        top2_mean = (
            0.5 * (vid_ds[0] + vid_ds[1]) if len(vid_ds) >= 2 else (vid_ds[0] if vid_ds else best)
        )
        meta: dict[str, Any] = {"top2_mean": top2_mean, "clean_vid_count": len(vid_ds)}
        if team_probable_penalty > 0.0:
            meta["team_probable_conflict_penalty"] = team_probable_penalty
        return best, None, meta

    def plan(
        self,
        features: Sequence[DualStreamFeature],
        players: Sequence[PlayerProfile],
        *,
        segments: Sequence[TrackletSegment],
        batch_id: str,
        from_revision: int,
        pending_features: Sequence[DualStreamFeature] = (),
        player_assignments: Mapping[str, str] | None = None,
        engine: SpatioTemporalConstraintEngine | None = None,
        feature_index: Mapping[str, DualStreamFeature] | None = None,
        transition_segments: Collection[str] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        require_dual_witness: bool | None = None,
        _track_a_min_videos: int | None = None,
        _unit_vecs: Mapping[str, np.ndarray] | None = None,
        _precomputed_bank: Mapping[str, dict[str, Any]] | None = None,
        _skip_validation: bool = False,
        _total_known_videos: int | None = None,
        _precomputed_domains: Sequence[tuple[str, str, int]] | None = None,
        _edge_neighbors: Mapping[str, set[str]] | None = None,
    ) -> IncrementalPlan:
        """Return a deterministic, in-memory plan; duplicate evidence is rejected.

        `feature_index` should map every historically assigned segment to its
        stored feature. When supplied, jersey numbers seen on assigned segments
        count exactly like confirmed/prototype numbers for exclusivity, so the
        plan can never admit a number the commit validator would reject.
        """
        _text(batch_id, "batch_id")
        _revision(from_revision)
        all_transitions = self.transition_segments | set(transition_segments or ())
        all_roles = self.roles if roles is None else {**self.roles, **roles}
        all_teams = self.teams if teams is None else {**self.teams, **teams}
        use_dual_witness = (
            self.require_dual_witness
            if require_dual_witness is None
            else bool(require_dual_witness)
        )
        if _skip_validation:
            profiles = sorted(
                (p for p in players if p.status == "active"),
                key=lambda player: player.player_id,
            )
            queries = {f.segment_id: f for f in (*features, *pending_features)}
            assignments = (
                player_assignments
                if isinstance(player_assignments, dict)
                else dict(player_assignments or {})
            )
        else:
            profiles = self._profiles(players, from_revision)
            queries = {}
            for feature in (*features, *pending_features):
                _validate_feature(feature)
                if feature.segment_id in queries:
                    raise ValueError("Duplicate segment_id in candidates/pending evidence")
                queries[feature.segment_id] = _copy_feature(feature)
            assignments = dict(player_assignments or {})
            for sid, pid in assignments.items():
                _text(sid, "assignment segment_id")
                _text(pid, "assignment player_id")
        if engine is None:
            engine = SpatioTemporalConstraintEngine(
                segments=segments,
                player_assignments=assignments,
                roles=all_roles,
                teams=all_teams,
                transition_segments=all_transitions,
            )
        else:
            if not getattr(engine, "_dual_stream_mode", False) or (
                engine.roles != all_roles or engine.teams != all_teams
            ):
                engine = engine.with_roles_and_teams(all_roles, all_teams)
            if not getattr(engine, "_dual_stream_mode", False) or (
                engine.transition_segments != all_transitions
            ):
                engine = engine.with_transition_segments(all_transitions)
            if not getattr(engine, "_dual_stream_mode", False) or (
                engine.player_assignments is not assignments
                and engine.player_assignments != assignments
            ):
                engine = engine.with_player_assignments(assignments)
        if not queries.keys() <= engine.segments_by_id.keys():
            raise ValueError("Missing segment metadata for a candidate/pending feature")
        decisions: dict[str, IncrementalDecision] = {}
        eligible: set[str] = set()
        soft_eligible: set[str] = set()
        player_to_segs = getattr(engine, "player_to_segments", None)
        if _precomputed_domains is not None:
            player_domains = list(_precomputed_domains)
        else:
            player_domains = []
            for player in players:
                p_role, p_team = _profile_role_and_team(
                    player, assignments, engine, all_roles, all_teams
                )
                for num in observed_numbers(
                    player,
                    assignments,
                    feature_index,
                    player_to_segments=player_to_segs,
                ):
                    player_domains.append((p_role, p_team, num))
        batch_numbers = {
            _jersey(f) for f in (*features, *pending_features) if _jersey(f) is not None
        }
        profile_by_id = {p.player_id: p for p in profiles}
        profile_seg_counts: dict[str, int] = {}
        for p in profiles:
            assigned_cnt = (
                len(player_to_segs.get(p.player_id, ()))
                if player_to_segs is not None
                else sum(1 for pid in assignments.values() if pid == p.player_id)
            )
            profile_seg_counts[p.player_id] = max(len(p.prototypes), assigned_cnt)

        edge_set = getattr(engine, "_segment_edges", None)
        if _edge_neighbors is not None:
            edge_neighbors = _edge_neighbors
        elif edge_set and getattr(engine, "_dual_stream_mode", False):
            edge_neighbors = defaultdict(set)
            for ea, eb in edge_set:
                edge_neighbors[ea].add(eb)
                edge_neighbors[eb].add(ea)
        else:
            edge_neighbors = None
        exemplar_bank = (
            _precomputed_bank
            if _precomputed_bank is not None
            else self._build_exemplar_bank(
                profiles,
                engine,
                feature_index,
                all_transitions,
                all_roles,
                all_teams,
                assignments,
                unit_vecs=_unit_vecs,
            )
        )
        total_known_videos = (
            _total_known_videos
            if _total_known_videos is not None
            else len({seg.video_id for seg in engine.segments_by_id.values()})
        )

        all_score_details: dict[str, dict[str, tuple[float, str | None, dict[str, Any]]]] = {}
        clip_query_sids: dict[str, list[str]] = defaultdict(list)
        for sid, query in sorted(queries.items()):
            if sid in all_transitions:
                decisions[sid] = IncrementalDecision(
                    sid,
                    DecisionOutcome.INSUFFICIENT,
                    None,
                    math.inf,
                    0.0,
                    {
                        "snapshot_revision": from_revision,
                        "distance_metric": "cosine",
                        "distance_threshold": self.distance_threshold,
                        "required_margin": self.competitive_margin,
                        "player_scores": {},
                        "reason": "transition_segment_isolated",
                        "is_transition": True,
                    },
                )
                continue

            all_score_details[sid] = {
                player.player_id: self._player_score_details(
                    query,
                    player,
                    engine,
                    feature_index,
                    roles=all_roles,
                    teams=all_teams,
                    bank_entry=exemplar_bank.get(player.player_id),
                    edge_set=edge_set,
                    edge_neighbors=edge_neighbors,
                    unit_vecs=_unit_vecs,
                )
                for player in profiles
            }
            q_seg = engine.segments_by_id.get(sid)
            vid = (
                q_seg.video_id if q_seg is not None else (sid.split("_")[0] if "_" in sid else sid)
            )
            clip_query_sids[vid].append(sid)

        bipartite_overrides: dict[str, tuple[str, set[str], dict[str, Any] | None]] = {}
        if len(profiles) >= 1:
            for vid in sorted(clip_query_sids):
                vid_sids = sorted(clip_query_sids[vid])
                if len(vid_sids) < 2:
                    continue
                clip_overrides = self._solve_clip_bipartite_matches(
                    vid_sids,
                    queries,
                    all_score_details,
                    profiles,
                    profile_by_id,
                    profile_seg_counts,
                    engine,
                    assignments,
                    all_transitions,
                    all_roles,
                    all_teams,
                    exemplar_bank,
                    edge_set,
                    feature_index,
                    use_dual_witness,
                    total_known_videos,
                )
                bipartite_overrides.update(clip_overrides)

        for sid in sorted(all_score_details):
            query = queries[sid]
            score_details = all_score_details[sid]
            scores = {pid: (dist, reason) for pid, (dist, reason, _) in score_details.items()}
            ranked = sorted(
                (distance, pid) for pid, (distance, _) in scores.items() if math.isfinite(distance)
            )
            override = bipartite_overrides.get(sid)
            forced_pid = override[0] if override is not None else None
            excluded_rivals = override[1] if override is not None else set()
            cached_witness_diag = override[2] if override is not None else None

            eval_res = self._evaluate_candidate_match(
                sid,
                query,
                score_details,
                ranked,
                profile_by_id,
                profile_seg_counts,
                engine,
                assignments,
                all_transitions,
                all_roles,
                all_teams,
                exemplar_bank,
                edge_set,
                feature_index,
                use_dual_witness,
                total_known_videos,
                target_pid_override=forced_pid,
                excluded_rivals=excluded_rivals,
                cached_witness_diag=cached_witness_diag,
            )
            best = eval_res["best"]
            target_pid = eval_res["target_pid"]
            margin = eval_res["margin"]
            required_margin = eval_res["required_margin"]
            matched = eval_res["matched"]
            ambiguous_reason = eval_res["ambiguous_reason"]
            short_segment_reason = eval_res["short_segment_reason"]
            dual_witness_reason = eval_res["dual_witness_reason"]
            witness_diagnostics = eval_res["witness_diagnostics"]

            decision_reason = (
                "matched_existing"
                if matched
                else (
                    ambiguous_reason
                    or short_segment_reason
                    or dual_witness_reason
                    or "insufficient_evidence"
                )
            )
            evidence: dict[str, Any] = {
                "snapshot_revision": from_revision,
                "distance_metric": "cosine",
                "distance_threshold": self.distance_threshold,
                "required_margin": required_margin,
                "player_scores": {
                    pid: {"distance": distance, "blocked_by": reason}
                    for pid, (distance, reason) in scores.items()
                },
                "reason": decision_reason,
            }
            if matched and override is not None and excluded_rivals:
                evidence["bipartite_disambiguation"] = {
                    "target_player_id": target_pid,
                    "excluded_occupied_rivals": sorted(excluded_rivals),
                }
            if witness_diagnostics is not None:
                evidence["witness_diagnostics"] = witness_diagnostics
            decisions[sid] = IncrementalDecision(
                sid,
                DecisionOutcome.MATCHED_EXISTING if matched else DecisionOutcome.INSUFFICIENT,
                target_pid if matched else None,
                best,
                margin,
                evidence,
            )
            query_number = _jersey(query)
            q_role = str(all_roles.get(sid, "player")).lower()
            if q_role in {"", "unknown", "unknown_role"}:
                q_role = "player"
            q_team = str(all_teams.get(sid, "UNKNOWN")).upper()
            if q_team in {"", "NONE"}:
                q_team = "UNKNOWN"

            if query_number is not None and not _is_number_occupied(
                query_number, q_role, q_team, player_domains
            ):
                # Strong physical jersey number not present in the gallery domain is physically
                # separated from all existing players (cannot be captured by unnumbered profiles).
                separated = True
            elif any(
                _has_matching_ocr(query, num)
                for num in batch_numbers
                if not _is_number_occupied(num, q_role, q_team, player_domains)
            ):
                separated = True
            else:
                separated = all(
                    reason
                    in {
                        "jersey_conflict",
                        "cannot_link",
                        "role_conflict",
                        "team_conflict",
                        "no_comparable_prototype",
                        "missing_history",
                    }
                    or (math.isfinite(distance) and distance > self.distance_threshold + _EPS)
                    for distance, reason in scores.values()
                )
            q_seg = engine.segments_by_id.get(sid)
            is_single_frame = False
            if q_seg is not None:
                obs_cnt = q_seg.observation_count or len(q_seg.observations or ())
                if obs_cnt == 0 and q_seg.start_frame is not None and q_seg.end_frame is not None:
                    obs_cnt = q_seg.end_frame - q_seg.start_frame + 1
                is_single_frame = obs_cnt <= 1 or (
                    q_seg.start_frame is not None
                    and q_seg.end_frame is not None
                    and q_seg.start_frame == q_seg.end_frame
                )
            can_seed = (
                query.appearance.quality_score > 0
                and query.appearance.quality_score
                >= max(self.min_quality, self.min_prototype_weight)
                and not (is_single_frame and _jersey(query) is None)
            )
            if not matched and can_seed and separated:
                eligible.add(sid)

        self._resolve_batch_conflicts(decisions, queries, engine, profiles, feature_index)
        matched_in_batch = {
            d.segment_id: d.target_player_id
            for d in decisions.values()
            if d.outcome == DecisionOutcome.MATCHED_EXISTING and d.target_player_id
        }
        if matched_in_batch:
            matched_videos = {
                engine.segments_by_id[m_sid].video_id
                for m_sid in matched_in_batch
                if m_sid in engine.segments_by_id
            }
            batch_engine = engine.with_player_assignments(
                {**engine.player_assignments, **matched_in_batch}
            )
            for sid, dec in decisions.items():
                if sid in all_transitions:
                    continue
                if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in eligible:
                    q_s = engine.segments_by_id.get(sid)
                    if q_s is not None and matched_videos and q_s.video_id not in matched_videos:
                        continue
                    q = queries[sid]
                    is_sf = False
                    if q_s is not None:
                        oc = q_s.observation_count or len(q_s.observations or ())
                        if oc == 0 and q_s.start_frame is not None and q_s.end_frame is not None:
                            oc = q_s.end_frame - q_s.start_frame + 1
                        is_sf = oc <= 1 or (
                            q_s.start_frame is not None
                            and q_s.end_frame is not None
                            and q_s.start_frame == q_s.end_frame
                        )
                    can_seed = (
                        q.appearance.quality_score > 0
                        and q.appearance.quality_score
                        >= max(self.min_quality, self.min_prototype_weight)
                        and not (is_sf and _jersey(q) is None)
                    )
                    q_num = _jersey(q)
                    qs_role = str(all_roles.get(sid, "player")).lower()
                    if qs_role in {"", "unknown", "unknown_role"}:
                        qs_role = "player"
                    qs_team = str(all_teams.get(sid, "UNKNOWN")).upper()
                    if qs_team in {"", "NONE"}:
                        qs_team = "UNKNOWN"

                    if q_num is not None and not _is_number_occupied(
                        q_num, qs_role, qs_team, player_domains
                    ):
                        sep = True
                    elif any(
                        _has_matching_ocr(q, num)
                        for num in batch_numbers
                        if not _is_number_occupied(num, qs_role, qs_team, player_domains)
                    ):
                        sep = True
                    else:
                        sc = {
                            player.player_id: self._player_score(
                                q,
                                player,
                                batch_engine,
                                feature_index,
                                roles=all_roles,
                                teams=all_teams,
                                edge_set=edge_set,
                                edge_neighbors=edge_neighbors,
                                unit_vecs=_unit_vecs,
                            )
                            for player in profiles
                        }
                        sep = all(
                            reason
                            in {
                                "jersey_conflict",
                                "cannot_link",
                                "role_conflict",
                                "team_conflict",
                                "no_comparable_prototype",
                                "missing_history",
                            }
                            or (math.isfinite(dist) and dist > self.distance_threshold + _EPS)
                            for dist, reason in sc.values()
                        )
                    if can_seed and sep:
                        eligible.add(sid)
        new_players = self._discover(
            eligible,
            queries,
            decisions,
            engine,
            batch_id,
            from_revision,
            {player.player_id for player in players},
            set(player_domains),
            roles=all_roles,
            teams=all_teams,
            use_dual_witness=use_dual_witness,
            track_a_min_videos=_track_a_min_videos,
            soft_eligible=soft_eligible,
        )
        updates = self._prototype_updates(
            decisions,
            queries,
            profiles,
            from_revision + 1,
            transition_segments=all_transitions,
            roles=all_roles,
            teams=all_teams,
            engine=engine,
        )
        if self.include_block_reasons:
            for sid, decision in decisions.items():
                if decision.outcome != DecisionOutcome.INSUFFICIENT:
                    continue
                blocks = list(decision.evidence.get("blocked_by", ()))
                candidates = {}
                details = all_score_details.get(sid, {})
                ranked = sorted((d, pid) for pid, (d, _, _) in details.items() if math.isfinite(d))
                for pid, (distance, reason, _) in sorted(details.items()):
                    if reason:
                        # Keep cannot-link distinct: a physical exclusion is
                        # neither a distance failure nor a semantic conflict.
                        reasons = (
                            [reason]
                            if reason
                            in {"team_conflict", "role_conflict", "jersey_conflict", "cannot_link"}
                            else ["admission"]
                        )
                        if reason == "cannot_link":
                            reasons = []
                            history = {p.feature.segment_id for p in profile_by_id[pid].prototypes}
                            history.update(engine.player_to_segments.get(pid, ()))
                            for other in history - {sid}:
                                a, b = (str(engine.roles.get(s, "")).lower() for s in (sid, other))
                                if {a, b} == {"player", "referee"}:
                                    reasons.append("role_conflict")
                                a, b = (str(engine.teams.get(s, "")).upper() for s in (sid, other))
                                if (
                                    a
                                    and b
                                    and a not in _KNOWN_TEAMS_EXCLUDED
                                    and b not in _KNOWN_TEAMS_EXCLUDED
                                    and a != b
                                ):
                                    reasons.append("team_conflict")
                                if tuple(sorted((sid, other))) in getattr(
                                    engine, "_base_edges", {}
                                ):
                                    reasons.append("admission")
                            reasons = sorted(set(reasons)) or ["admission"]
                        result = None
                    else:
                        result = self._evaluate_candidate_match(
                            sid,
                            queries[sid],
                            details,
                            ranked,
                            profile_by_id,
                            profile_seg_counts,
                            engine,
                            assignments,
                            all_transitions,
                            all_roles,
                            all_teams,
                            exemplar_bank,
                            edge_set,
                            feature_index,
                            use_dual_witness,
                            total_known_videos,
                            target_pid_override=pid,
                        )
                        reasons = result["blocked_by"]
                    candidates[pid] = {
                        "blocked_by": reasons,
                        "distance": distance,
                        "score_reason": reason,
                        "margin": result["margin"] if result is not None else None,
                        "required_margin": result["required_margin"]
                        if result is not None
                        else None,
                    }
                # Segment-level reasons describe its selected candidate; the
                # full per-profile lists retain alternatives and hard vetoes.
                if ranked:
                    blocks.extend(candidates[ranked[0][1]]["blocked_by"])
                else:
                    blocks.extend(r for c in candidates.values() for r in c["blocked_by"])
                if sid not in eligible or sid in all_transitions:
                    blocks.append("admission")
                if not blocks:
                    blocks.append("admission")
                decisions[sid] = replace(
                    decision,
                    evidence={
                        **decision.evidence,
                        "blocked_by": sorted(set(blocks)),
                        "candidate_block_reasons": candidates,
                    },
                )
        ordered = tuple(decisions[sid] for sid in sorted(decisions))
        return IncrementalPlan(
            batch_id,
            from_revision,
            from_revision + 1,
            ordered,
            tuple(new_players),
            tuple(updates),
            tuple(
                item.segment_id for item in ordered if item.outcome == DecisionOutcome.INSUFFICIENT
            ),
        )

    @staticmethod
    def _segment_obs_count(sid: str, engine: SpatioTemporalConstraintEngine) -> int:
        q_seg = engine.segments_by_id.get(sid)
        if q_seg is None:
            return 0
        obs_count = q_seg.observation_count or len(q_seg.observations or ())
        if obs_count == 0 and q_seg.start_frame is not None and q_seg.end_frame is not None:
            obs_count = q_seg.end_frame - q_seg.start_frame + 1
        return obs_count

    def _is_single_frame_unconfirmed(
        self,
        sid: str,
        query: DualStreamFeature,
        engine: SpatioTemporalConstraintEngine,
    ) -> bool:
        q_seg = engine.segments_by_id.get(sid)
        if q_seg is None:
            return False
        obs_count = self._segment_obs_count(sid, engine)
        is_single_frame = obs_count <= 1 or (
            q_seg.start_frame is not None
            and q_seg.end_frame is not None
            and q_seg.start_frame == q_seg.end_frame
        )
        has_conf_num = _jersey(query) is not None or (
            query.jersey is not None
            and query.jersey.number is not None
            and query.jersey.confidence >= 0.8
        )
        return is_single_frame and not has_conf_num

    def _evaluate_candidate_match(
        self,
        sid: str,
        query: DualStreamFeature,
        score_details: Mapping[str, tuple[float, str | None, dict[str, Any]]],
        ranked: Sequence[tuple[float, str]],
        profile_by_id: Mapping[str, PlayerProfile],
        profile_seg_counts: Mapping[str, int],
        engine: SpatioTemporalConstraintEngine,
        assignments: Mapping[str, str],
        all_transitions: Collection[str],
        all_roles: Mapping[str, str],
        all_teams: Mapping[str, str],
        exemplar_bank: Mapping[str, Mapping[str, Any]],
        edge_set: Collection[Any] | None,
        feature_index: Mapping[str, DualStreamFeature] | None,
        use_dual_witness: bool,
        total_known_videos: int,
        *,
        target_pid_override: str | None = None,
        excluded_rivals: Collection[str] = (),
        cached_witness_diag: dict[str, Any] | None = None,
        check_margin: bool = True,
    ) -> dict[str, Any]:
        """Evaluate all distance, margin, role/team, short-segment, and dual-witness gates."""
        excluded_set = set(excluded_rivals)
        if target_pid_override is not None and target_pid_override in score_details:
            best = score_details[target_pid_override][0]
            target_pid: str | None = target_pid_override if math.isfinite(best) else None
            rival_ranked = [
                (d, pid)
                for d, pid in ranked
                if pid != target_pid_override and pid not in excluded_set
            ]
        else:
            best = ranked[0][0] if ranked else math.inf
            target_pid = ranked[0][1] if ranked else None
            rival_ranked = [
                (d, pid) for d, pid in (ranked[1:] if ranked else ()) if pid not in excluded_set
            ]

        target_player = profile_by_id.get(target_pid) if target_pid else None
        if (
            target_player is not None
            and target_player.confirmed_jersey_number is not None
            and profile_seg_counts.get(target_pid, 0) >= 5
        ):
            competing = [
                (d, pid)
                for d, pid in rival_ranked
                if not (
                    profile_by_id[pid].confirmed_jersey_number is None
                    and profile_seg_counts.get(pid, 0) <= 3
                )
            ]
            margin = competing[0][0] - best if competing else math.inf
        elif target_pid is not None:
            competing = rival_ranked
            margin = competing[0][0] - best if competing else math.inf
        else:
            competing = []
            margin = 0.0

        quality_ok = query.appearance.quality_score >= self.min_quality
        if best <= self.high_confidence_distance + _EPS:
            required_margin = self.high_confidence_margin
            margin_ok = True if not check_margin else (margin + _EPS >= self.high_confidence_margin)
            distance_ok = True
        elif best <= self.distance_threshold + _EPS:
            required_margin = self.competitive_margin
            margin_ok = True if not check_margin else (margin + _EPS >= self.competitive_margin)
            distance_ok = True
        else:
            required_margin = self.competitive_margin
            margin_ok = False
            distance_ok = False

        q_has_target_ocr = target_player is not None and (
            target_player.confirmed_jersey_number is not None
            and _has_matching_ocr(query, target_player.confirmed_jersey_number)
        )
        if (
            check_margin
            and quality_ok
            and distance_ok
            and margin_ok
            and target_pid
            and not q_has_target_ocr
        ):
            target_bank = exemplar_bank.get(target_pid, {})
            q_team_upper = str(all_teams.get(sid, "")).upper()
            target_team_upper = str(target_bank.get("p_team", "")).upper()
            dark_teams = (
                self.low_luminance_teams if self.low_luminance_teams is not None else {"MIN"}
            )
            if (
                (target_team_upper in dark_teams or q_team_upper in dark_teams)
                and profile_seg_counts.get(target_pid, 0) >= 2
                and best <= self.high_confidence_distance + _EPS
            ):
                dark_margin_req = max(required_margin, 0.025)
                required_margin = dark_margin_req
                if margin + _EPS < dark_margin_req:
                    margin_ok = False
            if (
                margin_ok
                and total_known_videos >= 30
                and target_player is not None
                and target_player.confirmed_jersey_number is not None
                and best > 0.135 + _EPS
            ):
                mid_dist_margin_req = max(required_margin, 0.045)
                required_margin = mid_dist_margin_req
                if margin + _EPS < mid_dist_margin_req:
                    margin_ok = False
            if margin_ok and feature_index is not None:
                _, _, target_meta = score_details[target_pid]
                if target_meta["clean_vid_count"] >= 2:
                    comp_top2 = [
                        score_details[cpid][2]["top2_mean"]
                        for _, cpid in competing
                        if score_details[cpid][2]["clean_vid_count"] >= 2
                    ]
                    if comp_top2:
                        top2_margin = min(comp_top2) - target_meta["top2_mean"]
                        if top2_margin + _EPS < 0.012:
                            margin_ok = False

        matched = quality_ok and distance_ok and margin_ok

        ambiguous_reason = None
        if (all_roles or all_teams) and matched and target_player is not None:
            p_role, p_team = _profile_role_and_team(
                target_player, assignments, engine, all_roles, all_teams
            )
            q_role = str(all_roles.get(sid, "")).lower()
            q_team = str(all_teams.get(sid, "")).upper()
            target_has_team = p_team not in {"", "UNKNOWN", "NONE"}
            target_has_role = p_role not in {"", "player", "unknown", "unknown_role"}

            is_ambiguous_role = target_has_role and (
                sid in all_roles and q_role in {"unknown", "unknown_role", "none", "", "player"}
            )
            is_ambiguous_team = target_has_team and (
                sid in all_teams and q_team in {"UNKNOWN", "NONE", "", "unknown"}
            )
            has_ocr_match = target_player.confirmed_jersey_number is not None and _has_matching_ocr(
                query, target_player.confirmed_jersey_number
            )
            q_num = _jersey(query)
            has_conflicting_ocr = target_player.confirmed_jersey_number is not None and (
                (q_num is not None and q_num != target_player.confirmed_jersey_number)
                or _has_blocking_stray_votes(query, target_player.confirmed_jersey_number)
            )
            q_role_valid = sid not in all_roles or q_role not in {
                "unknown",
                "unknown_role",
                "referee",
            }
            has_reliable_same_num_ocr = False
            if (
                target_player.confirmed_jersey_number is not None
                and not has_conflicting_ocr
                and query.jersey is not None
            ):
                target_num = target_player.confirmed_jersey_number
                target_vote = float(
                    query.jersey.votes.get(target_num, 0.0) if query.jersey.votes else 0.0
                )
                has_reliable_same_num_ocr = has_ocr_match or (target_vote >= 2.0)

            has_high_confidence_recovery = (
                is_ambiguous_team
                and not is_ambiguous_role
                and q_role_valid
                and best <= self.high_confidence_distance + _EPS
                and has_reliable_same_num_ocr
            )

            has_narrow_unknown_team_recovery = False
            if (
                not has_high_confidence_recovery
                and is_ambiguous_team
                and not is_ambiguous_role
                and q_role == "player"
                and query.appearance.quality_score >= 0.70
                and target_player.confirmed_jersey_number is not None
                and profile_seg_counts.get(target_pid, 0) >= 5
                and not has_conflicting_ocr
                and best <= 0.11 + _EPS
                and (not check_margin or margin + _EPS >= 0.06)
            ):
                tight_witness_diag = (
                    cached_witness_diag
                    if cached_witness_diag is not None
                    else self._evaluate_dual_witness(
                        query,
                        target_player,
                        engine,
                        all_transitions,
                        all_roles,
                        all_teams,
                        witness_distance_threshold=min(
                            self.distance_threshold, self.high_confidence_distance
                        ),
                        bank_entry=exemplar_bank.get(target_pid),
                        edge_set=edge_set,
                        total_known_videos=total_known_videos,
                    )
                )
                cached_witness_diag = tight_witness_diag
                has_narrow_unknown_team_recovery = bool(
                    tight_witness_diag.get("dual_witness_satisfied")
                    and tight_witness_diag.get("credible_anchor_sources_count", 0) >= 2
                    and len(tight_witness_diag.get("witnesses", ())) >= 3
                )

            if (
                is_ambiguous_role
                or (
                    is_ambiguous_team
                    and not (has_high_confidence_recovery or has_narrow_unknown_team_recovery)
                )
            ) and not has_ocr_match:
                matched = False
                ambiguous_reason = "ambiguous_candidate_deferred"

        short_segment_reason = None
        if matched and self._is_single_frame_unconfirmed(sid, query, engine):
            matched = False
            short_segment_reason = "single_frame_unconfirmed_deferred"

        dual_witness_reason = None
        witness_diagnostics: dict[str, Any] | None = None
        if matched and use_dual_witness and target_player is not None:
            has_confirmed_num = (
                target_player.confirmed_jersey_number is not None
                and _has_matching_ocr(query, target_player.confirmed_jersey_number)
            )
            if not has_confirmed_num:
                q_seg = engine.segments_by_id.get(sid)
                q_vid = q_seg.video_id if q_seg else (sid.split("_")[0] if "_" in sid else None)
                player_vids = {
                    (
                        engine.segments_by_id[s].video_id
                        if s in engine.segments_by_id
                        else s.split("_")[0]
                    )
                    for s in (
                        {p.feature.segment_id for p in target_player.prototypes}
                        | {s for s, pid in engine.player_assignments.items() if pid == target_pid}
                    )
                }
                is_cross_video = q_vid is not None and player_vids and (q_vid not in player_vids)
                if is_cross_video or len(player_vids) > 1:
                    witness_diagnostics = (
                        cached_witness_diag
                        if cached_witness_diag is not None
                        and "supporting_sources_count" in cached_witness_diag
                        else self._evaluate_dual_witness(
                            query,
                            target_player,
                            engine,
                            all_transitions,
                            all_roles,
                            all_teams,
                            witness_distance_threshold=min(
                                self.distance_threshold, self.high_confidence_distance
                            ),
                            bank_entry=exemplar_bank.get(target_pid),
                            edge_set=edge_set,
                            total_known_videos=total_known_videos,
                        )
                    )
                    if not witness_diagnostics["dual_witness_satisfied"]:
                        matched = False
                        dual_witness_reason = "dual_witness_required_for_pure_appearance"
            else:
                witness_diagnostics = {
                    "has_confirmed_jersey_number_match": True,
                    "matched_number": target_player.confirmed_jersey_number,
                    "dual_witness_bypassed": True,
                    "dual_witness_satisfied": True,
                }

        return {
            "best": best,
            "target_pid": target_pid,
            "target_player": target_player,
            "margin": margin,
            "required_margin": required_margin,
            "matched": matched,
            "ambiguous_reason": ambiguous_reason,
            "short_segment_reason": short_segment_reason,
            "dual_witness_reason": dual_witness_reason,
            "witness_diagnostics": witness_diagnostics,
            **(
                {
                    "blocked_by": [
                        name
                        for name, blocked in (
                            ("distance", not distance_ok),
                            ("margin", distance_ok and not margin_ok),
                            (
                                "admission",
                                not quality_ok or bool(ambiguous_reason or short_segment_reason),
                            ),
                            ("witness", bool(dual_witness_reason)),
                        )
                        if blocked
                    ]
                }
                if self.include_block_reasons
                else {}
            ),
        }

    def _solve_clip_bipartite_matches(
        self,
        vid_sids: Sequence[str],
        queries: Mapping[str, DualStreamFeature],
        all_score_details: Mapping[str, Mapping[str, tuple[float, str | None, dict[str, Any]]]],
        profiles: Sequence[PlayerProfile],
        profile_by_id: Mapping[str, PlayerProfile],
        profile_seg_counts: Mapping[str, int],
        engine: SpatioTemporalConstraintEngine,
        assignments: Mapping[str, str],
        all_transitions: Collection[str],
        all_roles: Mapping[str, str],
        all_teams: Mapping[str, str],
        exemplar_bank: Mapping[str, Mapping[str, Any]],
        edge_set: Collection[Any] | None,
        feature_index: Mapping[str, DualStreamFeature] | None,
        use_dual_witness: bool,
        total_known_videos: int,
    ) -> dict[str, tuple[str, set[str], dict[str, Any] | None]]:
        """Solve per-clip minimum-cost bipartite matching with deferral dummies.

        Handles 1-to-1 co-occurring exclusivity and non-overlapping same-clip
        reappearances via iterative Hungarian matching, then confirms matches
        via anchored fixpoint + joint mutex swap checks without relaxing guards.
        """
        sorted_sids = sorted(vid_sids)
        sorted_pids = [p.player_id for p in profiles]
        if not sorted_sids or not sorted_pids:
            return {}

        ranked_by_sid: dict[str, list[tuple[float, str]]] = {}
        admissible: dict[str, dict[str, tuple[float, float, bool, int, dict[str, Any] | None]]] = {}
        for sid in sorted_sids:
            query = queries[sid]
            s_details = all_score_details[sid]
            ranked = sorted(
                (dist, pid) for pid, (dist, _, _) in s_details.items() if math.isfinite(dist)
            )
            ranked_by_sid[sid] = ranked
            if (
                query.appearance.quality_score < self.min_quality
                or self._is_single_frame_unconfirmed(sid, query, engine)
            ):
                continue
            obs_cnt = self._segment_obs_count(sid, engine)
            cand_map: dict[str, tuple[float, float, bool, int, dict[str, Any] | None]] = {}
            for dist, pid in ranked:
                if dist > self.distance_threshold + _EPS:
                    break
                pre_eval = self._evaluate_candidate_match(
                    sid,
                    query,
                    s_details,
                    ranked,
                    profile_by_id,
                    profile_seg_counts,
                    engine,
                    assignments,
                    all_transitions,
                    all_roles,
                    all_teams,
                    exemplar_bank,
                    edge_set,
                    feature_index,
                    use_dual_witness,
                    total_known_videos,
                    target_pid_override=pid,
                    check_margin=False,
                )
                if not pre_eval["matched"]:
                    continue
                p_obj = profile_by_id[pid]
                has_ocr = p_obj.confirmed_jersey_number is not None and _has_matching_ocr(
                    query, p_obj.confirmed_jersey_number
                )
                edge_cost = (
                    float(dist)
                    - (0.030 if has_ocr else 0.0)
                    - 0.005 * min(1.0, float(obs_cnt) / 150.0)
                )
                cand_map[pid] = (
                    edge_cost,
                    float(dist),
                    has_ocr,
                    obs_cnt,
                    pre_eval["witness_diagnostics"],
                )
            if cand_map:
                admissible[sid] = cand_map

        if not admissible:
            return {}

        forbidden = 1e6
        reject_cost = float(self.distance_threshold) + 0.05
        remaining = [sid for sid in sorted_sids if sid in admissible]
        assigned_pid_segs: dict[str, list[str]] = defaultdict(list)
        bipartite_choice: dict[str, str] = {}

        while remaining:
            m = len(remaining)
            n = len(sorted_pids)
            cost_mat = np.full((m, n + m), forbidden, dtype=np.float64)
            for i, sid in enumerate(remaining):
                cost_mat[i, n + i] = reject_cost
                cand_map = admissible[sid]
                for j, pid in enumerate(sorted_pids):
                    entry = cand_map.get(pid)
                    if entry is None:
                        continue
                    prev_sids = assigned_pid_segs.get(pid)
                    if prev_sids and any(
                        self._pair_relation_fast(sid, p_sid, engine, edge_set=edge_set) != "clear"
                        for p_sid in prev_sids
                    ):
                        continue
                    cost_mat[i, j] = entry[0]

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            round_matches: list[tuple[str, str]] = []
            for r, c in zip(row_ind, col_ind):
                if c < n and cost_mat[r, c] < 1e5:
                    round_matches.append((remaining[r], sorted_pids[c]))
            if not round_matches:
                break
            matched_this_round: set[str] = set()
            for sid, pid in round_matches:
                bipartite_choice[sid] = pid
                assigned_pid_segs[pid].append(sid)
                matched_this_round.add(sid)
            remaining = [sid for sid in remaining if sid not in matched_this_round]

        if not bipartite_choice:
            return {}

        def _occupied_exclusions(
            sid: str,
            target_pid: str,
            current_confirmed: Mapping[str, tuple[str, set[str], dict[str, Any] | None]],
        ) -> set[str]:
            exclusions: set[str] = set()
            s_details = all_score_details[sid]
            cand_map = admissible[sid]
            for other_sid, (other_pid, _, _) in current_confirmed.items():
                if other_sid == sid or other_pid == target_pid:
                    continue
                if (
                    self._pair_relation_fast(sid, other_sid, engine, edge_set=edge_set)
                    != "conflict"
                ):
                    continue
                other_entry = admissible[other_sid][other_pid]
                other_cost, _, other_has_ocr, _, _ = other_entry
                if other_pid in cand_map:
                    sid_cost_to_other = cand_map[other_pid][0]
                else:
                    raw_d = s_details[other_pid][0]
                    sid_cost_to_other = float(raw_d) if math.isfinite(raw_d) else math.inf
                if other_has_ocr or (other_cost + 0.012 <= sid_cost_to_other):
                    exclusions.add(other_pid)
            return exclusions

        def _propagate_fixpoint(
            confirmed: dict[str, tuple[str, set[str], dict[str, Any] | None]],
        ) -> None:
            for _ in range(len(bipartite_choice) + 1):
                progressed = False
                for sid in sorted(bipartite_choice):
                    if sid in confirmed:
                        continue
                    pid = bipartite_choice[sid]
                    exclusions = _occupied_exclusions(sid, pid, confirmed)
                    res = self._evaluate_candidate_match(
                        sid,
                        queries[sid],
                        all_score_details[sid],
                        ranked_by_sid[sid],
                        profile_by_id,
                        profile_seg_counts,
                        engine,
                        assignments,
                        all_transitions,
                        all_roles,
                        all_teams,
                        exemplar_bank,
                        edge_set,
                        feature_index,
                        use_dual_witness,
                        total_known_videos,
                        target_pid_override=pid,
                        excluded_rivals=exclusions,
                        cached_witness_diag=admissible[sid][pid][4],
                    )
                    if res["matched"]:
                        confirmed[sid] = (pid, exclusions, res["witness_diagnostics"])
                        progressed = True
                if not progressed:
                    break

        confirmed: dict[str, tuple[str, set[str], dict[str, Any] | None]] = {}
        _propagate_fixpoint(confirmed)

        # Joint 2-segment mutual court disambiguation: if two conflicting segments each lost
        # margin solely because of the other's assigned teammate and swapping them costs strictly
        # more than the required margin, confirm the pair jointly.
        unconfirmed_sids = [sid for sid in sorted(bipartite_choice) if sid not in confirmed]
        if len(unconfirmed_sids) >= 2:
            joint_added = False
            for idx_a, sid_a in enumerate(unconfirmed_sids):
                if sid_a in confirmed:
                    continue
                pid_a = bipartite_choice[sid_a]
                entry_a = admissible[sid_a][pid_a]
                if entry_a[1] > self.high_confidence_distance + _EPS:
                    continue
                for sid_b in unconfirmed_sids[idx_a + 1 :]:
                    if sid_b in confirmed:
                        continue
                    pid_b = bipartite_choice[sid_b]
                    if pid_a == pid_b:
                        continue
                    entry_b = admissible[sid_b][pid_b]
                    if entry_b[1] > self.high_confidence_distance + _EPS:
                        continue
                    if (
                        self._pair_relation_fast(sid_a, sid_b, engine, edge_set=edge_set)
                        != "conflict"
                    ):
                        continue
                    alt_a = admissible[sid_a].get(pid_b)
                    alt_b = admissible[sid_b].get(pid_a)
                    if alt_a is None or alt_b is None:
                        continue
                    excl_a = _occupied_exclusions(sid_a, pid_a, confirmed) | {pid_b}
                    excl_b = _occupied_exclusions(sid_b, pid_b, confirmed) | {pid_a}
                    res_a = self._evaluate_candidate_match(
                        sid_a,
                        queries[sid_a],
                        all_score_details[sid_a],
                        ranked_by_sid[sid_a],
                        profile_by_id,
                        profile_seg_counts,
                        engine,
                        assignments,
                        all_transitions,
                        all_roles,
                        all_teams,
                        exemplar_bank,
                        edge_set,
                        feature_index,
                        use_dual_witness,
                        total_known_videos,
                        target_pid_override=pid_a,
                        excluded_rivals=excl_a,
                        cached_witness_diag=entry_a[4],
                    )
                    if not res_a["matched"]:
                        continue
                    res_b = self._evaluate_candidate_match(
                        sid_b,
                        queries[sid_b],
                        all_score_details[sid_b],
                        ranked_by_sid[sid_b],
                        profile_by_id,
                        profile_seg_counts,
                        engine,
                        assignments,
                        all_transitions,
                        all_roles,
                        all_teams,
                        exemplar_bank,
                        edge_set,
                        feature_index,
                        use_dual_witness,
                        total_known_videos,
                        target_pid_override=pid_b,
                        excluded_rivals=excl_b,
                        cached_witness_diag=entry_b[4],
                    )
                    if not res_b["matched"]:
                        continue
                    swap_gain = (alt_a[0] + alt_b[0]) - (entry_a[0] + entry_b[0])
                    req_pair_margin = max(
                        res_a["required_margin"],
                        res_b["required_margin"],
                        0.020,
                    )
                    if swap_gain + _EPS >= req_pair_margin:
                        confirmed[sid_a] = (pid_a, excl_a, res_a["witness_diagnostics"])
                        confirmed[sid_b] = (pid_b, excl_b, res_b["witness_diagnostics"])
                        joint_added = True
                        break
            if joint_added:
                _propagate_fixpoint(confirmed)

        return confirmed

    def _evaluate_dual_witness(
        self,
        query: DualStreamFeature,
        target_player: PlayerProfile,
        engine: SpatioTemporalConstraintEngine,
        all_transitions: Collection[str],
        all_roles: Mapping[str, str],
        all_teams: Mapping[str, str],
        *,
        witness_distance_threshold: float,
        bank_entry: Mapping[str, Any] | None = None,
        edge_set: Collection[Any] | None = None,
        total_known_videos: int = 0,
    ) -> dict[str, Any]:
        """Evaluate tightened independent dual-witness support for a pure-appearance match."""
        sid = query.segment_id
        q_seg = engine.segments_by_id.get(sid)
        q_vid = q_seg.video_id if q_seg else (sid.split("_")[0] if "_" in sid else None)
        q_trk = (
            q_seg.local_track_id
            if q_seg
            else (int(sid.split("_")[1]) if "_" in sid and sid.split("_")[1].isdigit() else None)
        )
        valid_witnesses: list[dict[str, Any]] = []
        supporting_vids: set[str] = set()
        anchor_vids: set[str] = set()
        tight_frontal_vids: set[str] = set()
        q_obs = 0
        if q_seg is not None:
            q_obs = q_seg.observation_count or len(q_seg.observations or ())
            if q_obs == 0 and q_seg.start_frame is not None and q_seg.end_frame is not None:
                q_obs = q_seg.end_frame - q_seg.start_frame + 1

        if bank_entry is not None:
            items = bank_entry["items"]
            unit_matrix = bank_entry["unit_matrix"]
            total_ocr_vids = len(bank_entry.get("ocr_anchor_vids", ()))
        else:
            items = [
                (
                    proto.feature,
                    (
                        engine.segments_by_id[proto.feature.segment_id].video_id
                        if proto.feature.segment_id in engine.segments_by_id
                        else (
                            proto.feature.segment_id.split("_")[0]
                            if "_" in proto.feature.segment_id
                            else ""
                        )
                    ),
                    self._is_confirmed_ocr_anchor(
                        proto.feature, target_player.confirmed_jersey_number
                    ),
                )
                for proto in target_player.prototypes
                if proto.weight >= self.min_prototype_weight
            ]
            unit_matrix = None
            total_ocr_vids = len({v for _, v, anc in items if anc and v})

        q_arr = np.asarray(query.appearance.vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        q_unit = q_arr / q_norm if q_norm > 0 else q_arr
        raw_sims = (
            (unit_matrix @ q_unit)
            if (unit_matrix is not None and unit_matrix.shape[1] == q_unit.shape[0])
            else None
        )
        q_num = _jersey(query)
        q_high_ocr = (
            q_num is not None and query.jersey is not None and query.jersey.confidence >= 0.8
        )
        q_role = str(all_roles.get(sid, "")).lower()
        q_team = str(all_teams.get(sid, "")).upper()

        for idx, (feat, _, _) in enumerate(items):
            proto_sid = feat.segment_id
            if (
                proto_sid == sid
                or proto_sid in all_transitions
                or feat.appearance.quality_score < self.min_quality
                or query.appearance.model_name != feat.appearance.model_name
                or query.appearance.vector.shape != feat.appearance.vector.shape
            ):
                continue

            p_seg = engine.segments_by_id.get(proto_sid)
            p_vid = (
                p_seg.video_id if p_seg else (proto_sid.split("_")[0] if "_" in proto_sid else None)
            )
            p_trk = (
                p_seg.local_track_id
                if p_seg
                else (
                    int(proto_sid.split("_")[1])
                    if "_" in proto_sid and proto_sid.split("_")[1].isdigit()
                    else None
                )
            )
            if p_vid is None or p_vid == q_vid:
                continue
            if p_trk is not None and q_trk is not None and p_vid == q_vid and p_trk == q_trk:
                continue

            obs_cnt = 0
            if p_seg is not None:
                obs_cnt = p_seg.observation_count or len(p_seg.observations or ())
                if obs_cnt == 0 and p_seg.start_frame is not None and p_seg.end_frame is not None:
                    obs_cnt = p_seg.end_frame - p_seg.start_frame + 1
                has_proto_num = _jersey(feat) is not None or (
                    feat.jersey is not None
                    and feat.jersey.number is not None
                    and feat.jersey.confidence >= 0.8
                )
                if obs_cnt < 2 and not has_proto_num:
                    continue

            if self._pair_relation_fast(sid, proto_sid, engine, edge_set=edge_set) != "clear":
                continue

            p_role = str(all_roles.get(proto_sid, "")).lower()
            if (p_role == "referee" and q_role == "player") or (
                p_role == "player" and q_role == "referee"
            ):
                continue

            p_team = str(all_teams.get(proto_sid, "")).upper()
            if (
                p_team
                and q_team
                and p_team not in {"", "UNKNOWN", "NONE"}
                and q_team not in {"", "UNKNOWN", "NONE"}
                and p_team != q_team
            ):
                continue

            p_num = _jersey(feat)
            if q_num is not None and p_num is not None and q_num != p_num:
                continue

            raw_dist = (
                max(0.0, min(2.0, 1.0 - float(raw_sims[idx])))
                if raw_sims is not None
                else _cosine(query, feat)
            )
            if (
                q_high_ocr
                and p_num is not None
                and q_num == p_num
                and feat.jersey is not None
                and feat.jersey.confidence >= 0.8
                and raw_dist <= self.jersey_discount_raw_cap
                and self._jersey_discount_teams_agree(
                    engine, query.segment_id, proto_sid, all_teams
                )
            ):
                dist = raw_dist * _MATCHING_NUMBER_DISTANCE_FACTOR
            else:
                dist = raw_dist
            if not math.isfinite(dist) or dist > witness_distance_threshold + _EPS:
                continue

            has_high_conf_ocr = (
                feat.jersey is not None
                and feat.jersey.number is not None
                and feat.jersey.confidence >= 0.8
                and bool(feat.jersey.votes.get(feat.jersey.number, 0.0) >= 0.8)
            )
            anchor_num = (
                p_num if p_num is not None else (feat.jersey.number if has_high_conf_ocr else None)
            )
            is_credible_anchor = False
            if anchor_num is not None:
                if target_player.confirmed_jersey_number is not None:
                    if anchor_num == target_player.confirmed_jersey_number:
                        is_credible_anchor = True
                else:
                    is_credible_anchor = True

            supporting_vids.add(p_vid)
            if is_credible_anchor:
                anchor_vids.add(p_vid)
            tight_dist_cap = 0.12 if total_ocr_vids > 14 else 0.14
            tight_no_votes = total_ocr_vids <= 14 or feat.jersey is None or not feat.jersey.votes
            if (
                dist <= tight_dist_cap + _EPS
                and tight_no_votes
                and feat.appearance.quality_score >= 0.78
                and p_seg is not None
                and obs_cnt >= 15
                and (p_num is None or p_num == target_player.confirmed_jersey_number)
            ):
                tight_frontal_vids.add(p_vid)
            time_span = (
                [p_seg.start_frame, p_seg.end_frame]
                if p_seg and p_seg.start_frame is not None and p_seg.end_frame is not None
                else None
            )
            valid_witnesses.append(
                {
                    "witness_id": proto_sid,
                    "video_id": p_vid,
                    "local_track_id": p_trk,
                    "time_span": time_span,
                    "distance": round(float(dist), 5),
                    "is_credible_anchor": is_credible_anchor,
                    "quality_score": round(float(feat.appearance.quality_score), 4),
                    "jersey_number": anchor_num,
                }
            )

        has_two_witnesses = len(supporting_vids) >= 2
        has_credible_anchor = any(w["is_credible_anchor"] for w in valid_witnesses)
        sparse_profile_requires_two_anchors = (
            total_known_videos >= 30
            and target_player.confirmed_jersey_number is not None
            and total_ocr_vids < 5
        )
        tight_frontal_fallback_ok = (
            (
                (target_player.confirmed_jersey_number is not None and total_ocr_vids >= 5)
                or (target_player.confirmed_jersey_number is None and total_known_videos >= 20)
            )
            and len(tight_frontal_vids) >= 3
            and len(supporting_vids) >= 3
        )
        anchor_requirement_ok = (
            len(anchor_vids) >= 2
            if sparse_profile_requires_two_anchors
            else (has_credible_anchor or tight_frontal_fallback_ok)
        )
        dual_witness_satisfied = has_two_witnesses and anchor_requirement_ok
        diag: dict[str, Any] = {
            "witnesses": valid_witnesses[:16],
            "supporting_sources_count": len(supporting_vids),
            "credible_anchor_found": has_credible_anchor or tight_frontal_fallback_ok,
            "credible_anchor_sources_count": len(anchor_vids),
            "dual_witness_satisfied": dual_witness_satisfied,
        }
        if tight_frontal_fallback_ok and not has_credible_anchor:
            diag["tight_frontal_fallback"] = len(tight_frontal_vids)
        if not dual_witness_satisfied:
            diag["failure_reason"] = (
                "no_supporting_credible_anchor"
                if not anchor_requirement_ok
                else "insufficient_independent_witness_sources"
            )
        return diag

    def _resolve_batch_conflicts(
        self,
        decisions: dict[str, IncrementalDecision],
        queries: dict[str, DualStreamFeature],
        engine: SpatioTemporalConstraintEngine,
        profiles: Sequence[PlayerProfile] = (),
        feature_index: Mapping[str, DualStreamFeature] | None = None,
    ) -> None:
        matched = [d for d in decisions.values() if d.outcome == DecisionOutcome.MATCHED_EXISTING]
        profiles_by_id = {p.player_id: p for p in profiles}
        evidence = {**(feature_index or {}), **queries}
        by_target: dict[str, list[IncrementalDecision]] = {}
        for d in matched:
            if d.target_player_id:
                by_target.setdefault(d.target_player_id, []).append(d)

        conflicts: dict[str, tuple[list[str], str]] = {}
        for pid, group in by_target.items():
            if len(group) <= 1:
                continue
            player = profiles_by_id.get(pid)
            confirmed_num = player.confirmed_jersey_number if player else None
            known_numbers = (
                observed_numbers(
                    player,
                    engine.player_assignments,
                    evidence,
                    player_to_segments=getattr(engine, "player_to_segments", None),
                )
                if player
                else set()
            )

            # Check if any pairwise conflict exists within this group
            has_conflict = False
            for i, left in enumerate(group):
                for right in group[i + 1 :]:
                    a, b = _jersey(queries[left.segment_id]), _jersey(queries[right.segment_id])
                    spatio = engine.pair_relation(left.segment_id, right.segment_id) != "clear"
                    num_conf = (
                        a is not None
                        and b is not None
                        and a != b
                        and not _is_digit_compatible(a, b)
                    )
                    if spatio or num_conf:
                        has_conflict = True
                        break
                if has_conflict:
                    break

            if not has_conflict:
                continue

            # Winner-Take-Most arbitration on evidence strength:
            # Priority: confirmed jersey number match > observed frame count / slice area > distance to prototypes
            def candidate_strength(d: IncrementalDecision) -> tuple[Any, ...]:
                sid = d.segment_id
                q = queries[sid]
                seg = engine.segments_by_id.get(sid)

                # 1. Jersey number match priority
                num_match = 0
                q_num = _jersey(q)
                if confirmed_num is not None and q_num == confirmed_num:
                    num_match = 3
                elif q_num is not None and q_num in known_numbers:
                    num_match = 2
                elif confirmed_num is not None and _has_matching_ocr(q, confirmed_num):
                    num_match = 2
                elif q_num is not None and any(
                    _is_digit_compatible(q_num, n) for n in known_numbers
                ):
                    num_match = 1
                elif q_num is not None and not known_numbers:
                    num_match = 1

                # 2. Total observed frame count & slice area
                obs_count = seg.observation_count if seg else 0
                total_area = 0.0
                if seg and seg.observations:
                    for obs in seg.observations:
                        b = obs.bbox_xyxy
                        total_area += (b[2] - b[0]) * (b[3] - b[1])

                # 3. Distance to prototypes (smaller is better, so negate)
                neg_dist = -d.best_distance if math.isfinite(d.best_distance) else -999.0

                return (num_match, obs_count, total_area, neg_dist, sid)

            sorted_candidates = sorted(group, key=candidate_strength, reverse=True)
            accepted: list[IncrementalDecision] = []
            for cand in sorted_candidates:
                c_sid = cand.segment_id
                blockers = []
                is_spatio_conflict = False
                for acc in accepted:
                    a_sid = acc.segment_id
                    spatio = engine.pair_relation(c_sid, a_sid) != "clear"
                    num_a, num_c = _jersey(queries[a_sid]), _jersey(queries[c_sid])
                    num_conf = (
                        num_a is not None
                        and num_c is not None
                        and num_a != num_c
                        and not _is_digit_compatible(num_a, num_c)
                    )
                    if spatio or num_conf:
                        blockers.append(a_sid)
                        if spatio:
                            is_spatio_conflict = True
                if not blockers:
                    accepted.append(cand)
                else:
                    reason = "cannot_link_blocked" if is_spatio_conflict else "batch_conflict"
                    conflicts[c_sid] = (blockers, reason)

        for sid, (others, reason) in conflicts.items():
            old = decisions[sid]
            decisions[sid] = replace(
                old,
                outcome=DecisionOutcome.INSUFFICIENT,
                target_player_id=None,
                evidence={
                    **old.evidence,
                    "reason": reason,
                    "conflicting_segments": others,
                },
            )

    def _discover(
        self,
        eligible: set[str],
        queries: dict[str, DualStreamFeature],
        decisions: dict[str, IncrementalDecision],
        engine: SpatioTemporalConstraintEngine,
        batch_id: str,
        revision: int,
        existing_ids: set[str],
        occupied_numbers: set[int] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        *,
        use_dual_witness: bool = False,
        track_a_min_videos: int | None = None,
        soft_eligible: set[str] | None = None,
    ) -> list[PlayerProfile]:
        occupied = set(occupied_numbers or ())
        soft_set = soft_eligible or set()
        ids = sorted(eligible)
        neighbors: dict[str, set[str]] = {sid: set() for sid in ids}
        distances: dict[tuple[str, str], float] = {}
        if len(ids) > 1:
            vecs = np.stack([queries[sid].appearance.vector for sid in ids])
            sim_matrix = vecs @ vecs.T
            jerseys = [_jersey(queries[sid]) for sid in ids]
            models = [queries[sid].appearance.model_name for sid in ids]
            qualities = [queries[sid].appearance.quality_score for sid in ids]
            for i, a in enumerate(ids):
                if qualities[i] < self.min_quality:
                    continue
                for j in range(i + 1, len(ids)):
                    if models[i] != models[j] or qualities[j] < self.min_quality:
                        continue
                    ja, jb = jerseys[i], jerseys[j]
                    if ja is not None and jb is not None and ja != jb:
                        continue
                    raw_lb = 1.0 - float(sim_matrix[i, j])
                    max_raw = (
                        self.jersey_discount_raw_cap
                        if (ja is not None and jb is not None)
                        else self.distance_threshold
                    )
                    if raw_lb > max_raw + 1e-4:
                        continue
                    b = ids[j]
                    distance = self._pair_distance(queries[a], queries[b], engine)
                    distances[a, b] = distance
                    if distance <= self.distance_threshold + _EPS:
                        neighbors[a].add(b)
                        neighbors[b].add(a)
        unassigned = set(ids)
        result: list[PlayerProfile] = []

        def record_admission_block(seed: str, *reasons: str) -> None:
            if self.include_block_reasons:
                old = decisions[seed]
                decisions[seed] = replace(
                    old,
                    evidence={
                        **old.evidence,
                        "blocked_by": sorted(set(reasons)),
                    },
                )

        while unassigned:
            # Seed with confirmed jersey number candidates first to anchor verified identity;
            # then highest-quality candidate to anchor a consistent identity.
            seed = min(
                unassigned,
                key=lambda sid: (
                    0 if _jersey(queries[sid]) is not None else 1,
                    -queries[sid].appearance.quality_score,
                    sid,
                ),
            )
            clique = [seed]
            seed_video = engine.segments_by_id[seed].video_id
            seed_has_number = _jersey(queries[seed]) is not None
            candidates = [c for c in unassigned if c != seed and c in neighbors[seed]]
            if seed_has_number:
                seed_num = _jersey(queries[seed])
                candidates = [
                    c
                    for c in candidates
                    if _jersey(queries[c]) == seed_num
                    or _has_matching_ocr(queries[c], seed_num)
                    or (
                        _jersey(queries[c]) is not None
                        and _is_digit_compatible(_jersey(queries[c]), seed_num)
                        and distances[tuple(sorted((seed, c)))] <= 0.15
                    )
                ]
            elif use_dual_witness:
                max_b_edge = 0.16 if not soft_set or seed not in soft_set else 0.15
                candidates = [
                    c
                    for c in candidates
                    if distances[tuple(sorted((seed, c)))] <= max_b_edge + _EPS
                ]
            candidates.sort(
                key=lambda c: (
                    0 if engine.segments_by_id[c].video_id != seed_video else 1,
                    0 if _jersey(queries[c]) == _jersey(queries[seed]) and seed_has_number else 1,
                    0
                    if _has_matching_ocr(queries[c], _jersey(queries[seed])) and seed_has_number
                    else 1,
                    0 if engine.segments_by_id[c].observation_count >= 150 else 1,
                    distances[tuple(sorted((seed, c)))],
                    -queries[c].appearance.quality_score,
                    c,
                )
            )
            for c in candidates:
                if all(c in neighbors[m] for m in clique):
                    clique.append(c)

            members = sorted(clique)
            videos = {engine.segments_by_id[sid].video_id for sid in members}
            witnesses = independent_witness_count(
                (engine.segments_by_id[sid] for sid in members),
                min_gap_s=self.witness_min_gap_s,
            )

            # Spatio-temporal Cannot-Link physical safety across all pairs in members
            if any(
                engine.pair_relation(a, b) != "clear"
                for i, a in enumerate(members)
                for b in members[i + 1 :]
            ):
                record_admission_block(seed, "admission")
                unassigned.remove(seed)
                continue

            numbers = sorted({_jersey(queries[sid]) for sid in members} - {None})
            if len(numbers) > 1:
                two_digit = [n for n in numbers if len(str(n)) == 2]
                if len(two_digit) == 1 and all(
                    _is_digit_compatible(n, two_digit[0]) for n in numbers
                ):
                    number = two_digit[0]
                else:
                    record_admission_block(seed, "admission", "jersey_conflict")
                    unassigned.remove(seed)
                    continue
            else:
                number = numbers[0] if numbers else None

            clique_roles = {
                str(roles.get(s, "")).lower() for s in members if roles and roles.get(s)
            } - {"", "unknown", "unknown_role"}
            is_referee_clique = "referee" in clique_roles and "player" not in clique_roles
            clique_role = "referee" if is_referee_clique else "player"

            clique_teams = {
                str(teams.get(s, "")).upper() for s in members if teams and teams.get(s)
            } - {"", "UNKNOWN", "NONE"}
            clique_team = next(iter(clique_teams)) if len(clique_teams) == 1 else "UNKNOWN"

            # Dual-track admission check
            if number is not None:
                # Track A: Strong physical jersey number pass-through
                quality_ok = queries[seed].appearance.quality_score >= self.min_quality
                number_available = not _is_number_occupied(
                    number, clique_role, clique_team, occupied
                )
                required_track_a = (
                    track_a_min_videos
                    if track_a_min_videos is not None
                    else (self.min_track_a_videos if self.min_track_a_videos is not None else 1)
                )
                if not (witnesses >= required_track_a and quality_ok and number_available):
                    record_admission_block(
                        seed, "admission", *(["witness"] if witnesses < required_track_a else [])
                    )
                    unassigned.remove(seed)
                    continue
                track_a_triggered = True
            else:
                # Track B: No-number pure appearance clustering
                max_d = max(
                    (
                        distances[tuple(sorted((a, b)))]
                        for i, a in enumerate(members)
                        for b in members[i + 1 :]
                    ),
                    default=0.0,
                )
                has_soft = bool(soft_set and any(sid in soft_set for sid in members))
                min_track_b_videos = (
                    4
                    if (has_soft or (use_dual_witness and existing_ids))
                    else (3 if use_dual_witness else 2)
                )
                max_track_b_distance = 0.15 if has_soft else (0.16 if use_dual_witness else 0.20)
                obs_counts = sorted(engine.segments_by_id[sid].observation_count for sid in members)
                median_obs = obs_counts[len(obs_counts) // 2] if obs_counts else 0
                min_member_q = min(
                    (queries[sid].appearance.quality_score for sid in members), default=0.0
                )
                # Allow tight multi-clip (>=4 clips) long-track starter clusters (e.g. low-OCR #1)
                # even when some tracks carry weak/unconfirmed OCR votes, provided votes do not
                # conflict across multiple strong distinct numbers.
                strong_vote_nums = {
                    int(k)
                    for sid in members
                    if queries[sid].jersey and queries[sid].jersey.votes
                    for k, v in queries[sid].jersey.votes.items()
                    if float(v) >= 2.5 and str(k).isdigit()
                }
                has_legible = any(
                    queries[sid].jersey
                    and queries[sid].jersey.legible
                    and queries[sid].jersey.votes
                    for sid in members
                )
                has_unknown_semantic_member = bool(
                    (
                        roles
                        and any(
                            str(roles.get(s, "")).lower() in {"", "unknown", "unknown_role"}
                            for s in members
                        )
                    )
                    or (teams and clique_role == "player" and clique_team == "UNKNOWN")
                )
                req_tight_vids = 4 if not existing_ids else 6
                req_tight_d = 0.145 if not existing_ids else 0.125
                req_tight_q = 0.65 if not existing_ids else 0.72
                tight_starter_ok = (
                    use_dual_witness
                    and not has_unknown_semantic_member
                    and witnesses >= req_tight_vids
                    and max_d <= req_tight_d + _EPS
                    and median_obs >= 20
                    and min_member_q >= req_tight_q
                    and len(strong_vote_nums) <= 1
                    and not has_soft
                )
                if (
                    witnesses < min_track_b_videos
                    or max_d > max_track_b_distance + _EPS
                    or (bool(roles) and has_unknown_semantic_member)
                    or (has_legible and not tight_starter_ok)
                    or (has_soft and not tight_starter_ok)
                ):
                    record_admission_block(
                        seed, "admission", *(["witness"] if witnesses < min_track_b_videos else [])
                    )
                    unassigned.remove(seed)
                    continue
                track_a_triggered = False

            unassigned -= set(members)
            player_id = _stable_id("player", batch_id, revision, members)
            if player_id in existing_ids:
                raise ValueError("New player_id already exists in the snapshot")
            existing_ids.add(player_id)
            if number is not None:
                occupied.add((clique_role, clique_team, number))
            # First retain independent videos; fill remaining slots by quality.
            ranked = sorted(members, key=lambda sid: (-queries[sid].appearance.quality_score, sid))
            chosen: list[str] = []
            used_videos: set[str] = set()
            for sid in ranked:
                video = engine.segments_by_id[sid].video_id
                if video not in used_videos and len(chosen) < self.max_prototypes:
                    chosen.append(sid)
                    used_videos.add(video)
            chosen.extend(sid for sid in ranked if sid not in chosen)
            prototypes = tuple(
                self._prototype(player_id, queries[sid], revision + 1)
                for sid in chosen[: self.max_prototypes]
            )
            clique_roles = {
                str(roles.get(s, "")).lower() for s in members if roles and roles.get(s)
            } - {"", "unknown", "unknown_role"}
            is_referee_clique = "referee" in clique_roles and "player" not in clique_roles
            if is_referee_clique:
                display_name = (
                    f"{number}号裁判" if number is not None else f"未命名裁判_{player_id[:8]}"
                )
            else:
                display_name = (
                    f"{number}号球员" if number is not None else f"未命名球员_{player_id[:8]}"
                )
            result.append(
                PlayerProfile(
                    player_id,
                    display_name,
                    number,
                    prototypes,
                    "active",
                    revision + 1,
                )
            )
            for sid in members:
                support_distance = max(
                    (distances[tuple(sorted((sid, other)))] for other in members if other != sid),
                    default=0.0,
                )
                old = decisions[sid]
                decisions[sid] = replace(
                    old,
                    outcome=DecisionOutcome.CREATED_NEW,
                    target_player_id=None,
                    evidence={
                        **old.evidence,
                        "reason": "confirmed_jersey_number_seed"
                        if track_a_triggered
                        else "independent_cross_video_support",
                        "new_player_id": player_id,
                        "support_segments": members,
                        "support_video_ids": sorted(videos),
                        "max_support_distance": support_distance,
                    },
                )
        return sorted(result, key=lambda player: player.player_id)

    def _prototype(
        self, player_id: str, feature: DualStreamFeature, revision: int
    ) -> PlayerPrototype:
        return PlayerPrototype(
            _stable_id("prototype", player_id, feature.segment_id, revision),
            player_id,
            "generic",
            _copy_feature(feature),
            float(feature.appearance.quality_score),
            revision,
        )

    def _prototype_updates(
        self,
        decisions: dict[str, IncrementalDecision],
        queries: dict[str, DualStreamFeature],
        profiles: list[PlayerProfile],
        revision: int,
        transition_segments: Collection[str] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
        engine: SpatioTemporalConstraintEngine | None = None,
    ) -> list[PlayerPrototype]:
        transitions = self.transition_segments | set(transition_segments or ())
        result = []
        for player in profiles:
            available = max(0, self.max_prototypes - len(player.prototypes))
            existing_segments = {p.feature.segment_id for p in player.prototypes}

            def is_clean_prototype(sid: str) -> bool:
                if sid in transitions or sid in existing_segments:
                    return False
                f = queries[sid]
                if f.appearance.quality_score <= 0 or f.appearance.quality_score < max(
                    self.min_quality, self.min_prototype_weight
                ):
                    return False
                # Short segment prototype gate: < 3 frames or < 0.1s without confirmed number barred
                if engine and hasattr(engine, "segments_by_id"):
                    seg = engine.segments_by_id.get(sid)
                    if seg is not None:
                        obs = seg.observation_count or len(seg.observations or ())
                        if obs == 0 and seg.start_frame is not None and seg.end_frame is not None:
                            obs = seg.end_frame - seg.start_frame + 1
                        has_conf = _jersey(f) is not None or (
                            f.jersey is not None
                            and f.jersey.number is not None
                            and f.jersey.confidence >= 0.8
                        )
                        if obs < 3 and not has_conf:
                            return False
                num = _jersey(f)
                if player.confirmed_jersey_number is not None:
                    if num is not None and num != player.confirmed_jersey_number:
                        return False
                    if _has_blocking_stray_votes(f, player.confirmed_jersey_number):
                        return False
                elif num is not None:
                    known = observed_numbers(player)
                    if known and num not in known:
                        return False
                if roles:
                    sid_role = str(roles.get(sid, "")).lower()
                    if sid_role in {"unknown", "unknown_role"}:
                        return False
                    p_is_ref = "裁判" in player.display_name or any(
                        str(roles.get(p.feature.segment_id, "")).lower() == "referee"
                        for p in player.prototypes
                    )
                    if p_is_ref and sid_role == "player":
                        return False
                    if not p_is_ref and sid_role == "referee":
                        return False
                if teams:
                    sid_team = str(teams.get(sid, "")).upper()
                    if sid_team in {"UNKNOWN", "NONE"}:
                        return False
                    p_teams = {
                        str(teams.get(p.feature.segment_id, "")).upper()
                        for p in player.prototypes
                        if teams.get(p.feature.segment_id)
                    } - {"", "UNKNOWN", "NONE"}
                    if p_teams and sid_team and any(t != sid_team for t in p_teams):
                        return False
                return True

            valid_sids = [
                sid
                for sid, decision in decisions.items()
                if decision.outcome == DecisionOutcome.MATCHED_EXISTING
                and decision.target_player_id == player.player_id
                and is_clean_prototype(sid)
            ]

            def prototype_rank(f: DualStreamFeature) -> tuple[Any, ...]:
                num = _jersey(f)
                has_confirmed = (
                    1
                    if (
                        player.confirmed_jersey_number is not None
                        and num == player.confirmed_jersey_number
                        and f.jersey is not None
                        and f.jersey.confidence >= 0.8
                    )
                    else 0
                )
                return (-has_confirmed, -f.appearance.quality_score, f.segment_id)

            candidates = sorted(
                (queries[sid] for sid in valid_sids),
                key=prototype_rank,
            )
            result.extend(
                self._prototype(player.player_id, f, revision) for f in candidates[:available]
            )
        return sorted(result, key=lambda proto: (proto.player_id, proto.prototype_id))


def _find_duplicate_shadow_segments(
    segments: Sequence[TrackletSegment],
    features: Mapping[str, DualStreamFeature],
    *,
    unit_vecs: Mapping[str, np.ndarray],
    roles: Mapping[str, str],
    teams: Mapping[str, str],
    transitions: Collection[str],
) -> dict[str, str]:
    """Identify same-frame high-IoU duplicate detection shadows to prevent self cannot-link blocking."""
    from app.features.stitch import bbox_iou

    by_vf: dict[tuple[str, int], list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(
        list
    )
    segs_by_id = {s.segment_id: s for s in segments}
    for seg in segments:
        if seg.segment_id in transitions or seg.segment_id not in features:
            continue
        for obs in seg.observations:
            by_vf[seg.video_id, obs.frame_idx].append((seg.segment_id, obs.bbox_xyxy))

    shared_counts: dict[tuple[str, str], int] = defaultdict(int)
    high_iou_counts: dict[tuple[str, str], int] = defaultdict(int)
    iou_sums: dict[tuple[str, str], float] = defaultdict(float)
    for items in by_vf.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            sid_a, box_a = items[i]
            for j in range(i + 1, len(items)):
                sid_b, box_b = items[j]
                if sid_a == sid_b:
                    continue
                pair = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
                shared_counts[pair] += 1
                iou = bbox_iou(box_a, box_b)
                iou_sums[pair] += iou
                if iou >= 0.65:
                    high_iou_counts[pair] += 1

    shadows: dict[str, str] = {}
    for (sid_a, sid_b), high_iou in sorted(high_iou_counts.items()):
        if high_iou < 3:
            continue
        shared = shared_counts[sid_a, sid_b]
        sa, sb = segs_by_id[sid_a], segs_by_id[sid_b]
        oa, ob = sa.observation_count, sb.observation_count
        qa = features[sid_a].appearance.quality_score
        qb = features[sid_b].appearance.quality_score
        if (oa, qa, sid_a) >= (ob, qb, sid_b):
            master, shadow = sid_a, sid_b
            m_obs, s_obs = oa, ob
        else:
            master, shadow = sid_b, sid_a
            m_obs, s_obs = ob, oa
        if shared < max(3, int(0.60 * s_obs)):
            continue
        if high_iou < max(3, int(0.55 * shared)) or high_iou < max(3, int(0.45 * s_obs)):
            continue
        if m_obs < 2 * s_obs and high_iou < max(3, int(0.75 * s_obs)):
            continue

        ra = str(roles.get(master, "")).lower()
        rb = str(roles.get(shadow, "")).lower()
        if (ra == "referee" and rb == "player") or (ra == "player" and rb == "referee"):
            continue
        ta = str(teams.get(master, "")).upper()
        tb = str(teams.get(shadow, "")).upper()
        if (
            ta
            and tb
            and ta not in {"UNKNOWN", "NONE"}
            and tb not in {"UNKNOWN", "NONE"}
            and ta != tb
        ):
            continue
        jm = _jersey(features[master])
        js = _jersey(features[shadow])
        if jm is not None and js is not None and jm != js:
            continue
        if js is not None and jm is None:
            continue

        um = unit_vecs.get(master)
        us = unit_vecs.get(shadow)
        if um is None or us is None or um.shape != us.shape:
            continue
        cos_d = max(0.0, min(2.0, 1.0 - float(np.dot(um, us))))
        mean_iou = iou_sums[sid_a, sid_b] / max(shared, 1)
        is_tiny_dup = s_obs <= 10 and m_obs >= 20 * s_obs and mean_iou >= 0.65 and cos_d <= 0.34
        if cos_d <= 0.22 or is_tiny_dup:
            shadows[shadow] = master
    return shadows


def _global_swap_2opt(
    canonical_segments: Sequence[TrackletSegment],
    features: Mapping[str, DualStreamFeature],
    matcher: IncrementalMatcher,
    *,
    base_engine: SpatioTemporalConstraintEngine,
    assignments: dict[str, str],
    player_segments: dict[str, list[str]],
    gallery: dict[str, PlayerProfile],
    decisions: dict[str, IncrementalDecision],
    isolated_sids: set[str],
    transitions: set[str],
    all_roles: Mapping[str, str],
    all_teams: Mapping[str, str],
    use_dual_witness: bool,
    effective_track_a: int,
    unit_vecs: Mapping[str, np.ndarray],
    num_clips: int,
    edge_neighbors: Mapping[str, set[str]],
    rev: int,
    refresh_gallery_fn: Any,
) -> tuple[bool, int]:
    """Perform deterministic post-LOO global 2-opt reallocations.

    1) Unblock unassigned long/OCR-strong tracks blocked via cannot_link by weak short segments.
    2) Evaluate cross-profile pairwise swaps (s_a in P1 <-> s_b in P2) that strictly reduce
       total prototype cosine distance without introducing any hard conflict.
    """
    any_changed = False
    active_pids = sorted(pid for pid, p in gallery.items() if p.status == "active")
    if not active_pids:
        return False, rev

    def _raw_proto_dist(
        sid: str, player: PlayerProfile, exclude_sids: Collection[str] = ()
    ) -> float:
        u_s = unit_vecs.get(sid)
        if u_s is None:
            return math.inf
        excl = set(exclude_sids)
        feat_s = features[sid]
        has_num = player.confirmed_jersey_number is not None and _has_matching_ocr(
            feat_s, player.confirmed_jersey_number
        )
        dists: list[float] = []
        for pr in player.prototypes:
            psid = pr.feature.segment_id
            if psid in excl or psid == sid or pr.weight < matcher.min_prototype_weight:
                continue
            u_p = unit_vecs.get(psid)
            if u_p is None or u_p.shape != u_s.shape:
                continue
            d = max(0.0, min(2.0, 1.0 - float(np.dot(u_s, u_p))))
            if (
                has_num
                and _has_matching_ocr(pr.feature, player.confirmed_jersey_number)
                and d <= matcher.jersey_discount_raw_cap
                and matcher._jersey_discount_teams_agree(base_engine, sid, psid, all_teams)
            ):
                d *= _MATCHING_NUMBER_DISTANCE_FACTOR
            dists.append(d)
        if not dists:
            return math.inf
        dists.sort()
        return sum(dists[:2]) / min(2, len(dists))

    # Part A: Blocker displacement for cannot_link-blocked unassigned candidates.
    unassigned_cands = sorted(
        sid
        for sid, dec in decisions.items()
        if sid not in assignments
        and sid not in isolated_sids
        and dec.outcome == DecisionOutcome.INSUFFICIENT
        and matcher._segment_obs_count(sid, base_engine) >= 10
        and features[sid].appearance.quality_score >= matcher.min_quality
        and not matcher._is_single_frame_unconfirmed(sid, features[sid], base_engine)
    )
    swap_proposals: list[tuple[tuple[Any, ...], str, str, list[str], IncrementalDecision]] = []
    for cand_sid in unassigned_cands:
        cand_feat = features[cand_sid]
        cand_obs = matcher._segment_obs_count(cand_sid, base_engine)
        cand_num = _jersey(cand_feat)
        cand_role = str(all_roles.get(cand_sid, "")).lower()
        cand_team = str(all_teams.get(cand_sid, "")).upper()

        for pid in active_pids:
            player = gallery[pid]
            if len(player_segments[pid]) <= 1:
                continue
            blockers = sorted(
                ps
                for ps in player_segments[pid]
                if base_engine.pair_relation(cand_sid, ps) == "conflict"
            )
            if not blockers or len(blockers) > 2 or len(player_segments[pid]) <= len(blockers):
                continue
            if player.confirmed_jersey_number is not None and any(
                _has_matching_ocr(features[b], player.confirmed_jersey_number) for b in blockers
            ):
                continue
            if (
                player.confirmed_jersey_number is not None
                and cand_num is not None
                and cand_num != player.confirmed_jersey_number
            ):
                continue
            if player.confirmed_jersey_number is not None and _has_blocking_stray_votes(
                cand_feat, player.confirmed_jersey_number
            ):
                continue

            raw_cand = _raw_proto_dist(cand_sid, player, exclude_sids=blockers)
            if not math.isfinite(raw_cand) or raw_cand > matcher.distance_threshold + _EPS:
                continue

            p_role, p_team = _profile_role_and_team(
                player, assignments, base_engine, all_roles, all_teams
            )
            if (
                cand_role not in {"", "unknown", "unknown_role"}
                and p_role not in {"", "unknown", "unknown_role"}
                and cand_role != p_role
            ):
                continue
            if (
                cand_team not in {"", "UNKNOWN", "NONE"}
                and p_team not in {"", "UNKNOWN", "NONE"}
                and cand_team != p_team
            ):
                continue

            blk_obs_list = [matcher._segment_obs_count(b, base_engine) for b in blockers]
            max_blk_obs = max(blk_obs_list)
            sum_blk_obs = sum(blk_obs_list)
            blk_raw_dists = [_raw_proto_dist(b, player, exclude_sids=blockers) for b in blockers]
            min_blk_raw = min((d for d in blk_raw_dists if math.isfinite(d)), default=math.inf)

            cand_has_ocr = player.confirmed_jersey_number is not None and _has_matching_ocr(
                cand_feat, player.confirmed_jersey_number
            )
            if not cand_has_ocr and cand_obs < max_blk_obs and raw_cand + 0.015 >= min_blk_raw:
                continue

            held_player = replace(
                player,
                prototypes=tuple(
                    pr for pr in player.prototypes if pr.feature.segment_id not in blockers
                ),
            )
            if not held_player.prototypes:
                continue
            held_assignments = {k: v for k, v in assignments.items() if k not in blockers}
            held_gallery = tuple(held_player if p.player_id == pid else p for p in gallery.values())
            eng = base_engine.with_player_assignments(held_assignments)

            rev += 1
            cand_plan = matcher.plan(
                [cand_feat],
                held_gallery,
                segments=canonical_segments,
                batch_id="canonical-global-swap-2opt",
                from_revision=rev,
                player_assignments=held_assignments,
                engine=eng,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            dec = cand_plan.decisions[0]
            if dec.outcome != DecisionOutcome.MATCHED_EXISTING or dec.target_player_id != pid:
                continue

            blk_scores = [
                matcher._player_score(
                    features[b],
                    held_player,
                    eng,
                    features,
                    roles=all_roles,
                    teams=all_teams,
                    edge_neighbors=edge_neighbors,
                    unit_vecs=unit_vecs,
                )[0]
                for b in blockers
            ]
            min_blk_dist = min((d for d in blk_scores if math.isfinite(d)), default=math.inf)

            accept_swap = False
            if cand_has_ocr:
                accept_swap = True
            elif (
                math.isfinite(min_blk_dist)
                and dec.best_distance + 0.015 < min_blk_dist
                and cand_obs >= max_blk_obs
            ):
                accept_swap = True
            elif (
                cand_obs >= 2 * sum_blk_obs
                and max_blk_obs <= 15
                and dec.best_distance <= matcher.high_confidence_distance + _EPS
            ):
                accept_swap = True
            elif not math.isfinite(min_blk_dist) and cand_obs >= max_blk_obs:
                accept_swap = True

            if accept_swap:
                dist_gain = (
                    (dec.best_distance - min_blk_dist) if math.isfinite(min_blk_dist) else -0.5
                )
                priority = (0 if cand_has_ocr else 1, round(dist_gain, 6), -cand_obs, cand_sid, pid)
                swap_proposals.append((priority, cand_sid, pid, blockers, dec))

    if swap_proposals:
        swap_proposals.sort(key=lambda item: item[0])
        used_cands: set[str] = set()
        used_blks: set[str] = set()
        for _, cand_sid, pid, blockers, dec in swap_proposals:
            if cand_sid in used_cands or any(
                b in used_blks or assignments.get(b) != pid for b in blockers
            ):
                continue
            if any(
                base_engine.pair_relation(cand_sid, ps) != "clear"
                for ps in player_segments[pid]
                if ps not in blockers
            ):
                continue
            for b in blockers:
                assignments.pop(b, None)
                if b in player_segments[pid]:
                    player_segments[pid].remove(b)
                old_b_dec = decisions[b]
                decisions[b] = replace(
                    old_b_dec,
                    outcome=DecisionOutcome.INSUFFICIENT,
                    target_player_id=None,
                    evidence={
                        **old_b_dec.evidence,
                        "reassessment": "global_swap_2opt_eviction",
                        "evicted_from_player_id": pid,
                        "replaced_by_segment_id": cand_sid,
                    },
                )
                used_blks.add(b)
            assignments[cand_sid] = pid
            player_segments[pid].append(cand_sid)
            decisions[cand_sid] = replace(
                dec,
                evidence={**dec.evidence, "global_swap_2opt_relieved": blockers},
            )
            used_cands.add(cand_sid)
            any_changed = True
        if any_changed:
            refresh_gallery_fn()

    # Part B: Cross-profile pairwise 2-opt swap on non-anchor borderline segments.
    active_pids = sorted(pid for pid, p in gallery.items() if p.status == "active")
    borderline: list[tuple[str, str, float]] = []
    for sid, pid in sorted(assignments.items()):
        if sid in transitions or pid not in gallery:
            continue
        player = gallery[pid]
        if player.status != "active" or len(player_segments[pid]) <= 2:
            continue
        if player.confirmed_jersey_number is not None and _has_matching_ocr(
            features[sid], player.confirmed_jersey_number
        ):
            continue
        curr_d = _raw_proto_dist(sid, player, exclude_sids=(sid,))
        if math.isfinite(curr_d) and curr_d > 0.115:
            borderline.append((sid, pid, curr_d))

    pair_swaps: list[
        tuple[tuple[float, str, str], str, str, str, str, IncrementalDecision, IncrementalDecision]
    ] = []
    for idx_a, (s_a, pid_a, curr_a) in enumerate(borderline):
        feat_a = features[s_a]
        for s_b, pid_b, curr_b in borderline[idx_a + 1 :]:
            if pid_a == pid_b:
                continue
            p_a, p_b = gallery[pid_a], gallery[pid_b]
            alt_a = _raw_proto_dist(s_a, p_b, exclude_sids=(s_b,))
            alt_b = _raw_proto_dist(s_b, p_a, exclude_sids=(s_a,))
            if (
                not math.isfinite(alt_a)
                or not math.isfinite(alt_b)
                or alt_a > matcher.high_confidence_distance + _EPS
                or alt_b > matcher.high_confidence_distance + _EPS
                or alt_a + alt_b + 0.030 >= curr_a + curr_b
            ):
                continue
            if any(
                base_engine.pair_relation(s_a, ps) != "clear"
                for ps in player_segments[pid_b]
                if ps != s_b
            ) or any(
                base_engine.pair_relation(s_b, ps) != "clear"
                for ps in player_segments[pid_a]
                if ps != s_a
            ):
                continue

            held_a = replace(
                p_a, prototypes=tuple(pr for pr in p_a.prototypes if pr.feature.segment_id != s_a)
            )
            held_b = replace(
                p_b, prototypes=tuple(pr for pr in p_b.prototypes if pr.feature.segment_id != s_b)
            )
            if not held_a.prototypes or not held_b.prototypes:
                continue
            held_assign = {k: v for k, v in assignments.items() if k not in {s_a, s_b}}
            held_gal = tuple(
                held_a if p.player_id == pid_a else (held_b if p.player_id == pid_b else p)
                for p in gallery.values()
            )
            eng = base_engine.with_player_assignments(held_assign)
            rev += 1
            plan_a = matcher.plan(
                [feat_a],
                held_gal,
                segments=canonical_segments,
                batch_id="canonical-2opt-pair-a",
                from_revision=rev,
                player_assignments=held_assign,
                engine=eng,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            dec_a = plan_a.decisions[0]
            if dec_a.outcome != DecisionOutcome.MATCHED_EXISTING or dec_a.target_player_id != pid_b:
                continue
            rev += 1
            plan_b = matcher.plan(
                [features[s_b]],
                held_gal,
                segments=canonical_segments,
                batch_id="canonical-2opt-pair-b",
                from_revision=rev,
                player_assignments=held_assign,
                engine=eng,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            dec_b = plan_b.decisions[0]
            if dec_b.outcome != DecisionOutcome.MATCHED_EXISTING or dec_b.target_player_id != pid_a:
                continue
            joint_delta = (dec_a.best_distance + dec_b.best_distance) - (curr_a + curr_b)
            if joint_delta < -0.030:
                pair_swaps.append(
                    ((round(joint_delta, 6), s_a, s_b), s_a, s_b, pid_a, pid_b, dec_a, dec_b)
                )

    if pair_swaps:
        pair_swaps.sort(key=lambda item: item[0])
        swapped_sids: set[str] = set()
        pair_changed = False
        for _, s_a, s_b, pid_a, pid_b, dec_a, dec_b in pair_swaps:
            if s_a in swapped_sids or s_b in swapped_sids:
                continue
            if assignments.get(s_a) != pid_a or assignments.get(s_b) != pid_b:
                continue
            if s_a in player_segments[pid_a]:
                player_segments[pid_a].remove(s_a)
            if s_b in player_segments[pid_b]:
                player_segments[pid_b].remove(s_b)
            player_segments[pid_b].append(s_a)
            player_segments[pid_a].append(s_b)
            assignments[s_a] = pid_b
            assignments[s_b] = pid_a
            decisions[s_a] = replace(
                dec_a, evidence={**dec_a.evidence, "reassessment": "global_swap_2opt_pair"}
            )
            decisions[s_b] = replace(
                dec_b, evidence={**dec_b.evidence, "reassessment": "global_swap_2opt_pair"}
            )
            swapped_sids.update((s_a, s_b))
            pair_changed = True
        if pair_changed:
            any_changed = True
            refresh_gallery_fn()

    return any_changed, rev


def _cluster_residual_long_tracks(
    canonical_segments: Sequence[TrackletSegment],
    features: Mapping[str, DualStreamFeature],
    matcher: IncrementalMatcher,
    *,
    base_engine: SpatioTemporalConstraintEngine,
    assignments: dict[str, str],
    player_segments: dict[str, list[str]],
    gallery: dict[str, PlayerProfile],
    decisions: dict[str, IncrementalDecision],
    isolated_sids: set[str],
    all_roles: Mapping[str, str],
    all_teams: Mapping[str, str],
    use_dual_witness: bool,
    effective_track_a: int,
    unit_vecs: Mapping[str, np.ndarray],
    num_clips: int,
    rev: int,
) -> tuple[bool, int]:
    """Deterministically cluster residual high-quality unassigned long tracks into separated profiles."""
    segs_by_id = base_engine.segments_by_id
    residual_sids = sorted(
        sid
        for sid, dec in decisions.items()
        if sid not in assignments
        and sid not in isolated_sids
        and dec.outcome == DecisionOutcome.INSUFFICIENT
        and matcher._segment_obs_count(sid, base_engine) >= 18
        and features[sid].appearance.quality_score >= 0.65
        and not matcher._is_single_frame_unconfirmed(sid, features[sid], base_engine)
        and (
            sid not in all_roles
            or str(all_roles.get(sid, "")).lower() not in {"unknown", "unknown_role"}
        )
    )
    if len(residual_sids) < 2:
        return False, rev

    def _norm_role(sid: str) -> str:
        r = str(all_roles.get(sid, "player")).lower()
        return "player" if r in {"", "unknown", "unknown_role"} else r

    def _norm_team(sid: str) -> str:
        t = str(all_teams.get(sid, "UNKNOWN")).upper()
        return "UNKNOWN" if t in {"", "NONE"} else t

    def _pair_ok_and_dist(a: str, b: str) -> float | None:
        fa, fb = features[a], features[b]
        if fa.appearance.model_name != fb.appearance.model_name:
            return None
        if base_engine.pair_relation(a, b) != "clear":
            return None
        if _norm_role(a) != _norm_role(b):
            return None
        ta, tb = _norm_team(a), _norm_team(b)
        na, nb = _jersey(fa), _jersey(fb)
        same_num = na is not None and na == nb
        if ta != "UNKNOWN" and tb != "UNKNOWN" and ta != tb:
            return None
        if ((ta == "UNKNOWN") ^ (tb == "UNKNOWN")) and not same_num:
            return None
        if na is not None and nb is not None and na != nb:
            return None
        if na is not None and _has_blocking_stray_votes(fb, na):
            return None
        if nb is not None and _has_blocking_stray_votes(fa, nb):
            return None
        ua, ub = unit_vecs.get(a), unit_vecs.get(b)
        if ua is None or ub is None or ua.shape != ub.shape:
            return None
        d = max(0.0, min(2.0, 1.0 - float(np.dot(ua, ub))))
        if (
            na is not None
            and nb is not None
            and na == nb
            and fa.jersey is not None
            and fb.jersey is not None
            and fa.jersey.confidence >= 0.8
            and fb.jersey.confidence >= 0.8
            and d <= matcher.jersey_discount_raw_cap
            and matcher._jersey_discount_teams_agree(base_engine, a, b, all_teams)
        ):
            d *= _MATCHING_NUMBER_DISTANCE_FACTOR
        max_allow = (
            0.125
            if (num_clips >= 20 and not same_num)
            else (0.115 if (ta == "UNKNOWN" and tb == "UNKNOWN" and not same_num) else 0.145)
        )
        return d if d <= max_allow + _EPS else None

    pair_dists: dict[tuple[str, str], float] = {}
    for i, a in enumerate(residual_sids):
        for b in residual_sids[i + 1 :]:
            d = _pair_ok_and_dist(a, b)
            if d is not None:
                pair_dists[(a, b)] = d

    if not pair_dists:
        return False, rev

    clusters: list[tuple[str, ...]] = [(sid,) for sid in residual_sids]

    def _can_merge(ca: tuple[str, ...], cb: tuple[str, ...]) -> float | None:
        max_d = 0.0
        for u in ca:
            for v in cb:
                key = (u, v) if u < v else (v, u)
                d = pair_dists.get(key)
                if d is None:
                    return None
                if d > max_d:
                    max_d = d
        combined = ca + cb
        teams_known = {_norm_team(s) for s in combined} - {"UNKNOWN"}
        if len(teams_known) > 1:
            return None
        strong_votes = {
            int(k)
            for s in combined
            if features[s].jersey is not None and features[s].jersey.votes
            for k, v in features[s].jersey.votes.items()
            if float(v) >= 2.5 and str(k).isdigit()
        }
        if len(strong_votes) > 1:
            return None
        return max_d

    while len(clusters) >= 2:
        best_merge: tuple[float, int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                md = _can_merge(clusters[i], clusters[j])
                if md is None:
                    continue
                if best_merge is None or (md, clusters[i][0], clusters[j][0]) < (
                    best_merge[0],
                    clusters[best_merge[1]][0],
                    clusters[best_merge[2]][0],
                ):
                    best_merge = (md, i, j)
        if best_merge is None:
            break
        _, i, j = best_merge
        merged = tuple(sorted(clusters[i] + clusters[j]))
        clusters = [c for idx, c in enumerate(clusters) if idx not in {i, j}]
        clusters.append(merged)
        clusters.sort(key=lambda c: c[0])

    # Build occupied (role, team, jersey) domain and check separation against active gallery.
    eng_live = base_engine.with_player_assignments(assignments)
    occupied_domains: set[tuple[str, str, int]] = set()
    active_gallery = sorted(
        (p for p in gallery.values() if p.status == "active"), key=lambda p: p.player_id
    )
    for gp in active_gallery:
        pr, pt = _profile_role_and_team(gp, assignments, eng_live, all_roles, all_teams)
        for num in observed_numbers(gp, assignments, features, player_to_segments=player_segments):
            occupied_domains.add((pr, pt, num))

    existing_ids = set(gallery.keys())
    created_any = False
    for members in sorted(clusters, key=lambda c: c[0]):
        if len(members) < 2:
            continue
        vids = {segs_by_id[s].video_id for s in members}
        nums = sorted({_jersey(features[s]) for s in members} - {None})
        if len(nums) > 1:
            continue
        c_num = nums[0] if nums else None
        roles_c = {_norm_role(s) for s in members}
        c_role = "referee" if roles_c == {"referee"} else "player"
        teams_known = {_norm_team(s) for s in members} - {"UNKNOWN"}
        c_team = next(iter(teams_known)) if len(teams_known) == 1 else "UNKNOWN"
        total_obs = sum(matcher._segment_obs_count(s, base_engine) for s in members)
        mean_q = sum(features[s].appearance.quality_score for s in members) / len(members)

        if c_num is not None:
            req_vids = effective_track_a if num_clips < 20 else max(effective_track_a, 2)
            if len(vids) < req_vids or _is_number_occupied(c_num, c_role, c_team, occupied_domains):
                continue
        else:
            if all_teams and c_role == "player" and c_team == "UNKNOWN":
                continue
            has_occupied_vote = any(
                float(v) >= 1.0 and _is_number_occupied(int(k), c_role, c_team, occupied_domains)
                for ms in members
                if features[ms].jersey and features[ms].jersey.votes
                for k, v in features[ms].jersey.votes.items()
                if str(k).isdigit()
            )
            if has_occupied_vote:
                continue
            req_vids = 6 if num_clips >= 20 else 2
            req_obs = 180 if num_clips >= 20 else 90
            req_q = 0.72 if num_clips >= 20 else 0.70
            if len(vids) < req_vids or total_obs < req_obs or mean_q < req_q:
                continue

        # Must be separated from every unconflicting compatible existing active profile.
        sep_thresh = 0.16 if (num_clips >= 20 and c_num is None) else 0.135
        separated_from_existing = True
        for gp in active_gallery:
            gr, gt = _profile_role_and_team(gp, assignments, eng_live, all_roles, all_teams)
            if gr == "referee" and c_role == "player" or gr == "player" and c_role == "referee":
                continue
            if gt != "UNKNOWN" and c_team != "UNKNOWN" and gt != c_team:
                continue
            has_conflict = any(
                base_engine.pair_relation(ms, ps) == "conflict"
                for ms in members
                for ps in player_segments.get(gp.player_id, ())
            )
            if has_conflict:
                continue
            min_d_gp = min(
                (
                    max(
                        0.0,
                        min(
                            2.0,
                            1.0 - float(np.dot(unit_vecs[ms], unit_vecs[pr.feature.segment_id])),
                        ),
                    )
                    for ms in members
                    for pr in gp.prototypes
                    if ms in unit_vecs
                    and pr.feature.segment_id in unit_vecs
                    and unit_vecs[ms].shape == unit_vecs[pr.feature.segment_id].shape
                ),
                default=math.inf,
            )
            if min_d_gp <= sep_thresh + _EPS:
                separated_from_existing = False
                break
        if not separated_from_existing:
            continue

        rev += 1
        pid = _stable_id("player", "canonical-residual-cluster", rev, members)
        while pid in existing_ids:
            rev += 1
            pid = _stable_id("player", "canonical-residual-cluster", rev, members)
        existing_ids.add(pid)
        if c_num is not None:
            occupied_domains.add((c_role, c_team, c_num))

        display = (
            f"{c_num}号{'裁判' if c_role == 'referee' else '球员'}"
            if c_num is not None
            else (f"未命名裁判_{pid[:8]}" if c_role == "referee" else f"未命名球员_{pid[:8]}")
        )
        stub = PlayerProfile(pid, display, c_num, (), "active", rev)
        protos = select_canonical_prototypes(
            stub,
            members,
            features,
            max_prototypes=matcher.max_prototypes,
            min_quality=matcher.min_quality,
            min_prototype_weight=matcher.min_prototype_weight,
            transition_segments=isolated_sids,
            segments_by_id=segs_by_id,
            all_roles=all_roles,
            all_teams=all_teams,
            assignments=assignments,
            player_to_segments=player_segments,
            prototype_factory=matcher._prototype,
            revision=rev,
        )
        if not protos:
            continue
        new_player = PlayerProfile(pid, display, c_num, protos, "active", rev)
        gallery[pid] = new_player
        active_gallery.append(new_player)
        for ms in members:
            assignments[ms] = pid
            player_segments.setdefault(pid, []).append(ms)
            old_dec = decisions[ms]
            decisions[ms] = replace(
                old_dec,
                outcome=DecisionOutcome.CREATED_NEW,
                target_player_id=None,
                best_distance=0.0,
                evidence={
                    **old_dec.evidence,
                    "reason": "residual_constrained_cluster",
                    "new_player_id": pid,
                    "support_segments": list(members),
                    "support_video_ids": sorted(vids),
                },
            )
        created_any = True

    return created_any, rev


def recompute_canonical(
    segments: Sequence[TrackletSegment],
    features: Mapping[str, DualStreamFeature],
    matcher: IncrementalMatcher,
    *,
    base_engine: SpatioTemporalConstraintEngine | None = None,
    transition_segments: Collection[str] | None = None,
    roles: Mapping[str, str] | None = None,
    teams: Mapping[str, str] | None = None,
    require_dual_witness: bool | None = None,
) -> tuple[dict[str, str], dict[str, PlayerProfile], dict[str, IncrementalDecision]]:
    """Deterministic Canonical Recompute on the global cumulative evidence.

    Orders accumulated segments in a canonical deterministic view:
    (numeric/natural video_id ASC, start_frame ASC, local_track_id ASC, segment_id ASC).
    Executes a deterministic joint allocation baseline, ensuring partition
    congruence (100%) regardless of batch arrival order.
    """
    canonical_segments = sorted(
        segments,
        key=lambda s: (
            (0, int(s.video_id)) if s.video_id.isdigit() else (1, s.video_id),
            s.start_frame,
            s.local_track_id,
            s.segment_id,
        ),
    )

    canonical_clips: list[str] = []
    clip_to_segments: dict[str, list[TrackletSegment]] = defaultdict(list)
    for s in canonical_segments:
        if s.video_id not in clip_to_segments:
            canonical_clips.append(s.video_id)
        clip_to_segments[s.video_id].append(s)

    all_roles = {**matcher.roles, **dict(roles or {})}
    all_teams = {**matcher.teams, **dict(teams or {})}
    use_dual_witness = (
        matcher.require_dual_witness if require_dual_witness is None else bool(require_dual_witness)
    )

    transitions = set(matcher.transition_segments) | set(transition_segments or ())

    if base_engine is None:
        base_engine = SpatioTemporalConstraintEngine(
            segments=canonical_segments,
            roles=all_roles,
            teams=all_teams,
            transition_segments=transitions,
        )
    else:
        base_engine = base_engine.with_roles_and_teams(
            all_roles, all_teams
        ).with_transition_segments(transitions)

    assignments: dict[str, str] = {}
    decisions: dict[str, IncrementalDecision] = {}
    gallery: dict[str, PlayerProfile] = {}
    player_segments: dict[str, list[str]] = defaultdict(list)

    def _apply_plan(plan: IncrementalPlan, current_rev: int) -> bool:
        changed = bool(plan.new_players)
        for dec in plan.decisions:
            if dec.segment_id in transitions:
                decisions[dec.segment_id] = IncrementalDecision(
                    dec.segment_id,
                    DecisionOutcome.INSUFFICIENT,
                    None,
                    math.inf,
                    0.0,
                    {
                        "snapshot_revision": current_rev,
                        "reason": "transition_segment_isolated",
                        "is_transition": True,
                    },
                )
                if dec.segment_id in assignments:
                    old_p = assignments.pop(dec.segment_id)
                    if dec.segment_id in player_segments[old_p]:
                        player_segments[old_p].remove(dec.segment_id)
                    changed = True
                continue
            decisions[dec.segment_id] = dec
            if dec.outcome == DecisionOutcome.MATCHED_EXISTING:
                if assignments.get(dec.segment_id) != dec.target_player_id:
                    changed = True
                assignments[dec.segment_id] = dec.target_player_id
                if dec.segment_id not in player_segments[dec.target_player_id]:
                    player_segments[dec.target_player_id].append(dec.segment_id)
            elif dec.outcome == DecisionOutcome.CREATED_NEW:
                pid = dec.evidence["new_player_id"]
                assignments[dec.segment_id] = pid
                if dec.segment_id not in player_segments[pid]:
                    player_segments[pid].append(dec.segment_id)
                changed = True
            else:
                if dec.segment_id in assignments:
                    old_p = assignments.pop(dec.segment_id)
                    if dec.segment_id in player_segments[old_p]:
                        player_segments[old_p].remove(dec.segment_id)
                    changed = True
        for p in plan.new_players:
            gallery[p.player_id] = p
        return changed

    def _refresh_gallery() -> None:
        # Active gallery dynamic regeneration with tightened prototype admission:
        # Strictly exclude transition segments and conflicting segments.
        # Prioritize confirmed jersey numbers and verified clean segments.
        for pid, player in list(gallery.items()):
            assigned = player_segments[pid]
            if not assigned:
                continue
            protos = select_canonical_prototypes(
                player,
                assigned,
                features,
                max_prototypes=matcher.max_prototypes,
                min_quality=matcher.min_quality,
                min_prototype_weight=matcher.min_prototype_weight,
                transition_segments=transitions,
                segments_by_id=base_engine.segments_by_id,
                all_roles=all_roles,
                all_teams=all_teams,
                assignments=assignments,
                player_to_segments=player_segments,
                prototype_factory=matcher._prototype,
                revision=player.created_at_revision,
            )
            gallery[pid] = PlayerProfile(
                player.player_id,
                player.display_name,
                player.confirmed_jersey_number,
                protos,
                player.status,
                player.created_at_revision,
            )

    unit_vecs: dict[str, np.ndarray] = {}
    for sid_k, feat_v in features.items():
        arr = np.asarray(feat_v.appearance.vector, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        unit_vecs[sid_k] = arr / nrm if nrm > 0 else arr

    duplicate_shadows = _find_duplicate_shadow_segments(
        canonical_segments,
        features,
        unit_vecs=unit_vecs,
        roles=all_roles,
        teams=all_teams,
        transitions=transitions,
    )
    for trans_sid in sorted(transitions & features.keys()):
        decisions[trans_sid] = IncrementalDecision(
            trans_sid,
            DecisionOutcome.INSUFFICIENT,
            None,
            math.inf,
            0.0,
            {
                "snapshot_revision": 0,
                "reason": "transition_segment_isolated",
                "is_transition": True,
            },
        )
    for shadow_sid, master_sid in sorted(duplicate_shadows.items()):
        decisions[shadow_sid] = IncrementalDecision(
            shadow_sid,
            DecisionOutcome.INSUFFICIENT,
            None,
            math.inf,
            0.0,
            {
                "snapshot_revision": 0,
                "reason": "duplicate_box_suppressed",
                "master_segment_id": master_sid,
            },
        )
    isolated_sids = transitions | duplicate_shadows.keys()

    edge_neighbors: dict[str, set[str]] = defaultdict(set)
    for ea, eb in getattr(base_engine, "_segment_edges", ()):
        edge_neighbors[ea].add(eb)
        edge_neighbors[eb].add(ea)

    rev = 0
    num_clips = len(canonical_clips)
    effective_track_a = (
        matcher.min_track_a_videos
        if matcher.min_track_a_videos is not None
        else (3 if num_clips >= 50 else (2 if num_clips >= 20 else 1))
    )
    pending_rescan_interval = 1 if num_clips <= 20 else 16
    # Two-pass canonical build (for multi-witness multi-clip corpora >= 20 clips):
    # Pass 1: Discover and consolidate all OCR-confirmed segments across the corpus first so early
    # unnumbered segments (e.g. clip 45 #2) do not greedily match a wrong teammate before the true
    # identity is established in a later clip.
    use_two_pass = use_dual_witness and num_clips >= 20
    if use_two_pass:
        for clip in canonical_clips:
            anchored_features = [
                features[s.segment_id]
                for s in clip_to_segments[clip]
                if _jersey(features[s.segment_id]) is not None and s.segment_id not in isolated_sids
            ]
            if not anchored_features:
                continue
            engine = base_engine.with_player_assignments(assignments)
            plan = matcher.plan(
                anchored_features,
                tuple(gallery.values()),
                segments=canonical_segments,
                batch_id=f"canonical-anchor-{clip}",
                from_revision=rev,
                player_assignments=assignments,
                engine=engine,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            rev += 1
            _apply_plan(plan, rev)
            _refresh_gallery()

    # Pass 2: Match remaining segments per clip, prioritizing higher-evidence/longer segments first
    # on multi-clip two-pass runs while preserving chronological segment order on smaller tests.
    for clip_idx, clip in enumerate(canonical_clips):
        clip_segments = [
            s
            for s in clip_to_segments[clip]
            if s.segment_id not in assignments and s.segment_id not in isolated_sids
        ]
        if use_two_pass:
            clip_segments.sort(
                key=lambda s: (
                    0 if _jersey(features[s.segment_id]) is not None else 1,
                    -s.observation_count,
                    -max(
                        (
                            features[s.segment_id].jersey.votes
                            if features[s.segment_id].jersey is not None
                            and features[s.segment_id].jersey.votes
                            else {}
                        ).values(),
                        default=0.0,
                    ),
                    s.start_frame,
                    s.local_track_id,
                    s.segment_id,
                )
            )
        clip_sid_set = {s.segment_id for s in clip_to_segments[clip]}
        clip_features = [features[s.segment_id] for s in clip_segments]

        engine = base_engine.with_player_assignments(assignments)
        should_scan_pending = (
            pending_rescan_interval == 1
            or (clip_idx + 1) % pending_rescan_interval == 0
            or clip_idx == num_clips - 1
        )
        pending_features = (
            [
                features[sid]
                for sid, dec in sorted(decisions.items())
                if dec.outcome == DecisionOutcome.INSUFFICIENT
                and sid not in clip_sid_set
                and sid not in isolated_sids
            ]
            if should_scan_pending
            else []
        )

        plan = matcher.plan(
            clip_features,
            tuple(gallery.values()),
            segments=canonical_segments,
            batch_id=f"canonical-{clip}",
            from_revision=rev,
            pending_features=pending_features,
            player_assignments=assignments,
            engine=engine,
            feature_index=features,
            transition_segments=transitions,
            roles=all_roles,
            teams=all_teams,
            require_dual_witness=use_dual_witness,
            _track_a_min_videos=effective_track_a,
            _unit_vecs=unit_vecs,
            _skip_validation=True,
            _total_known_videos=num_clips,
            _edge_neighbors=edge_neighbors,
        )
        rev += 1
        _apply_plan(plan, rev)
        _refresh_gallery()

    # Deterministic final pending convergence sweep for large clip counts so pending
    # segments can match identities created/expanded in the final periodic window.
    if pending_rescan_interval > 1:
        for sweep_idx in range(3):
            remaining_pending = [
                features[sid]
                for sid, dec in sorted(decisions.items())
                if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in isolated_sids
            ]
            if not remaining_pending:
                break
            engine = base_engine.with_player_assignments(assignments)
            sweep_plan = matcher.plan(
                (),
                tuple(gallery.values()),
                segments=canonical_segments,
                batch_id=f"canonical-pending-sweep-{sweep_idx}",
                from_revision=rev,
                pending_features=remaining_pending,
                player_assignments=assignments,
                engine=engine,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            rev += 1
            sweep_changed = _apply_plan(sweep_plan, rev)
            _refresh_gallery()
            if not sweep_changed:
                break

    # Canonical leave-one-out refinement across the global cumulative view (fast single-player holdout)
    loo_engine = base_engine.with_player_assignments(assignments)
    live_p2s: dict[str, set[str]] = {
        pid: set(sids) for pid, sids in loo_engine.player_to_segments.items()
    }
    active_gallery = sorted(
        (p for p in gallery.values() if p.status == "active"), key=lambda p: p.player_id
    )
    live_bank = matcher._build_exemplar_bank(
        active_gallery,
        loo_engine,
        features,
        transitions,
        all_roles,
        all_teams,
        assignments,
        unit_vecs=unit_vecs,
    )
    domains_by_pid: dict[str, list[tuple[str, str, int]]] = {}
    for gp in gallery.values():
        pr, pt = _profile_role_and_team(gp, assignments, loo_engine, all_roles, all_teams)
        domains_by_pid[gp.player_id] = [
            (pr, pt, num)
            for num in observed_numbers(gp, assignments, features, player_to_segments=live_p2s)
        ]

    def _clone_eng_with(p2s_map: dict[str, set[str]], assign_map: dict[str, str]):
        cloned = object.__new__(base_engine.__class__)
        cloned.__dict__.update(base_engine.__dict__)
        cloned.player_assignments = assign_map
        cloned.player_to_segments = p2s_map
        return cloned

    def _refresh_live_pid(target_id: str) -> None:
        gp = gallery.get(target_id)
        if gp is None:
            return
        tmp_eng = _clone_eng_with(live_p2s, assignments)
        if gp.status == "active":
            live_bank.update(
                matcher._build_exemplar_bank(
                    [gp],
                    tmp_eng,
                    features,
                    transitions,
                    all_roles,
                    all_teams,
                    assignments,
                    unit_vecs=unit_vecs,
                )
            )
        pr, pt = _profile_role_and_team(gp, assignments, tmp_eng, all_roles, all_teams)
        domains_by_pid[target_id] = [
            (pr, pt, num)
            for num in observed_numbers(gp, assignments, features, player_to_segments=live_p2s)
        ]

    loo_changed = False
    for sid, old_owner in sorted(list(assignments.items())):
        if sid in transitions:
            continue
        old_player = gallery.get(old_owner)
        held_out_old = (
            replace(
                old_player,
                prototypes=tuple(
                    proto for proto in old_player.prototypes if proto.feature.segment_id != sid
                ),
            )
            if old_player is not None
            else None
        )
        held_out_gallery = tuple(
            held_out_old if (p.player_id == old_owner and held_out_old is not None) else p
            for p in gallery.values()
        )
        held_out_assignments = {k: v for k, v in assignments.items() if k != sid}
        held_p2s = dict(live_p2s)
        if old_owner in held_p2s:
            held_p2s[old_owner] = held_p2s[old_owner] - {sid}
        eng = _clone_eng_with(held_p2s, held_out_assignments)
        held_bank = dict(live_bank)
        if held_out_old is not None and held_out_old.status == "active":
            held_bank.update(
                matcher._build_exemplar_bank(
                    [held_out_old],
                    eng,
                    features,
                    transitions,
                    all_roles,
                    all_teams,
                    held_out_assignments,
                    unit_vecs=unit_vecs,
                )
            )
        held_domains = [
            dom for pid_k, doms in domains_by_pid.items() if pid_k != old_owner for dom in doms
        ]
        if held_out_old is not None:
            pr, pt = _profile_role_and_team(
                held_out_old, held_out_assignments, eng, all_roles, all_teams
            )
            for num in observed_numbers(
                held_out_old, held_out_assignments, features, player_to_segments=held_p2s
            ):
                held_domains.append((pr, pt, num))

        review = matcher.plan(
            [features[sid]],
            held_out_gallery,
            segments=canonical_segments,
            batch_id="canonical-loo",
            from_revision=rev,
            player_assignments=held_out_assignments,
            engine=eng,
            feature_index=features,
            transition_segments=transitions,
            roles=all_roles,
            teams=all_teams,
            require_dual_witness=use_dual_witness,
            _track_a_min_videos=effective_track_a,
            _unit_vecs=unit_vecs,
            _precomputed_bank=held_bank,
            _skip_validation=True,
            _total_known_videos=num_clips,
            _precomputed_domains=held_domains,
            _edge_neighbors=edge_neighbors,
        )
        dec = review.decisions[0]
        remaining_protos = (
            [p for p in old_player.prototypes if p.feature.segment_id != sid] if old_player else []
        )
        if dec.outcome == DecisionOutcome.MATCHED_EXISTING:
            new_owner = dec.target_player_id
            if new_owner != old_owner:
                old_score = dec.evidence.get("player_scores", {}).get(old_owner, {})
                old_dist = old_score.get("distance")
                if (
                    isinstance(old_dist, (int, float))
                    and math.isfinite(old_dist)
                    and len(remaining_protos) >= 1
                ):
                    if old_dist - dec.best_distance < matcher.competitive_margin:
                        continue
                if sid in player_segments[old_owner]:
                    player_segments[old_owner].remove(sid)
                assignments[sid] = new_owner
                player_segments[new_owner].append(sid)
                decisions[sid] = dec
                live_p2s.setdefault(old_owner, set()).discard(sid)
                live_p2s.setdefault(new_owner, set()).add(sid)
                _refresh_live_pid(old_owner)
                _refresh_live_pid(new_owner)
                loo_changed = True
        elif (
            old_player is not None
            and old_player.confirmed_jersey_number is not None
            and len(remaining_protos) >= 1
        ):
            sid_feat = features[sid]
            old_has_ocr = _jersey(
                sid_feat
            ) == old_player.confirmed_jersey_number or _has_matching_ocr(
                sid_feat, old_player.confirmed_jersey_number
            )
            if not old_has_ocr:
                old_score = dec.evidence.get("player_scores", {}).get(old_owner, {})
                old_dist = old_score.get("distance")
                old_blocked = old_score.get("blocked_by")
                reason = dec.evidence.get("reason")
                if (
                    old_blocked is not None
                    or not isinstance(old_dist, (int, float))
                    or not math.isfinite(old_dist)
                    or old_dist > matcher.distance_threshold + _EPS
                    or reason
                    in {"dual_witness_required_for_pure_appearance", "insufficient_evidence"}
                ):
                    if sid in player_segments[old_owner]:
                        player_segments[old_owner].remove(sid)
                    assignments.pop(sid, None)
                    decisions[sid] = replace(
                        dec,
                        evidence={
                            **dec.evidence,
                            "reassessment": "canonical_loo_demotion",
                            "previous_player_id": old_owner,
                        },
                    )
                    live_p2s.setdefault(old_owner, set()).discard(sid)
                    _refresh_live_pid(old_owner)
                    loo_changed = True

    if loo_changed:
        _refresh_gallery()
        remaining_pending = [
            features[sid]
            for sid, dec in sorted(decisions.items())
            if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in isolated_sids
        ]
        if remaining_pending:
            engine = base_engine.with_player_assignments(assignments)
            sweep_plan = matcher.plan(
                (),
                tuple(gallery.values()),
                segments=canonical_segments,
                batch_id="canonical-post-loo-sweep",
                from_revision=rev,
                pending_features=remaining_pending,
                player_assignments=assignments,
                engine=engine,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            rev += 1
            if _apply_plan(sweep_plan, rev):
                _refresh_gallery()

    swap_changed, rev = _global_swap_2opt(
        canonical_segments,
        features,
        matcher,
        base_engine=base_engine,
        assignments=assignments,
        player_segments=player_segments,
        gallery=gallery,
        decisions=decisions,
        isolated_sids=isolated_sids,
        transitions=transitions,
        all_roles=all_roles,
        all_teams=all_teams,
        use_dual_witness=use_dual_witness,
        effective_track_a=effective_track_a,
        unit_vecs=unit_vecs,
        num_clips=num_clips,
        edge_neighbors=edge_neighbors,
        rev=rev,
        refresh_gallery_fn=_refresh_gallery,
    )
    if swap_changed:
        remaining_after_swap = [
            features[sid]
            for sid, dec in sorted(decisions.items())
            if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in isolated_sids
        ]
        if remaining_after_swap and gallery:
            engine = base_engine.with_player_assignments(assignments)
            post_swap_plan = matcher.plan(
                (),
                tuple(gallery.values()),
                segments=canonical_segments,
                batch_id="canonical-post-swap-sweep",
                from_revision=rev,
                pending_features=remaining_after_swap,
                player_assignments=assignments,
                engine=engine,
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
                _unit_vecs=unit_vecs,
                _skip_validation=True,
                _total_known_videos=num_clips,
                _edge_neighbors=edge_neighbors,
            )
            rev += 1
            if _apply_plan(post_swap_plan, rev):
                _refresh_gallery()

    from app.identity.consolidation import (
        consolidate_canonical_gallery,
        prune_orphaned_unnamed_stubs,
    )

    assignments, gallery, decisions = consolidate_canonical_gallery(
        canonical_segments,
        features,
        assignments,
        gallery,
        decisions,
        matcher=matcher,
        revision=rev,
        transition_segments=transitions,
        roles=all_roles,
        teams=all_teams,
        prune_orphans=False,
        enforce_semantic_cannot_link=True,
    )
    player_segments.clear()
    for _sid, _pid in assignments.items():
        player_segments[_pid].append(_sid)

    cluster_changed, rev = _cluster_residual_long_tracks(
        canonical_segments,
        features,
        matcher,
        base_engine=base_engine,
        assignments=assignments,
        player_segments=player_segments,
        gallery=gallery,
        decisions=decisions,
        isolated_sids=isolated_sids,
        all_roles=all_roles,
        all_teams=all_teams,
        use_dual_witness=use_dual_witness,
        effective_track_a=effective_track_a,
        unit_vecs=unit_vecs,
        num_clips=num_clips,
        rev=rev,
    )

    remaining_pending_post_consolidation = [
        features[sid]
        for sid, dec in sorted(decisions.items())
        if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in isolated_sids
    ]
    if remaining_pending_post_consolidation and gallery:
        eng_post = base_engine.with_player_assignments(assignments)
        post_plan = matcher.plan(
            (),
            tuple(gallery.values()),
            segments=canonical_segments,
            batch_id="canonical-post-consolidation-sweep",
            from_revision=rev,
            pending_features=remaining_pending_post_consolidation,
            player_assignments=assignments,
            engine=eng_post,
            feature_index=features,
            transition_segments=transitions,
            roles=all_roles,
            teams=all_teams,
            require_dual_witness=use_dual_witness,
            _track_a_min_videos=effective_track_a,
            _unit_vecs=unit_vecs,
            _skip_validation=True,
            _total_known_videos=num_clips,
            _edge_neighbors=edge_neighbors,
        )
        rev += 1
        for _d in post_plan.decisions:
            if _d.outcome == DecisionOutcome.MATCHED_EXISTING and _d.target_player_id in gallery:
                assignments[_d.segment_id] = _d.target_player_id
                if _d.segment_id not in player_segments.setdefault(_d.target_player_id, []):
                    player_segments[_d.target_player_id].append(_d.segment_id)
                decisions[_d.segment_id] = _d
    if cluster_changed:
        _refresh_gallery()

    assignments, gallery, decisions = prune_orphaned_unnamed_stubs(
        canonical_segments,
        assignments,
        gallery,
        decisions,
        matcher=matcher,
    )

    if matcher.include_block_reasons:
        # Diagnose the final frozen state without applying another plan. Some
        # canonical sweeps retain an older pending decision, or discard a new
        # proposal: distinguish that stopping rule from a current match gate.
        pending = [
            features[sid]
            for sid, d in sorted(decisions.items())
            if d.outcome == DecisionOutcome.INSUFFICIENT and sid not in isolated_sids
        ]
        probe = (
            matcher.plan(
                pending,
                tuple(gallery.values()),
                segments=canonical_segments,
                batch_id="diagnostic-final-snapshot",
                from_revision=rev,
                player_assignments=assignments,
                engine=base_engine.with_player_assignments(assignments),
                feature_index=features,
                transition_segments=transitions,
                roles=all_roles,
                teams=all_teams,
                require_dual_witness=use_dual_witness,
                _track_a_min_videos=effective_track_a,
            )
            if pending
            else None
        )
        final = {d.segment_id: d for d in probe.decisions} if probe else {}
        for sid, decision in list(decisions.items()):
            if decision.outcome != DecisionOutcome.INSUFFICIENT:
                # Later canonical swaps may promote an earlier pending row.
                # Diagnostics belong only to the final insufficient outcome.
                decisions[sid] = replace(
                    decision,
                    evidence={
                        k: v
                        for k, v in decision.evidence.items()
                        if k not in {"blocked_by", "candidate_block_reasons"}
                    },
                )
                continue
            current = final.get(sid)
            blocks = (
                list(current.evidence["blocked_by"])
                if current is not None and current.outcome == DecisionOutcome.INSUFFICIENT
                else ["canonical_convergence"]
                if current is not None
                else ["admission"]
            )
            decisions[sid] = replace(
                decision,
                evidence={
                    **decision.evidence,
                    "blocked_by": blocks,
                    "candidate_block_reasons": current.evidence.get("candidate_block_reasons", {})
                    if current is not None
                    else {},
                    "block_reasons_snapshot": "final_canonical_gallery_read_only_probe",
                    "diagnostic_probe_outcome": current.outcome.value
                    if current is not None
                    else None,
                },
            )

    return assignments, gallery, decisions
