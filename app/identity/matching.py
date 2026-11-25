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

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
)
from app.identity.constraints import SpatioTemporalConstraintEngine

_EPS = 1e-7  # Float32 embedding precision at inclusive distance/margin boundaries.
_VIEWS = {"frontal", "dorsal_with_number", "lateral", "generic"}
_COMPATIBLE_APPEARANCE_MAX_DISTANCE = (
    0.45  # Upper bound for compatible appearance to activate jersey number bonus.
)
_MATCHING_NUMBER_DISTANCE_FACTOR = (
    0.5  # Positive matching discount when confirmed jersey numbers agree.
)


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

    Segments with a high-confidence confirmed primary number (confidence >= 0.8) whose
    cumulative primary vote significantly outweighs any stray digit-disjoint vote
    (votes[num] >= 1.5 * max_stray_vote) are retained as valid prototypes.
    """
    if not (feature.jersey and feature.jersey.votes):
        return False
    target_digits = set(str(confirmed_number))
    stray_votes = [
        float(v)
        for k, v in feature.jersey.votes.items()
        if float(v) >= 0.7 and str(k).isdigit() and not (set(str(k)) & target_digits)
    ]
    if not stray_votes:
        return False
    num = _jersey(feature)
    if (
        num == confirmed_number
        and feature.jersey.confidence >= 0.8
        and float(feature.jersey.votes.get(num, 0.0)) >= 1.5 * max(stray_votes)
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
        or vector.shape != (512,)
        or vector.dtype != np.float32
        or not np.isfinite(vector).all()
        or not np.isclose(np.linalg.norm(vector.astype(np.float64)), 1, rtol=1e-4, atol=1e-5)
    ):
        raise ValueError("appearance must be a finite L2-normalized float32 (512,) vector")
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
    sim = float(np.dot(a, b))
    return max(0.0, min(2.0, 1.0 - sim))


def _stable_id(kind: str, *parts: Any) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps(["basketball-t2", kind, *parts])))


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
    ) -> None:
        _finite(distance_threshold, "distance_threshold", 0, 2)
        _finite(competitive_margin, "competitive_margin", 0.04, 2)
        _finite(min_quality, "min_quality", 0, 1)
        _finite(min_prototype_weight, "min_prototype_weight", 0, 1)
        if type(max_prototypes) is not int or max_prototypes < 2:
            raise ValueError("max_prototypes must be an integer >= 2")
        _finite(high_confidence_distance, "high_confidence_distance", 0, 2)
        _finite(high_confidence_margin, "high_confidence_margin", 0, 2)
        self.distance_threshold = float(distance_threshold)
        self.competitive_margin = float(competitive_margin)
        self.min_quality = float(min_quality)
        self.min_prototype_weight = float(min_prototype_weight)
        self.max_prototypes = max_prototypes
        self.high_confidence_distance = float(high_confidence_distance)
        self.high_confidence_margin = float(high_confidence_margin)
        self.transition_segments: set[str] = set(transition_segments or ())
        self.roles: dict[str, str] = dict(roles or {})
        self.teams: dict[str, str] = dict(teams or {})
        self.require_dual_witness: bool = bool(require_dual_witness)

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
            self.teams.update(teams)

    def register_roles(self, roles: Mapping[str, str]) -> None:
        """Register segment-level roles."""
        self.roles.update(roles)

    def register_teams(self, teams: Mapping[str, str]) -> None:
        """Register segment-level teams."""
        self.teams.update(teams)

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
            and raw_dist <= _COMPATIBLE_APPEARANCE_MAX_DISTANCE
        ):
            return raw_dist * _MATCHING_NUMBER_DISTANCE_FACTOR
        return raw_dist

    def _player_score(
        self,
        query: DualStreamFeature,
        player: PlayerProfile,
        engine: SpatioTemporalConstraintEngine,
        features: Mapping[str, DualStreamFeature] | None = None,
        roles: Mapping[str, str] | None = None,
        teams: Mapping[str, str] | None = None,
    ) -> tuple[float, str | None]:
        # Check all historical assignments AND all prototypes for cannot-link.
        if hasattr(engine, "player_to_segments"):
            history = set(engine.player_to_segments.get(player.player_id, ()))
        else:
            history = {
                sid for sid, pid in engine.player_assignments.items() if pid == player.player_id
            }
        history.update(proto.feature.segment_id for proto in player.prototypes)
        relations = [
            engine.pair_relation(query.segment_id, sid)
            for sid in sorted(history)
            if sid != query.segment_id
        ]
        if "conflict" in relations:
            return math.inf, "cannot_link"
        if "unresolved" in relations:
            return math.inf, "missing_history"

        # Explicit role hard cannot-link: referee vs player is an absolute physical impossibility (+inf)
        if self.roles or roles or "裁判" in player.display_name:
            active_roles = roles if roles is not None else self.roles
            q_role = str(active_roles.get(query.segment_id, "")).lower()
            player_roles = {
                str(active_roles.get(sid, "")).lower() for sid in history if active_roles.get(sid)
            }
            if "裁判" in player.display_name:
                player_roles.add("referee")
            if (q_role == "referee" and "player" in player_roles) or (
                q_role == "player" and "referee" in player_roles
            ):
                return math.inf, "role_conflict"

        # Explicit team hard cannot-link: distinct high-confidence team assignments (e.g. LAL vs MIN)
        if self.teams or teams:
            active_teams = teams if teams is not None else self.teams
            q_team = str(active_teams.get(query.segment_id, "")).upper()
            player_teams = {
                str(active_teams.get(sid, "")).upper() for sid in history if active_teams.get(sid)
            } - {"", "UNKNOWN", "NONE"}
            if (
                q_team
                and q_team not in {"", "UNKNOWN", "NONE"}
                and player_teams
                and any(t != q_team for t in player_teams)
            ):
                return math.inf, "team_conflict"

        # Compute minimum raw prototype distance to evaluate appearance affinity
        proto_raw_distances = []
        for proto in player.prototypes:
            if (
                proto.feature.segment_id != query.segment_id
                and proto.weight >= self.min_prototype_weight
            ):
                if (
                    query.appearance.model_name == proto.feature.appearance.model_name
                    and min(query.appearance.quality_score, proto.feature.appearance.quality_score)
                    >= self.min_quality
                    and engine.pair_relation(query.segment_id, proto.feature.segment_id) == "clear"
                ):
                    proto_raw_distances.append(_cosine(query, proto.feature))
        min_raw_dist = min(proto_raw_distances) if proto_raw_distances else math.inf

        known = observed_numbers(
            player,
            engine.player_assignments,
            features,
            exclude_segment=query.segment_id,
            player_to_segments=getattr(engine, "player_to_segments", None),
        )
        query_number = _jersey(query)
        # A partial digit can fit multiple full readings individually. Keep
        # the complete profile consistent before appearance or OCR weighting.
        if query_number is not None and _has_conflicting_numbers(known | {query_number}):
            return math.inf, "jersey_conflict"

        if query_number is not None and known and query_number not in known:
            return math.inf, "jersey_conflict"

        has_ocr_match = player.confirmed_jersey_number is not None and _has_matching_ocr(
            query, player.confirmed_jersey_number
        )

        # Digit-level physical veto: if player has a confirmed jersey number,
        # a query whose strong OCR votes (>=0.8) share ZERO digits with that number
        # is physically impossible (e.g. player 27 cannot be read as 10 or 14).
        if player.confirmed_jersey_number is not None and query.jersey and query.jersey.votes:
            target_digits = set(str(player.confirmed_jersey_number))
            strong_votes = {
                str(k)
                for k, v in query.jersey.votes.items()
                if v >= 0.8 and str(k).isdigit() and 1 <= len(str(k)) <= 2
            }
            if strong_votes and not any(set(k) & target_digits for k in strong_votes):
                if not (query_number is None and min_raw_dist <= 0.15):
                    return math.inf, "jersey_conflict"
            if _jersey(query) != player.confirmed_jersey_number and not has_ocr_match:
                if any(not (set(k) & target_digits) for k in strong_votes):
                    if not (query_number is None and min_raw_dist <= 0.15):
                        return math.inf, "jersey_conflict"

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
        distances = []
        for proto in player.prototypes:
            if (
                proto.feature.segment_id != query.segment_id
                and proto.weight > 0
                and proto.weight >= self.min_prototype_weight
            ):
                dist = self._pair_distance(query, proto.feature, engine)
                if (
                    match_number
                    and math.isfinite(dist)
                    and dist <= _COMPATIBLE_APPEARANCE_MAX_DISTANCE
                ):
                    raw = _cosine(query, proto.feature)
                    if abs(dist - raw) < 1e-6:
                        dist = dist * _MATCHING_NUMBER_DISTANCE_FACTOR
                distances.append(dist)
        best = min(distances, default=math.inf)
        return best, None if math.isfinite(best) else "no_comparable_prototype"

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
        profiles = self._profiles(players, from_revision)
        queries: dict[str, DualStreamFeature] = {}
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
            engine = (
                engine.with_roles_and_teams(all_roles, all_teams)
                .with_transition_segments(all_transitions)
                .with_player_assignments(assignments)
            )
        if not queries.keys() <= engine.segments_by_id.keys():
            raise ValueError("Missing segment metadata for a candidate/pending feature")
        decisions: dict[str, IncrementalDecision] = {}
        eligible: set[str] = set()
        player_to_segs = getattr(engine, "player_to_segments", None)
        player_domains: list[tuple[str, str, int]] = []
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

            scores = {
                player.player_id: self._player_score(
                    query, player, engine, feature_index, roles=all_roles, teams=all_teams
                )
                for player in profiles
            }
            ranked = sorted(
                (distance, pid) for pid, (distance, _) in scores.items() if math.isfinite(distance)
            )
            best = ranked[0][0] if ranked else math.inf
            target_pid = ranked[0][1] if ranked else None
            target_player = profile_by_id.get(target_pid) if target_pid else None
            if (
                ranked
                and target_player is not None
                and target_player.confirmed_jersey_number is not None
                and profile_seg_counts.get(target_pid, 0) >= 5
            ):
                # Prevent tiny <=3-segment unnamed fragments from blocking established numbered profiles.
                competing = [
                    (d, pid)
                    for d, pid in ranked[1:]
                    if not (
                        profile_by_id[pid].confirmed_jersey_number is None
                        and profile_seg_counts.get(pid, 0) <= 3
                    )
                ]
                margin = competing[0][0] - best if competing else math.inf
            else:
                margin = (ranked[1][0] - best if len(ranked) > 1 else math.inf) if ranked else 0.0
            quality_ok = query.appearance.quality_score >= self.min_quality
            if best <= self.high_confidence_distance + _EPS:
                required_margin = self.high_confidence_margin
                margin_ok = margin + _EPS >= self.high_confidence_margin
                distance_ok = True
            elif best <= self.distance_threshold + _EPS:
                required_margin = self.competitive_margin
                margin_ok = margin + _EPS >= self.competitive_margin
                distance_ok = True
            else:
                required_margin = self.competitive_margin
                margin_ok = False
                distance_ok = False

            matched = quality_ok and distance_ok and margin_ok

            # Unknown role/team guard: ambiguous candidates without confirmed matching OCR must not be proactively absorbed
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
                has_ocr_match = (
                    target_player.confirmed_jersey_number is not None
                    and _has_matching_ocr(query, target_player.confirmed_jersey_number)
                )
                # High-confidence appearance recovery for unknown-team samples:
                # If team is unknown but role is not ambiguous, appearance distance is strictly
                # in the high-confidence tier (best <= high_confidence_distance), and the sample
                # possesses supporting identity evidence (matching/candidate OCR or unnumbered profile
                # with high quality).
                has_supporting_evidence = False
                if target_player.confirmed_jersey_number is not None:
                    target_num = target_player.confirmed_jersey_number
                    if query.jersey is not None:
                        has_supporting_evidence = query.jersey.number == target_num or bool(
                            query.jersey.votes and target_num in query.jersey.votes
                        )
                else:
                    has_supporting_evidence = (
                        query.appearance.quality_score >= 0.70 and _jersey(query) is None
                    )

                has_high_confidence_recovery = (
                    is_ambiguous_team
                    and not is_ambiguous_role
                    and best <= self.high_confidence_distance + _EPS
                    and has_supporting_evidence
                )

                # Narrow recovery channel for team=unknown into mature (>=5 seg) numbered profiles
                # without conflicting OCR, with strict best<=0.14, margin>=0.05, and tight dual witness.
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
                has_narrow_unknown_team_recovery = False
                if (
                    not has_high_confidence_recovery
                    and is_ambiguous_team
                    and not is_ambiguous_role
                    and q_role_valid
                    and target_player.confirmed_jersey_number is not None
                    and profile_seg_counts.get(target_pid, 0) >= 5
                    and not has_conflicting_ocr
                    and best <= 0.14 + _EPS
                    and margin + _EPS >= 0.05
                ):
                    tight_witness_diag = self._evaluate_dual_witness(
                        query,
                        target_player,
                        engine,
                        all_transitions,
                        all_roles,
                        all_teams,
                        witness_distance_threshold=min(
                            self.distance_threshold, self.high_confidence_distance
                        ),
                    )
                    has_narrow_unknown_team_recovery = bool(
                        tight_witness_diag.get("dual_witness_satisfied")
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

            # Extremely short / single-frame segment guard:
            # Segments with <= 1 observation (or single-frame) without a track-confirmed
            # jersey number must not be proactively auto-merged; they must remain deferred.
            short_segment_reason = None
            if matched:
                q_seg = engine.segments_by_id.get(sid)
                if q_seg is not None:
                    obs_count = q_seg.observation_count or len(q_seg.observations or ())
                    if (
                        obs_count == 0
                        and q_seg.start_frame is not None
                        and q_seg.end_frame is not None
                    ):
                        obs_count = q_seg.end_frame - q_seg.start_frame + 1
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
                    if is_single_frame and not has_conf_num:
                        matched = False
                        short_segment_reason = "single_frame_unconfirmed_deferred"

            # Dual independent witness admission mechanism for low-evidence / pure appearance cross-video matches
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
                            | {
                                s
                                for s, pid in engine.player_assignments.items()
                                if pid == target_pid
                            }
                        )
                    }
                    is_cross_video = (
                        q_vid is not None and player_vids and (q_vid not in player_vids)
                    )
                    if is_cross_video or len(player_vids) > 1:
                        # Cross-video pure-appearance matching requires at least 2 active prototypes
                        # from distinct historical videos (vid1 != vid2 != q_vid) that BOTH independently
                        # support the query within tightened distance threshold, and at least ONE
                        # supporting witness must be a credible anchor (confirmed jersey number).
                        witness_diagnostics = self._evaluate_dual_witness(
                            query,
                            target_player,
                            engine,
                            all_transitions,
                            all_roles,
                            all_teams,
                            witness_distance_threshold=min(
                                self.distance_threshold, self.high_confidence_distance
                            ),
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
            if witness_diagnostics is not None:
                evidence["witness_diagnostics"] = witness_diagnostics
            decisions[sid] = IncrementalDecision(
                sid,
                DecisionOutcome.MATCHED_EXISTING if matched else DecisionOutcome.INSUFFICIENT,
                ranked[0][1] if matched else None,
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
        batch_engine = (
            engine.with_player_assignments({**engine.player_assignments, **matched_in_batch})
            if matched_in_batch
            else engine
        )
        for sid, dec in decisions.items():
            if sid in all_transitions:
                continue
            if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in eligible:
                q = queries[sid]
                q_s = engine.segments_by_id.get(sid)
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
                            q, player, batch_engine, feature_index, roles=all_roles, teams=all_teams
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
        for proto in target_player.prototypes:
            proto_sid = proto.feature.segment_id
            if (
                proto_sid == sid
                or proto_sid in all_transitions
                or proto.weight < self.min_prototype_weight
                or proto.feature.appearance.quality_score < self.min_quality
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

            if p_seg is not None:
                obs_cnt = p_seg.observation_count or len(p_seg.observations or ())
                if obs_cnt == 0 and p_seg.start_frame is not None and p_seg.end_frame is not None:
                    obs_cnt = p_seg.end_frame - p_seg.start_frame + 1
                has_proto_num = _jersey(proto.feature) is not None or (
                    proto.feature.jersey is not None
                    and proto.feature.jersey.number is not None
                    and proto.feature.jersey.confidence >= 0.8
                )
                if obs_cnt < 2 and not has_proto_num:
                    continue

            if engine.pair_relation(sid, proto_sid) != "clear":
                continue

            p_role = str(all_roles.get(proto_sid, "")).lower()
            q_role = str(all_roles.get(sid, "")).lower()
            if (p_role == "referee" and q_role == "player") or (
                p_role == "player" and q_role == "referee"
            ):
                continue

            p_team = str(all_teams.get(proto_sid, "")).upper()
            q_team = str(all_teams.get(sid, "")).upper()
            if (
                p_team
                and q_team
                and p_team not in {"", "UNKNOWN", "NONE"}
                and q_team not in {"", "UNKNOWN", "NONE"}
                and p_team != q_team
            ):
                continue

            dist = self._pair_distance(query, proto.feature, engine)
            if not math.isfinite(dist) or dist > witness_distance_threshold + _EPS:
                continue

            proto_num = _jersey(proto.feature)
            has_high_conf_ocr = (
                proto.feature.jersey is not None
                and proto.feature.jersey.number is not None
                and proto.feature.jersey.confidence >= 0.8
                and bool(proto.feature.jersey.votes.get(proto.feature.jersey.number, 0.0) >= 0.8)
            )
            anchor_num = (
                proto_num
                if proto_num is not None
                else (proto.feature.jersey.number if has_high_conf_ocr else None)
            )
            is_credible_anchor = False
            if anchor_num is not None:
                if target_player.confirmed_jersey_number is not None:
                    if anchor_num == target_player.confirmed_jersey_number:
                        is_credible_anchor = True
                else:
                    is_credible_anchor = True

            supporting_vids.add(p_vid)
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
                    "quality_score": round(float(proto.feature.appearance.quality_score), 4),
                    "jersey_number": anchor_num,
                }
            )

        has_two_witnesses = len(supporting_vids) >= 2
        has_credible_anchor = any(w["is_credible_anchor"] for w in valid_witnesses)
        dual_witness_satisfied = has_two_witnesses and has_credible_anchor
        diag: dict[str, Any] = {
            "witnesses": valid_witnesses,
            "supporting_sources_count": len(supporting_vids),
            "credible_anchor_found": has_credible_anchor,
            "dual_witness_satisfied": dual_witness_satisfied,
        }
        if not dual_witness_satisfied:
            diag["failure_reason"] = (
                "no_supporting_credible_anchor"
                if not has_credible_anchor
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
    ) -> list[PlayerProfile]:
        occupied = set(occupied_numbers or ())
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
                        _COMPATIBLE_APPEARANCE_MAX_DISTANCE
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

            # Spatio-temporal Cannot-Link physical safety across all pairs in members
            if any(
                engine.pair_relation(a, b) != "clear"
                for i, a in enumerate(members)
                for b in members[i + 1 :]
            ):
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
                if not (len(videos) >= 1 and quality_ok and number_available):
                    unassigned.remove(seed)
                    continue
                track_a_triggered = True
            else:
                # Track B: No-number pure appearance clustering
                has_legible = any(
                    queries[sid].jersey
                    and queries[sid].jersey.legible
                    and queries[sid].jersey.votes
                    for sid in members
                )
                max_d = max(
                    (
                        distances[tuple(sorted((a, b)))]
                        for i, a in enumerate(members)
                        for b in members[i + 1 :]
                    ),
                    default=0.0,
                )
                min_track_b_videos = 3 if use_dual_witness else 2
                max_track_b_distance = 0.16 if use_dual_witness else 0.20
                if (
                    len(videos) < min_track_b_videos
                    or max_d > max_track_b_distance + _EPS
                    or has_legible
                ):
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

            def is_clean_canonical(sid: str, _player: PlayerProfile = player) -> bool:
                if sid in transitions:
                    return False
                f = features.get(sid)
                if (
                    f is None
                    or f.appearance.quality_score <= 0
                    or f.appearance.quality_score
                    < max(matcher.min_quality, matcher.min_prototype_weight)
                ):
                    return False
                num = _jersey(f)
                if _player.confirmed_jersey_number is not None:
                    if num is not None and num != _player.confirmed_jersey_number:
                        return False
                    if _has_blocking_stray_votes(f, _player.confirmed_jersey_number):
                        return False
                elif num is not None:
                    known = observed_numbers(
                        _player,
                        assignments,
                        features,
                        exclude_segment=sid,
                        player_to_segments=player_segments,
                    )
                    if known and num not in known:
                        return False
                seg = base_engine.segments_by_id.get(sid)
                if seg is not None:
                    obs = seg.observation_count or len(seg.observations or ())
                    if obs == 0 and seg.start_frame is not None and seg.end_frame is not None:
                        obs = seg.end_frame - seg.start_frame + 1
                    has_conf = _jersey(f) is not None or (
                        f.jersey is not None
                        and f.jersey.number is not None
                        and f.jersey.confidence >= 0.8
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
                    p_is_ref = "裁判" in _player.display_name or any(
                        str(all_roles.get(p.feature.segment_id, "")).lower() == "referee"
                        for p in _player.prototypes
                    )
                    if p_is_ref and sid_role == "player":
                        return False
                    if not p_is_ref and sid_role == "referee":
                        return False
                if all_teams:
                    sid_team = str(all_teams.get(sid, "")).upper()
                    if sid_team in {"UNKNOWN", "NONE"}:
                        return False
                    p_teams = {
                        str(all_teams.get(p.feature.segment_id, "")).upper()
                        for p in _player.prototypes
                        if all_teams.get(p.feature.segment_id)
                    } - {"", "UNKNOWN", "NONE"}
                    if p_teams and sid_team and any(t != sid_team for t in p_teams):
                        return False
                return True

            clean_assigned = [sid for sid in assigned if is_clean_canonical(sid)]

            def canon_rank(sid: str, _player: PlayerProfile = player) -> tuple[Any, ...]:
                f = features[sid]
                num = _jersey(f)
                has_num = (
                    1
                    if (
                        _player.confirmed_jersey_number is not None
                        and num == _player.confirmed_jersey_number
                        and f.jersey is not None
                        and f.jersey.confidence >= 0.8
                    )
                    else (1 if num is not None else 0)
                )
                obs_cnt = (
                    base_engine.segments_by_id[sid].observation_count
                    if sid in base_engine.segments_by_id
                    else 0
                )
                return (-has_num, -obs_cnt, -f.appearance.quality_score, sid)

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
            other_ranked = [s for s in ranked if s not in set(confirmed_ranked)]

            chosen: list[str] = []
            used_videos: set[str] = set()

            for sid in confirmed_ranked:
                v = base_engine.segments_by_id[sid].video_id
                if v not in used_videos and len(chosen) < matcher.max_prototypes:
                    chosen.append(sid)
                    used_videos.add(v)
            for sid in confirmed_ranked:
                if sid not in chosen and len(chosen) < matcher.max_prototypes:
                    chosen.append(sid)

            for sid in other_ranked:
                v = base_engine.segments_by_id[sid].video_id
                if v not in used_videos and len(chosen) < matcher.max_prototypes:
                    chosen.append(sid)
                    used_videos.add(v)
            for sid in other_ranked:
                if sid not in chosen and len(chosen) < matcher.max_prototypes:
                    chosen.append(sid)

            # Safeguard: an assigned profile must never degenerate to 0 prototypes.
            if not chosen:
                fallback = [
                    sid
                    for sid in assigned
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

            protos = tuple(
                matcher._prototype(pid, features[sid], player.created_at_revision) for sid in chosen
            )
            if not protos and player.prototypes:
                protos = tuple(
                    p for p in player.prototypes if p.feature.segment_id not in transitions
                )
            gallery[pid] = PlayerProfile(
                player.player_id,
                player.display_name,
                player.confirmed_jersey_number,
                protos,
                player.status,
                player.created_at_revision,
            )

    rev = 0
    num_clips = len(canonical_clips)
    pending_rescan_interval = 1 if num_clips <= 20 else 16
    for clip_idx, clip in enumerate(canonical_clips):
        clip_segments = clip_to_segments[clip]
        clip_sid_set = {s.segment_id for s in clip_segments}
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
                if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in clip_sid_set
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
        )
        rev += 1
        _apply_plan(plan, rev)
        _refresh_gallery()

    # Deterministic final pending convergence sweep for large clip counts so pending
    # segments can match identities created/expanded in the final periodic window.
    if pending_rescan_interval > 1:
        for sweep_idx in range(2):
            remaining_pending = [
                features[sid]
                for sid, dec in sorted(decisions.items())
                if dec.outcome == DecisionOutcome.INSUFFICIENT and sid not in transitions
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
            )
            rev += 1
            sweep_changed = _apply_plan(sweep_plan, rev)
            _refresh_gallery()
            if not sweep_changed:
                break

    # Canonical leave-one-out refinement across the global cumulative view
    for sid, old_owner in sorted(list(assignments.items())):
        if sid in transitions:
            continue
        old_player = gallery.get(old_owner)
        held_out = tuple(
            replace(
                p,
                prototypes=tuple(
                    proto for proto in p.prototypes if proto.feature.segment_id != sid
                ),
            )
            for p in gallery.values()
        )
        held_out_assignments = {k: v for k, v in assignments.items() if k != sid}
        eng = base_engine.with_player_assignments(held_out_assignments)
        review = matcher.plan(
            [features[sid]],
            held_out,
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
        )
        dec = review.decisions[0]
        if dec.outcome == DecisionOutcome.MATCHED_EXISTING:
            new_owner = dec.target_player_id
            if new_owner != old_owner:
                remaining_protos = (
                    [p for p in old_player.prototypes if p.feature.segment_id != sid]
                    if old_player
                    else []
                )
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

    return assignments, gallery, decisions
