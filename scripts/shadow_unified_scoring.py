"""Shadow-score one frozen gallery with the unified P4 decision layer.

This script never writes to the database and never changes a production
decision.  It rebuilds the L0 evidence packet from an existing dual-stream
snapshot, scores every stored segment against every active profile, and
compares the unified decision with the legacy decision that is already in the
database.

The first run is a calibration baseline, not an acceptance run: profile
distance statistics are estimated from the stored prototypes, and context
(unseen gap, witness history) is intentionally conservative.

Usage:
    python scripts/shadow_unified_scoring.py \
        --database path/to/player-library.sqlite3 \
        --match-id 20250501_LAL_MIN \
        --out var/p4-shadow/test10.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from app.features.segment_evidence import ScoredLabel, SegmentEvidence, State, unknown_label
from app.identity.decision_policy import UNIFIED_POLICY
from app.identity.matching import PlayerProfile
from app.identity.scoring import (
    Action,
    AdmissionEvidence,
    CandidateContext,
    ProfileStats,
    decide,
    score_segment,
)
from app.identity.witness import independent_witness_count
from app.storage.database import connect
from app.storage.dual_stream import read_dual_stream_snapshot


def _unit(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("appearance vector is not finite")
    return array / norm


def _label(value: str | None, family: str) -> ScoredLabel:
    if value in {"player", "referee", "LAL", "MIN"}:
        return ScoredLabel(value, 1.0, State.CONFIRMED, reason=f"snapshot_{family}")
    return unknown_label(family)


def _majority(values: list[str | None], fallback: str = "unknown") -> str:
    counts = Counter(value for value in values if value)
    if not counts:
        return fallback
    return counts.most_common(1)[0][0]


def _profile_stats(
    player: PlayerProfile,
    snapshot: Any,
    global_mu: float,
    global_sigma: float,
) -> ProfileStats:
    vectors = [_unit(proto.feature.appearance.vector) for proto in player.prototypes]
    if not vectors:
        raise ValueError(f"profile {player.player_id} has no prototypes")
    center = _unit(np.mean(vectors, axis=0))
    if len(vectors) >= 2:
        within = [1.0 - float(np.dot(vector, center)) for vector in vectors]
        mu = float(np.mean(within))
        sigma = float(np.std(within))
    else:
        mu, sigma = global_mu, global_sigma
    segment_ids = [proto.feature.segment_id for proto in player.prototypes]
    team = _majority([snapshot.teams.get(sid) for sid in segment_ids])
    role = _majority([snapshot.roles.get(sid) for sid in segment_ids], fallback="player")
    return ProfileStats(
        person_id=player.player_id,
        appearance_512=center,
        distance_mu=mu,
        distance_sigma=max(sigma, 0.02),
        jersey_number=player.confirmed_jersey_number,
        jersey_conf=1.0 if player.confirmed_jersey_number is not None else 0.0,
        team=_label(team, "team"),
        role=_label(role, "role"),
        support=len(vectors),
    )


def _segment_evidence(
    segment: Any,
    feature: Any,
    snapshot: Any,
) -> SegmentEvidence:
    vector = _unit(feature.appearance.vector)
    jersey = feature.jersey
    roles = snapshot.roles.get(segment.segment_id)
    teams = snapshot.teams.get(segment.segment_id)
    return SegmentEvidence(
        segment_id=segment.segment_id,
        video_id=segment.video_id,
        t0=segment.start_time_s,
        t1=segment.end_time_s,
        appearance_768=vector,
        appearance_512=vector,
        quality=float(feature.appearance.quality_score),
        n_crops=len(segment.observations),
        jersey_number=None if jersey is None else jersey.number,
        jersey_conf=0.0 if jersey is None else float(jersey.confidence),
        role=(_label(roles, "role"),) if roles else (),
        team=(_label(teams, "team"),) if teams else (),
        meta={"source": "dual_stream_snapshot"},
    )


def _global_distance_stats(profiles: list[ProfileStats]) -> tuple[float, float]:
    values = [profile.distance_mu for profile in profiles if profile.support >= 2]
    if not values:
        return 0.45, 0.12
    return float(np.median(values)), max(float(np.std(values)), 0.02)


def _same_clip(player: PlayerProfile, video_id: str) -> bool:
    return any(proto.feature.segment_id.split("_", 1)[0] == video_id for proto in player.prototypes)


def _track_key(segment_id: str) -> tuple[str, str] | None:
    parts = segment_id.split("_")
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _witness_map(segments: list[Any]) -> dict[str, int]:
    """Count temporal witnesses for every segment from its own track.

    A segment cannot borrow witnesses from an unrelated track: that would be an
    unproven identity link.  Within one ``(video, track)``, split sub-segments
    that overlap or sit closer than 3 s are one witness; genuinely separate time
    blocks count separately.  Cross-clip witnesses require a track link this
    snapshot does not contain, so they are deliberately not invented.
    """
    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for segment in segments:
        key = _track_key(segment.segment_id)
        if key is not None:
            groups[key].append(segment)
    counts: dict[str, int] = {}
    for members in groups.values():
        count = independent_witness_count(members)
        for member in members:
            counts[member.segment_id] = count
    return counts


def _admission(feature: Any, segment: Any) -> AdmissionEvidence:
    jersey = feature.jersey
    return AdmissionEvidence(
        jersey_number=None if jersey is None else jersey.number,
        jersey_conf=0.0 if jersey is None else float(jersey.confidence),
        appearance_quality=float(feature.appearance.quality_score),
        n_crops=len(segment.observations),
        duration_s=max(0.0, float(segment.end_time_s - segment.start_time_s)),
    )


def shadow(database: Path, match_id: str) -> dict[str, Any]:
    with connect(database) as connection:
        snapshot = read_dual_stream_snapshot(connection, match_id)
        active = [player for player in snapshot.players if player.status == "active"]
        if not active:
            raise ValueError("no active profiles in snapshot")
        provisional = [_profile_stats(player, snapshot, 0.45, 0.12) for player in active]
        global_mu, global_sigma = _global_distance_stats(provisional)
        profiles = {
            player.player_id: _profile_stats(player, snapshot, global_mu, global_sigma)
            for player in active
        }

        witnesses_by_segment = _witness_map(snapshot.segments)
        rows = []
        for segment in snapshot.segments:
            decision = snapshot.decisions.get(segment.segment_id)
            if decision is None:
                continue
            feature = snapshot.features.get(segment.segment_id)
            if feature is None:
                continue
            evidence = _segment_evidence(segment, feature, snapshot)
            scores = {
                player_id: score_segment(
                    evidence,
                    profile,
                    CandidateContext(
                        same_clip=_same_clip(
                            next(p for p in active if p.player_id == player_id),
                            segment.video_id,
                        )
                    ),
                    UNIFIED_POLICY,
                )
                for player_id, profile in profiles.items()
            }
            witnesses = witnesses_by_segment.get(segment.segment_id, 1)
            admission = _admission(feature, segment)
            unified = decide(
                scores,
                witnesses=witnesses,
                admission=admission,
                policy=UNIFIED_POLICY,
            )
            unified_w1 = decide(
                scores,
                witnesses=1,
                admission=admission,
                policy=UNIFIED_POLICY,
            )
            legacy = decision.outcome.value
            legacy_player = decision.target_player_id
            if legacy == "matched_existing":
                if unified.action is Action.MATCHED and unified.person_id == legacy_player:
                    agreement = "same"
                elif unified.action is Action.MATCHED:
                    agreement = "other"
                else:
                    agreement = unified.action.value
            else:
                agreement = unified.action.value
            agreement_w1 = (
                "same"
                if legacy == "matched_existing"
                and unified_w1.action is Action.MATCHED
                and unified_w1.person_id == legacy_player
                else (
                    "other"
                    if legacy == "matched_existing" and unified_w1.action is Action.MATCHED
                    else unified_w1.action.value
                )
            )
            rows.append(
                {
                    "segment_id": segment.segment_id,
                    "legacy": legacy,
                    "legacy_player": legacy_player,
                    "unified": unified.action.value,
                    "unified_player": unified.person_id,
                    "unified_reason": unified.reason,
                    "score": unified.score,
                    "margin": unified.margin,
                    "witnesses": witnesses,
                    "admission_ok": admission.supports_new(UNIFIED_POLICY),
                    "admission": {
                        "jersey_number": admission.jersey_number,
                        "jersey_conf": admission.jersey_conf,
                        "appearance_quality": admission.appearance_quality,
                        "n_crops": admission.n_crops,
                        "duration_s": admission.duration_s,
                    },
                    "agreement": agreement,
                    "unified_w1": unified_w1.action.value,
                    "agreement_w1": agreement_w1,
                }
            )

    counts = Counter(row["agreement"] for row in rows)
    counts_w1 = Counter(row["agreement_w1"] for row in rows)
    by_legacy: dict[str, Counter[str]] = defaultdict(Counter)
    by_legacy_w1: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_legacy[row["legacy"]][row["agreement"]] += 1
        by_legacy_w1[row["legacy"]][row["agreement_w1"]] += 1
    witness_histogram = Counter(row["witnesses"] for row in rows)
    admission_blocked = sum(
        1
        for row in rows
        if row["unified"] == "pending"
        and row["witnesses"] >= UNIFIED_POLICY.new_requires_witnesses
        and not row["admission_ok"]
    )
    scores_by_agreement: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["score"] is not None and math.isfinite(row["score"]):
            scores_by_agreement[row["agreement"]].append(float(row["score"]))

    def quantiles(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        return {
            "n": int(array.size),
            "p10": float(np.quantile(array, 0.10)),
            "p50": float(np.quantile(array, 0.50)),
            "p90": float(np.quantile(array, 0.90)),
            "min": float(array.min()),
            "max": float(array.max()),
        }

    return {
        "schema": "p4-shadow-scoring-v1",
        "match_id": match_id,
        "database": str(database),
        "revision": snapshot.revision,
        "policy": {
            "accept": UNIFIED_POLICY.accept,
            "margin": UNIFIED_POLICY.margin,
            "reject": UNIFIED_POLICY.reject,
            "appearance_cap": UNIFIED_POLICY.appearance_cap,
        },
        "active_profiles": len(active),
        "segments": len(rows),
        "witness_histogram": dict(sorted(witness_histogram.items())),
        "admission_blocked_new": admission_blocked,
        "agreement": dict(counts),
        "agreement_witness1": dict(counts_w1),
        "by_legacy": {key: dict(value) for key, value in by_legacy.items()},
        "by_legacy_witness1": {key: dict(value) for key, value in by_legacy_w1.items()},
        "scores": {key: quantiles(value) for key, value in scores_by_agreement.items()},
        "rows": rows,
        "limitations": [
            "shadow only: no database writes and no production decision changes",
            "profile distance mu/sigma estimated from stored prototypes",
            "witnesses counted per (video, track) from real sub-segment time blocks; cross-clip links unavailable",
            "new is gated by jersey or appearance quality, so weak segments stay pending",
            "appearance vectors may be 768-d in this snapshot; scoring only needs a dot product",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = shadow(args.database, args.match_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps({key: result[key] for key in ("segments", "agreement", "by_legacy")}, indent=2)
    )


if __name__ == "__main__":
    main()
