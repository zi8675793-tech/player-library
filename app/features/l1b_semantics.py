"""L1b fine semantics: fuse L1a priors with the 768 view per segment.

L1a answers "what did the crop palette see"; L1b turns that into a segment-level
posterior using the immutable 768 vector and track-level consistency.  It never
reads the matcher, never changes a threshold, and never promotes model evidence
to CONFIRMED: team colour and role are at most PROBABLE.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.features.segment_evidence import (
    ScoredLabel,
    SegmentEvidence,
    State,
    unknown_label,
)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class L1aPrior:
    role: str = "unknown_role"
    role_confidence: float = 0.0
    team: str = "unknown"
    team_confidence: float = 0.0


@dataclass(frozen=True)
class TrackGeometry:
    """Cheap on-court proxy when no court homography is available."""

    y_ratio: float | None = None
    speed: float | None = None
    span_s: float | None = None


@dataclass(frozen=True)
class SegmentPosterior:
    segment_id: str
    role: ScoredLabel
    team: ScoredLabel
    on_court: ScoredLabel
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class L1bResult:
    posteriors: dict[str, SegmentPosterior]
    centroids: dict[str, np.ndarray]
    centroid_separation: float | None
    centroid_agreement: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "segments": len(self.posteriors),
            "centroids": sorted(self.centroids),
            "centroid_separation": self.centroid_separation,
            "centroid_agreement": self.centroid_agreement,
        }


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if norm <= 0:
        raise ValueError("cannot normalize a zero vector")
    return (vector / norm).astype(np.float32)


def build_team_centroids(
    evidence: Mapping[str, SegmentEvidence],
    l1a: Mapping[str, L1aPrior],
    *,
    min_confidence: float = 0.85,
) -> dict[str, np.ndarray]:
    """Average high-confidence L1a team segments in the 768 view."""
    buckets: dict[str, list[np.ndarray]] = {"TEAM_A": [], "TEAM_B": []}
    for segment_id, prior in l1a.items():
        item = evidence.get(segment_id)
        if item is None or prior.role != "player":
            continue
        if prior.team not in buckets or prior.team_confidence < min_confidence:
            continue
        buckets[prior.team].append(item.appearance_768.astype(np.float32))
    centroids = {}
    for team, vectors in buckets.items():
        if vectors:
            centroids[team] = _normalize(np.mean(np.stack(vectors), axis=0))
    return centroids


def _centroid_agreement(
    evidence: Mapping[str, SegmentEvidence],
    l1a: Mapping[str, L1aPrior],
    centroids: Mapping[str, np.ndarray],
    *,
    min_confidence: float = 0.85,
) -> float | None:
    if len(centroids) < 2:
        return None
    correct = total = 0
    for segment_id, prior in l1a.items():
        item = evidence.get(segment_id)
        if item is None or prior.role != "player" or prior.team not in centroids:
            continue
        if prior.team_confidence < min_confidence:
            continue
        sims = {
            team: float(np.dot(item.appearance_768, centroid))
            for team, centroid in centroids.items()
        }
        best = max(sims, key=sims.get)
        correct += int(best == prior.team)
        total += 1
    return round(correct / total, 4) if total else None


def _team_posterior(
    item: SegmentEvidence,
    prior: L1aPrior,
    centroids: Mapping[str, np.ndarray],
    *,
    prior_strength: float = 1.0,
    scale: float = 10.0,
    min_probability: float = 0.62,
) -> tuple[ScoredLabel, dict[str, float]]:
    sims = {
        team: float(np.dot(item.appearance_768, centroid)) for team, centroid in centroids.items()
    }
    if prior.team == "TEAM_A":
        prior_p = min(max(prior.team_confidence, 0.02), 0.98)
        logit = _logit(prior_p) * prior_strength
    elif prior.team == "TEAM_B":
        prior_p = min(max(prior.team_confidence, 0.02), 0.98)
        logit = -_logit(prior_p) * prior_strength
    else:
        prior_p = 0.5
        logit = 0.0
    if {"TEAM_A", "TEAM_B"} <= set(sims):
        logit += (sims["TEAM_A"] - sims["TEAM_B"]) * scale
    elif sims:
        logit += (max(sims.values()) - 0.5) * scale
    p_a = _sigmoid(logit)
    if p_a >= 0.5:
        label, p = "TEAM_A", p_a
    else:
        label, p = "TEAM_B", 1.0 - p_a
    margin = abs(p_a - 0.5) * 2
    if p < min_probability or not sims:
        return unknown_label("team"), {
            "p_team_a": round(p_a, 4),
            "sim_a": round(sims.get("TEAM_A", 0.0), 4),
            "sim_b": round(sims.get("TEAM_B", 0.0), 4),
            "reason": "weak_team_posterior",
        }
    # Team colour is model evidence, never CONFIRMED.
    return (
        ScoredLabel(label=label, p=float(min(p, 0.99)), state=State.PROBABLE, reason="l1b_fusion"),
        {
            "p_team_a": round(p_a, 4),
            "sim_a": round(sims.get("TEAM_A", 0.0), 4),
            "sim_b": round(sims.get("TEAM_B", 0.0), 4),
            "prior_p": round(prior_p, 4),
            "margin": round(margin, 4),
        },
    )


def _track_role_shares(
    evidence: Mapping[str, SegmentEvidence], l1a: Mapping[str, L1aPrior]
) -> dict[tuple[str, int], tuple[str, float]]:
    """Weighted majority role per track, using L1a confidence as weight."""
    buckets: dict[tuple[str, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for segment_id, item in evidence.items():
        prior = l1a.get(segment_id)
        if prior is None or prior.role == "unknown_role":
            continue
        track = item.meta.get("local_track_id")
        if track is None:
            track = segment_id.rsplit("_", 2)[1] if segment_id.count("_") >= 2 else "0"
        key = (item.video_id, int(track))
        buckets[key][prior.role] += max(prior.role_confidence, 0.01)
    result = {}
    for key, weights in buckets.items():
        total = sum(weights.values())
        role = max(weights, key=weights.get)
        result[key] = (role, weights[role] / total)
    return result


def _role_posterior(
    item: SegmentEvidence,
    prior: L1aPrior,
    track_role: tuple[str, float] | None,
) -> tuple[ScoredLabel, dict[str, Any]]:
    if prior.role not in {"player", "referee"} or prior.role_confidence <= 0:
        return unknown_label("role"), {"reason": "l1a_unknown_role"}
    p = float(prior.role_confidence)
    if track_role is not None:
        majority, share = track_role
        if majority == prior.role:
            p *= 0.5 + 0.5 * share
        elif prior.role == "referee":
            # A referee often crosses a player track (or the tracker swaps IDs).
            # Keep the referee as a downgraded candidate instead of erasing the
            # only low-chroma/striped evidence; it remains PROBABLE, never CONFIRMED.
            p *= 0.75
        else:
            p *= 0.25
    if prior.role == "player" and item.jersey_number is not None and item.jersey_conf >= 0.8:
        p = min(0.95, p + 0.08)
    if p < 0.55:
        return unknown_label("role"), {
            "reason": "inconsistent_track_role",
            "raw_p": round(p, 4),
        }
    return (
        ScoredLabel(
            label=prior.role,
            p=float(min(p, 0.95)),
            state=State.PROBABLE,
            reason="l1b_fusion",
        ),
        {"track_role": track_role, "raw_p": round(p, 4)},
    )


def _on_court_posterior(
    role: ScoredLabel,
    geometry: TrackGeometry | None,
) -> tuple[ScoredLabel, dict[str, Any]]:
    """Use motion/vertical position only as a weak on-court proxy.

    A court homography is not available, so the rule is deliberately
    conservative: a moving track or a footpoint in the lower frame is on court;
    a static track parked in the top band is bench/sideline; everything else
    stays UNKNOWN.
    """
    if role.state is State.UNKNOWN:
        return ScoredLabel("unknown", 0.0, State.UNKNOWN, reason="role_unknown"), {
            "reason": "role_unknown"
        }
    if geometry is None or geometry.y_ratio is None:
        return ScoredLabel("unknown", 0.0, State.UNKNOWN, reason="no_footpoint_geometry"), {
            "reason": "no_footpoint_geometry"
        }
    y_ratio = float(geometry.y_ratio)
    speed = float(geometry.speed or 0.0)
    span = float(geometry.span_s or 0.0)
    if y_ratio >= 0.42 or speed >= 0.15:
        return (
            ScoredLabel(
                label="on_court",
                p=0.80,
                state=State.PROBABLE,
                reason="motion_position_heuristic",
            ),
            {
                "y_ratio": round(y_ratio, 4),
                "speed": round(speed, 4),
                "heuristic": "lower_frame_or_moving",
            },
        )
    if span >= 1.0:
        return (
            ScoredLabel(
                label="off_court",
                p=0.70,
                state=State.PROBABLE,
                reason="static_top_band",
            ),
            {
                "y_ratio": round(y_ratio, 4),
                "speed": round(speed, 4),
                "heuristic": "static_top_band",
            },
        )
    return unknown_label("on_court"), {
        "y_ratio": round(y_ratio, 4),
        "speed": round(speed, 4),
        "reason": "short_static_track",
    }


def predict_l1b(
    evidence: Mapping[str, SegmentEvidence],
    l1a: Mapping[str, L1aPrior],
    *,
    geometry: Mapping[str, TrackGeometry] | None = None,
    prior_strength: float = 1.0,
    scale: float = 10.0,
    min_team_probability: float = 0.62,
) -> L1bResult:
    centroids = build_team_centroids(evidence, l1a)
    agreement = _centroid_agreement(evidence, l1a, centroids)
    track_roles = _track_role_shares(evidence, l1a)
    posteriors: dict[str, SegmentPosterior] = {}
    for segment_id in sorted(evidence):
        item = evidence[segment_id]
        prior = l1a.get(segment_id, L1aPrior())
        track = item.meta.get("local_track_id")
        if track is None:
            track = segment_id.rsplit("_", 2)[1] if segment_id.count("_") >= 2 else "0"
        track_role = track_roles.get((item.video_id, int(track)))
        role, role_details = _role_posterior(item, prior, track_role)
        on_court, court_details = _on_court_posterior(role, (geometry or {}).get(segment_id))
        team, team_details = _team_posterior(
            item,
            prior,
            centroids,
            prior_strength=prior_strength,
            scale=scale,
            min_probability=min_team_probability,
        )
        posteriors[segment_id] = SegmentPosterior(
            segment_id=segment_id,
            role=role,
            team=team,
            on_court=on_court,
            details={
                "role": role_details,
                "team": team_details,
                "on_court": court_details,
            },
        )
    separation = None
    if {"TEAM_A", "TEAM_B"} <= set(centroids):
        separation = round(1.0 - float(np.dot(centroids["TEAM_A"], centroids["TEAM_B"])), 4)
    return L1bResult(
        posteriors=posteriors,
        centroids=centroids,
        centroid_separation=separation,
        centroid_agreement=agreement,
    )
