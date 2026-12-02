"""Per-match jersey appearance learning for the two relative team labels.

The model is learned game by game from good-quality upper-body *and* shorts
garment regions. It uses colour, fabric texture and garment-area coverage, and
never assumes a particular club palette (no "Lakers gold" / "Timberwolves navy"
priors). Each team keeps several prototypes so front/back views, home/away
variants and lighting changes do not collapse into one vector.

Design rules enforced here:

* Role and team are decided separately: this module only assigns a team to
  observations that were already read as a player.
* A segment's team is aggregated over several time points. When both team
  colours (or both roles) keep appearing inside one segment, the segment is
  flagged ``needs_resplit`` instead of being forced by majority vote.
* If both squads crowd into one cluster (or the two clusters are inseparable),
  the model is reported as ``collapsed`` with low reliability so the caller can
  downgrade confidence and defer team-dependent archiving.

The vocabulary is intentionally relative: ``TEAM_A`` / ``TEAM_B`` are stable
within a match because the label order is fixed at first fit and later batches
only update prototypes, never swap labels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.features.role_team import classify_role_from_crop, strip_scoreboard_overlay

__all__ = [
    "GarmentObservation",
    "MatchTeamModel",
    "SegmentSemantics",
    "TeamEvidence",
    "TeamPrototype",
    "classify_segment_semantics",
    "classify_team_from_observations",
    "detect_corpus_team_collapse",
    "extract_garment_observation",
    "learn_match_team_model",
    "low_luminance_team_labels",
    "role_team_records",
    "update_match_team_model",
]

_TEAM_A = "TEAM_A"
_TEAM_B = "TEAM_B"
_UNKNOWN = "unknown"

_MIN_VECTOR_DISTANCE = 1e-6
_DEFAULT_MIN_SAMPLES = 8
_MAX_PROTOTYPES_PER_TEAM = 3
_SPLIT_MIN_DISTANCE = 26.0
_MIN_PROTOTYPE_SUPPORT = 3


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


@dataclass(frozen=True, slots=True)
class GarmentObservation:
    """One crop's garment summary used for per-match team learning."""

    frame_idx: int
    torso_lab: tuple[float, float, float]
    shorts_lab: tuple[float, float, float] | None
    torso_coverage: float
    shorts_coverage: float
    texture: float
    chroma: float
    saturation: float
    value: float
    quality: float = 1.0

    def as_record(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "torso_lab": list(self.torso_lab),
            "shorts_lab": list(self.shorts_lab) if self.shorts_lab is not None else None,
            "torso_coverage": round(self.torso_coverage, 5),
            "shorts_coverage": round(self.shorts_coverage, 5),
            "texture": round(self.texture, 5),
            "chroma": round(self.chroma, 4),
            "saturation": round(self.saturation, 4),
            "value": round(self.value, 4),
            "quality": round(self.quality, 4),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> GarmentObservation | None:
        try:
            torso = tuple(float(x) for x in record["torso_lab"])
            if len(torso) != 3 or not all(math.isfinite(x) for x in torso):
                return None
            shorts_raw = record.get("shorts_lab")
            shorts = (
                tuple(float(x) for x in shorts_raw)
                if isinstance(shorts_raw, (list, tuple)) and len(shorts_raw) == 3
                else None
            )
            if shorts is not None and not all(math.isfinite(x) for x in shorts):
                shorts = None
            return cls(
                frame_idx=int(record.get("frame_idx", 0)),
                torso_lab=(torso[0], torso[1], torso[2]),
                shorts_lab=(shorts[0], shorts[1], shorts[2]) if shorts else None,
                torso_coverage=float(record.get("torso_coverage", 0.0)),
                shorts_coverage=float(record.get("shorts_coverage", 0.0)),
                texture=float(record.get("texture", 0.0)),
                chroma=float(record.get("chroma", 0.0)),
                saturation=float(record.get("saturation", 0.0)),
                value=float(record.get("value", 0.0)),
                quality=float(record.get("quality", 1.0)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def vector(self) -> tuple[float, ...]:
        torso_l, torso_a, torso_b = self.torso_lab
        if self.shorts_lab is not None:
            shorts_l, shorts_a, shorts_b = self.shorts_lab
        else:
            shorts_l, shorts_a, shorts_b = torso_l, torso_a, torso_b
        # L is compressed because a bright/dark split (white vs navy) is only one
        # of several cues; chroma carries most of the team separation.
        return (
            torso_l / 1.5,
            torso_a - 128.0,
            torso_b - 128.0,
            shorts_l / 2.0,
            (shorts_a - 128.0) * 0.7,
            (shorts_b - 128.0) * 0.7,
            self.texture * 30.0,
        )


@dataclass(frozen=True, slots=True)
class TeamPrototype:
    """One appearance prototype of a team (view / lighting variant)."""

    centroid: tuple[float, ...]
    count: int
    spread: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "centroid": [round(float(x), 4) for x in self.centroid],
            "count": int(self.count),
            "spread": round(float(self.spread), 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeamPrototype:
        return cls(
            centroid=tuple(float(x) for x in data["centroid"]),
            count=int(data.get("count", 0)),
            spread=float(data.get("spread", 0.0)),
        )

    def distance(self, vector: Sequence[float]) -> float:
        if len(vector) != len(self.centroid):
            return math.inf
        return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(self.centroid, vector)))


@dataclass(frozen=True, slots=True)
class MatchTeamModel:
    """Two-team jersey model learned from one match only."""

    labels: tuple[str, str]
    prototypes: tuple[tuple[TeamPrototype, ...], tuple[TeamPrototype, ...]]
    inter_team_distance: float
    reliability: float
    collapsed: bool
    reasons: tuple[str, ...]
    sample_count: int
    team_counts: tuple[int, int]
    accept_radius: float
    min_margin: float
    version: int = 1

    @property
    def usable(self) -> bool:
        return not self.collapsed and self.reliability >= 0.35

    def team_prototypes(self, label: str) -> tuple[TeamPrototype, ...]:
        index = self._label_index(label)
        return self.prototypes[index] if index is not None else ()

    def _label_index(self, label: str) -> int | None:
        upper = str(label or "").upper()
        if upper == self.labels[0]:
            return 0
        if upper == self.labels[1]:
            return 1
        return None

    def distances(self, vector: Sequence[float]) -> tuple[float, float]:
        return tuple(
            min((proto.distance(vector) for proto in team), default=math.inf)
            for team in self.prototypes
        )

    def low_luminance_labels(self) -> tuple[str, ...]:
        """Labels whose torso is dark; used to tighten thresholds generically."""
        labels = []
        for label, team in zip(self.labels, self.prototypes, strict=True):
            if not team:
                continue
            torso_l = float(np.median([proto.centroid[0] * 1.5 for proto in team]))
            if torso_l < 95.0:
                labels.append(label)
        return tuple(labels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": list(self.labels),
            "prototypes": [[proto.to_dict() for proto in team] for team in self.prototypes],
            "inter_team_distance": round(float(self.inter_team_distance), 4),
            "reliability": round(float(self.reliability), 4),
            "collapsed": bool(self.collapsed),
            "reasons": list(self.reasons),
            "sample_count": int(self.sample_count),
            "team_counts": [int(self.team_counts[0]), int(self.team_counts[1])],
            "accept_radius": round(float(self.accept_radius), 4),
            "min_margin": round(float(self.min_margin), 4),
            "version": int(self.version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MatchTeamModel:
        labels = tuple(str(x) for x in data["labels"])
        if len(labels) != 2:
            raise ValueError("team model needs exactly two labels")
        prototypes = tuple(
            tuple(TeamPrototype.from_dict(item) for item in team) for team in data["prototypes"]
        )
        if len(prototypes) != 2:
            raise ValueError("team model needs exactly two prototype sets")
        counts = tuple(int(x) for x in data.get("team_counts", (0, 0)))
        return cls(
            labels=(labels[0], labels[1]),
            prototypes=(prototypes[0], prototypes[1]),
            inter_team_distance=float(data.get("inter_team_distance", 0.0)),
            reliability=float(data.get("reliability", 0.0)),
            collapsed=bool(data.get("collapsed", False)),
            reasons=tuple(str(x) for x in data.get("reasons", ())),
            sample_count=int(data.get("sample_count", 0)),
            team_counts=(counts[0], counts[1]) if len(counts) == 2 else (0, 0),
            accept_radius=float(data.get("accept_radius", 0.0)),
            min_margin=float(data.get("min_margin", 0.0)),
            version=int(data.get("version", 1)),
        )


@dataclass(frozen=True, slots=True)
class TeamEvidence:
    """Aggregated team decision for one segment."""

    team: str
    confidence: float
    votes: tuple[int, int]
    decided: int
    total: int
    conflict: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "confidence": round(float(self.confidence), 4),
            "votes": [int(self.votes[0]), int(self.votes[1])],
            "decided": int(self.decided),
            "total": int(self.total),
            "conflict": bool(self.conflict),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class SegmentSemantics:
    """Segment-level role and team decision with resplit guidance."""

    role: str
    role_confidence: float
    team: str
    team_confidence: float
    needs_resplit: bool
    flags: tuple[str, ...]
    evidence: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "role_confidence": round(float(self.role_confidence), 4),
            "team": self.team,
            "team_confidence": round(float(self.team_confidence), 4),
            "needs_resplit": bool(self.needs_resplit),
            "flags": list(self.flags),
            **self.evidence,
        }


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    return (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 132) & (y >= 40)


def _region_summary(
    region: np.ndarray, *, min_coverage: float
) -> tuple[tuple[float, float, float], float, float] | None:
    if region.size == 0 or region.shape[0] < 2 or region.shape[1] < 2:
        return None
    skin = _skin_mask(region)
    garment = ~skin
    coverage = float(np.mean(garment))
    if coverage < min_coverage:
        return None
    pixels = region[garment]
    if pixels.shape[0] < 6:
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    med = np.median(lab.astype(np.float32), axis=0)
    return (float(med[0]), float(med[1]), float(med[2])), coverage, float(np.mean(garment))


def _texture_score(torso: np.ndarray, garment: np.ndarray) -> float:
    gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mask = garment
    if not np.any(mask):
        return 0.0
    edge = float(np.mean((np.abs(gx) + np.abs(gy))[mask])) / (float(np.mean(gray[mask])) + 1.0)
    col_means = gray.mean(axis=0)
    col_std = float(np.std(col_means))
    return float(0.6 * min(1.0, edge / 0.55) + 0.4 * min(1.0, col_std / 38.0))


def extract_garment_observation(
    bgr: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
    frame_idx: int = 0,
    quality: float = 1.0,
) -> GarmentObservation | None:
    """Summarise torso and shorts colour/texture for one body crop."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    work, visible_frac = strip_scoreboard_overlay(
        bgr, bbox_xyxy=bbox_xyxy, frame_height=frame_height
    )
    if visible_frac < 0.55:
        return None
    h, w = work.shape[:2]
    if h < 24 or w < 12:
        return None
    torso = work[int(h * 0.15) : int(h * 0.50), int(w * 0.22) : int(w * 0.78)]
    shorts = work[int(h * 0.55) : int(h * 0.75), int(w * 0.24) : int(w * 0.76)]
    torso_summary = _region_summary(torso, min_coverage=0.30)
    if torso_summary is None:
        return None
    torso_lab, torso_cov, _ = torso_summary
    shorts_summary = _region_summary(shorts, min_coverage=0.18) if shorts.size else None
    shorts_lab = shorts_summary[0] if shorts_summary is not None else None
    shorts_cov = shorts_summary[1] if shorts_summary is not None else 0.0
    skin = _skin_mask(torso)
    torso_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    garment = ~skin
    saturation = float(np.median(torso_hsv[:, :, 1][garment])) if np.any(garment) else 0.0
    value = float(np.median(torso_hsv[:, :, 2][garment])) if np.any(garment) else 0.0
    chroma = float(math.hypot(torso_lab[1] - 128.0, torso_lab[2] - 128.0))
    texture = _texture_score(torso, garment)
    return GarmentObservation(
        frame_idx=int(frame_idx),
        torso_lab=torso_lab,
        shorts_lab=shorts_lab,
        torso_coverage=torso_cov,
        shorts_coverage=shorts_cov,
        texture=texture,
        chroma=chroma,
        saturation=saturation,
        value=value,
        quality=float(max(0.0, min(1.0, quality))),
    )


def _vectors(observations: Sequence[GarmentObservation]) -> np.ndarray:
    return np.asarray([obs.vector() for obs in observations], dtype=np.float32)


def _kmeans2(points: np.ndarray, iterations: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic two-cluster fit with farthest-point seeding."""
    unique = np.unique(np.round(points, 3), axis=0)
    if len(unique) < 2:
        raise ValueError("at least two distinct garment vectors are required")
    order = np.lexsort((unique[:, 2], unique[:, 1], unique[:, 0]))
    seed_a = unique[order[0]]
    seed_b = unique[int(np.argmax(np.sum((unique - seed_a) ** 2, axis=1)))]
    centers = np.stack([seed_a, seed_b]).astype(np.float32)
    labels = np.zeros(len(points), dtype=np.int64)
    for _ in range(iterations):
        d0 = np.sum((points - centers[0]) ** 2, axis=1)
        d1 = np.sum((points - centers[1]) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if not np.any(labels == 0) or not np.any(labels == 1):
            break
        centers = np.stack([points[labels == 0].mean(axis=0), points[labels == 1].mean(axis=0)])
    return labels, centers[0], centers[1]


def _fit_prototypes(
    points: np.ndarray, *, max_prototypes: int = _MAX_PROTOTYPES_PER_TEAM
) -> tuple[TeamPrototype, ...]:
    """Farthest-first prototypes, pruned by support and intra-spread gain."""
    if len(points) == 0:
        return ()
    centroid = points.mean(axis=0)
    single_spread = float(np.mean(np.linalg.norm(points - centroid, axis=1)))
    centers = [centroid]
    while len(centers) < max_prototypes:
        distances = np.min(np.stack([np.linalg.norm(points - c, axis=1) for c in centers]), axis=0)
        idx = int(np.argmax(distances))
        if float(distances[idx]) < _SPLIT_MIN_DISTANCE:
            break
        candidate = points[idx]
        nearest_old = np.min(
            np.stack([np.linalg.norm(points - c, axis=1) for c in centers]), axis=0
        )
        support = int(np.sum(np.linalg.norm(points - candidate, axis=1) < nearest_old))
        if support < _MIN_PROTOTYPE_SUPPORT:
            break
        centers.append(candidate)
        for _ in range(8):
            assign = np.argmin(
                np.stack([np.linalg.norm(points - c, axis=1) for c in centers]), axis=0
            )
            new_centers = []
            changed = False
            for index, center in enumerate(centers):
                members = points[assign == index]
                if len(members) == 0:
                    new_centers.append(center)
                    continue
                updated = members.mean(axis=0)
                changed = changed or float(np.linalg.norm(updated - center)) > 1e-3
                new_centers.append(updated)
            centers = new_centers
            if not changed:
                break
    assign = np.argmin(np.stack([np.linalg.norm(points - c, axis=1) for c in centers]), axis=0)
    raw = []
    for index, center in enumerate(centers):
        members = points[assign == index]
        if len(members) < _MIN_PROTOTYPE_SUPPORT:
            continue
        mean = members.mean(axis=0)
        spread = float(np.mean(np.linalg.norm(members - mean, axis=1)))
        raw.append(TeamPrototype(tuple(float(x) for x in mean), int(len(members)), spread))
    if not raw:
        spread = float(np.mean(np.linalg.norm(points - centroid, axis=1)))
        return (TeamPrototype(tuple(float(x) for x in centroid), int(len(points)), spread),)
    covered = sum(proto.count for proto in raw)
    if covered < len(points):
        leftover = points[
            np.min(np.stack([np.linalg.norm(points - np.asarray(p.centroid)) for p in raw]), axis=0)
            >= _SPLIT_MIN_DISTANCE
        ]
        if len(leftover) >= _MIN_PROTOTYPE_SUPPORT:
            mean = leftover.mean(axis=0)
            raw.append(
                TeamPrototype(
                    tuple(float(x) for x in mean),
                    int(len(leftover)),
                    float(np.mean(np.linalg.norm(leftover - mean, axis=1))),
                )
            )
    multi_spread = float(
        sum(proto.spread * proto.count for proto in raw) / max(1, sum(p.count for p in raw))
    )
    if len(raw) > 1 and multi_spread > 0.88 * single_spread:
        return (
            TeamPrototype(
                tuple(float(x) for x in centroid),
                int(len(points)),
                single_spread,
            ),
        )
    raw.sort(key=lambda proto: (-proto.count, proto.centroid))
    return tuple(raw[:_MAX_PROTOTYPES_PER_TEAM])


def _reliability(
    counts: tuple[int, int], inter: float, prototypes: tuple[tuple[TeamPrototype, ...], ...]
) -> float:
    total = max(1, counts[0] + counts[1])
    share = min(counts) / total
    intra = float(
        np.mean([proto.spread for team in prototypes for proto in team if proto.count > 0])
        if any(team for team in prototypes)
        else 40.0
    )
    separation = inter / (intra + 8.0)
    return float(
        np.clip(
            0.45 * min(1.0, share / 0.35)
            + 0.35 * min(1.0, separation / 2.2)
            + 0.20 * min(1.0, total / 60.0),
            0.0,
            1.0,
        )
    )


def _build_model(
    *,
    labels: tuple[str, str],
    assignments: np.ndarray,
    points: np.ndarray,
    centers: tuple[np.ndarray, np.ndarray],
    version: int,
    extra_reasons: tuple[str, ...] = (),
) -> MatchTeamModel:
    counts = (int(np.sum(assignments == 0)), int(np.sum(assignments == 1)))
    prototypes = (
        _fit_prototypes(points[assignments == 0]) if counts[0] else (),
        _fit_prototypes(points[assignments == 1]) if counts[1] else (),
    )
    inter = float(np.linalg.norm(centers[0] - centers[1]))
    total = counts[0] + counts[1]
    reasons = list(extra_reasons)
    collapsed = False
    if total < _DEFAULT_MIN_SAMPLES:
        collapsed = True
        reasons.append("insufficient_samples")
    if min(counts) == 0 or (total and min(counts) / total < 0.12):
        collapsed = True
        reasons.append("single_cluster_dominates")
    if inter < 28.0:
        collapsed = True
        reasons.append("teams_inseparable")
    reliability = _reliability(counts, inter, prototypes)
    if collapsed:
        reliability = min(reliability, 0.30)
    return MatchTeamModel(
        labels=labels,
        prototypes=prototypes,
        inter_team_distance=inter,
        reliability=reliability,
        collapsed=collapsed,
        reasons=tuple(dict.fromkeys(reasons)),
        sample_count=total,
        team_counts=counts,
        accept_radius=float(np.clip(0.45 * inter, 28.0, 85.0)),
        min_margin=float(np.clip(0.10 * inter, 5.0, 30.0)),
        version=version,
    )


def learn_match_team_model(
    observations: Sequence[GarmentObservation],
    *,
    labels: tuple[str, str] = (_TEAM_A, _TEAM_B),
    min_quality: float = 0.45,
) -> MatchTeamModel | None:
    """Fit the two-team model from at least a handful of clean garment views."""
    clean = [
        obs
        for obs in observations
        if obs.quality >= min_quality and obs.torso_coverage >= 0.30 and obs.value >= 20.0
    ]
    if len(clean) < _DEFAULT_MIN_SAMPLES:
        return None
    points = _vectors(clean)
    try:
        assignments, center_a, center_b = _kmeans2(points)
    except ValueError:
        return None
    # Fixed label order: the lexicographically smaller centroid is always TEAM_A,
    # so later batches cannot swap the meaning of A and B.
    if tuple(center_a.tolist()) > tuple(center_b.tolist()):
        assignments = 1 - assignments
        center_a, center_b = center_b, center_a
    return _build_model(
        labels=labels,
        assignments=assignments,
        points=points,
        centers=(center_a, center_b),
        version=1,
    )


def _update_team(
    team: Sequence[TeamPrototype], points: np.ndarray, *, max_prototypes: int
) -> tuple[TeamPrototype, ...]:
    if len(points) == 0:
        return tuple(team)
    if not team:
        return _fit_prototypes(points, max_prototypes=max_prototypes)
    buckets: list[list[np.ndarray]] = [[] for _ in team]
    for point in points:
        distances = [proto.distance(point) for proto in team]
        buckets[int(np.argmin(distances))].append(point)
    updated: list[TeamPrototype] = []
    leftovers: list[np.ndarray] = []
    for proto, members in zip(team, buckets, strict=True):
        if not members:
            updated.append(proto)
            continue
        stack = np.stack(members)
        merged = np.vstack(
            [
                np.tile(np.asarray(proto.centroid, dtype=np.float32), (proto.count, 1)),
                stack,
            ]
        )
        mean = merged.mean(axis=0)
        spread = float(np.mean(np.linalg.norm(stack - mean, axis=1)))
        updated.append(
            TeamPrototype(tuple(float(x) for x in mean), int(proto.count + len(stack)), spread)
        )
        if spread > _SPLIT_MIN_DISTANCE:
            leftovers.extend(members)
    if leftovers and len(updated) < max_prototypes:
        extra = _fit_prototypes(np.stack(leftovers), max_prototypes=max_prototypes - len(updated))
        existing = {tuple(round(float(x), 2) for x in proto.centroid) for proto in updated}
        for proto in extra:
            key = tuple(round(float(x), 2) for x in proto.centroid)
            if key not in existing:
                updated.append(proto)
    updated.sort(key=lambda proto: (-proto.count, proto.centroid))
    return tuple(updated[:max_prototypes])


def update_match_team_model(
    model: MatchTeamModel | None,
    observations: Sequence[GarmentObservation],
    *,
    min_quality: float = 0.45,
    max_prototypes: int = _MAX_PROTOTYPES_PER_TEAM,
) -> tuple[MatchTeamModel | None, dict[str, Any]]:
    """Extend the match model with a new batch while keeping A/B labels fixed."""
    clean = [
        obs
        for obs in observations
        if obs.quality >= min_quality and obs.torso_coverage >= 0.30 and obs.value >= 20.0
    ]
    info: dict[str, Any] = {
        "batch_samples": len(clean),
        "updated": False,
        "batch_rejected": False,
        "unexplained": 0,
        "reasons": [],
    }
    if not clean:
        return model, info
    if model is None:
        learned = learn_match_team_model(clean, min_quality=min_quality)
        if learned is not None:
            info["updated"] = True
        return learned, info

    points = _vectors(clean)
    per_team: list[list[np.ndarray]] = [[], []]
    unexplained: list[np.ndarray] = []
    for point in points:
        distances = model.distances(point)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) <= model.accept_radius * 1.25:
            per_team[nearest].append(point)
        else:
            unexplained.append(point)
    info["unexplained"] = len(unexplained)
    if model.usable and len(unexplained) >= max(3, int(0.15 * len(points))):
        # An anomalous batch is evidence about that batch, not a reason to
        # poison the last healthy match model or invalidate earlier labels.
        info["batch_rejected"] = True
        info["reasons"] = ["unexplained_signatures"]
        return model, info
    prototypes = (
        _update_team(model.prototypes[0], np.stack(per_team[0]), max_prototypes=max_prototypes)
        if per_team[0]
        else model.prototypes[0],
        _update_team(model.prototypes[1], np.stack(per_team[1]), max_prototypes=max_prototypes)
        if per_team[1]
        else model.prototypes[1],
    )
    totals = (
        model.team_counts[0] + len(per_team[0]),
        model.team_counts[1] + len(per_team[1]),
    )
    center_a = (
        np.mean([np.asarray(p.centroid, dtype=np.float32) for p in prototypes[0]], axis=0)
        if prototypes[0]
        else np.zeros(len(points[0]))
    )
    center_b = (
        np.mean([np.asarray(p.centroid, dtype=np.float32) for p in prototypes[1]], axis=0)
        if prototypes[1]
        else np.zeros(len(points[0]))
    )
    inter = float(np.linalg.norm(center_a - center_b))
    reasons: list[str] = []
    reliability = _reliability(totals, inter, prototypes)
    collapsed = False
    total = totals[0] + totals[1]
    if total < _DEFAULT_MIN_SAMPLES:
        collapsed = True
        reasons.append("insufficient_samples")
    if len(unexplained) >= max(3, int(0.15 * len(points))):
        collapsed = True
        reasons.append("unexplained_signatures")
        reliability = min(reliability, 0.45)
    if min(totals) == 0 or (total and min(totals) / total < 0.12):
        collapsed = True
        reasons.append("single_cluster_dominates")
    if inter < 28.0:
        collapsed = True
        reasons.append("teams_inseparable")
    if collapsed:
        reliability = min(reliability, 0.30)
    updated = MatchTeamModel(
        labels=model.labels,
        prototypes=prototypes,
        inter_team_distance=inter,
        reliability=reliability,
        collapsed=collapsed,
        reasons=tuple(dict.fromkeys(reasons)),
        sample_count=totals[0] + totals[1],
        team_counts=totals,
        accept_radius=float(np.clip(0.45 * inter, 28.0, 85.0)),
        min_margin=float(np.clip(0.10 * inter, 5.0, 30.0)),
        version=model.version + 1,
    )
    info["updated"] = True
    info["reasons"] = list(updated.reasons)
    if model.usable and updated.collapsed:
        info["updated"] = False
        info["batch_rejected"] = True
        return model, info
    return updated, info


def _degraded_team_model_usable(model: MatchTeamModel) -> bool:
    """Whether a collapsed model still separates two teams well enough.

    A collapse caused by a minority of unexplained signatures is not the same
    as two kits being inseparable.  In the former case we keep only very
    high-confidence team votes; in the latter every vote stays unknown.
    """
    if not model.collapsed:
        return True
    if model.reliability < 0.20 or model.inter_team_distance < 28.0:
        return False
    total = int(model.team_counts[0] + model.team_counts[1])
    if total <= 0 or min(model.team_counts) / total < 0.12:
        return False
    blocking = {"insufficient_samples", "single_cluster_dominates", "teams_inseparable"}
    return not any(reason in blocking for reason in model.reasons)


def classify_team_from_observations(
    model: MatchTeamModel | None,
    observations: Sequence[GarmentObservation],
    *,
    min_quality: float = 0.40,
) -> TeamEvidence:
    """Vote one segment's observations into TEAM_A / TEAM_B / unknown."""
    clean = [
        obs for obs in observations if obs.quality >= min_quality and obs.torso_coverage >= 0.28
    ]
    total = len(clean)
    if model is None:
        return TeamEvidence(_UNKNOWN, 0.0, (0, 0), 0, total, False, ("no_team_model",))
    degraded = bool(model.collapsed)
    if degraded and not _degraded_team_model_usable(model):
        return TeamEvidence(_UNKNOWN, 0.0, (0, 0), 0, total, False, ("team_model_unreliable",))
    if not degraded and model.reliability < 0.20:
        return TeamEvidence(_UNKNOWN, 0.0, (0, 0), 0, total, False, ("team_model_unreliable",))
    votes = [0, 0]
    margins: list[float] = []
    ambiguous = 0
    for obs in clean:
        vector = obs.vector()
        d_a, d_b = model.distances(vector)
        nearest = min(d_a, d_b)
        if not math.isfinite(nearest) or nearest > model.accept_radius:
            ambiguous += 1
            continue
        margin = abs(d_a - d_b)
        if margin < model.min_margin:
            ambiguous += 1
            continue
        votes[0 if d_a < d_b else 1] += 1
        margins.append(margin)
    decided = votes[0] + votes[1]
    if decided == 0:
        return TeamEvidence(
            _UNKNOWN, 0.0, (votes[0], votes[1]), 0, total, False, ("no_decisive_colour",)
        )
    winner = 0 if votes[0] > votes[1] else 1
    share = votes[winner] / decided
    conflict = votes[0] >= 2 and votes[1] >= 2 and min(votes) / decided >= 0.25
    if conflict:
        return TeamEvidence(
            _UNKNOWN,
            0.0,
            (votes[0], votes[1]),
            decided,
            total,
            True,
            ("team_colour_conflict",),
        )
    required = 2 if total >= 3 else 1
    min_share = 0.75 if degraded else 0.66
    if degraded and total < 3:
        return TeamEvidence(
            _UNKNOWN,
            0.0,
            (votes[0], votes[1]),
            decided,
            total,
            False,
            ("degraded_insufficient_samples",),
        )
    if votes[winner] < required or share < min_share:
        return TeamEvidence(
            _UNKNOWN,
            0.0,
            (votes[0], votes[1]),
            decided,
            total,
            False,
            ("weak_team_majority",),
        )
    margin_factor = min(1.0, float(np.mean(margins)) / max(model.min_margin * 1.8, 1e-6))
    if degraded:
        # Do not multiply by the collapsed model's reliability; instead demand a
        # clear vote share and margin.  This keeps obvious kits separated while
        # a global collapse no longer erases every team assignment.
        confidence = float(np.clip(share * (0.65 + 0.35 * margin_factor), 0, 1))
        if confidence < 0.70:
            return TeamEvidence(
                _UNKNOWN,
                confidence,
                (votes[0], votes[1]),
                decided,
                total,
                False,
                ("degraded_low_confidence_team",),
            )
        return TeamEvidence(
            model.labels[winner],
            confidence,
            (votes[0], votes[1]),
            decided,
            total,
            False,
            ("degraded_high_confidence_team",),
        )
    confidence = float(
        np.clip(share * (0.55 + 0.45 * margin_factor) * (0.55 + 0.45 * model.reliability), 0, 1)
    )
    if confidence < 0.55:
        return TeamEvidence(
            _UNKNOWN,
            confidence,
            (votes[0], votes[1]),
            decided,
            total,
            False,
            ("low_confidence_team",),
        )
    return TeamEvidence(
        model.labels[winner], confidence, (votes[0], votes[1]), decided, total, False, ()
    )


def _role_decision(records: Sequence[Mapping[str, Any]]) -> tuple[str, float, bool, dict[str, int]]:
    votes = {"referee": 0, "player": 0, "unknown_role": 0}
    for record in records:
        role = str(record.get("role", "unknown_role"))
        if role not in votes:
            role = "unknown_role"
        votes[role] += 1
    total = max(1, len(records))
    ref_share = votes["referee"] / total
    player_share = votes["player"] / total
    conflict = (
        votes["referee"] >= 2 and votes["player"] >= 2 and min(ref_share, player_share) >= 0.28
    )
    if conflict:
        return "unknown_role", 0.0, True, votes
    if votes["referee"] >= 2 and ref_share >= 0.55:
        return "referee", ref_share, False, votes
    if votes["player"] >= 1 and player_share >= 0.55:
        return "player", player_share, False, votes
    if votes["referee"] == 1 and votes["player"] == 0 and len(records) == 1:
        return "referee", 0.6, False, votes
    if votes["player"] == 1 and votes["referee"] == 0 and len(records) == 1:
        return "player", 0.6, False, votes
    return "unknown_role", 0.0, False, votes


def classify_segment_semantics(
    records: Sequence[Mapping[str, Any]],
    model: MatchTeamModel | None,
    *,
    min_quality: float = 0.40,
) -> SegmentSemantics:
    """Aggregate multi-time crop records into a role/team decision for one segment."""
    if not records:
        return SegmentSemantics(
            "unknown_role", 0.0, _UNKNOWN, 0.0, False, ("no_semantic_records",), {}
        )
    role, role_conf, role_conflict, role_votes = _role_decision(records)
    flags: list[str] = []
    if role_conflict:
        flags.append("role_conflict")
    team = _UNKNOWN
    team_conf = 0.0
    team_evidence: dict[str, Any] = {}
    team_conflict = False
    if role == "player":
        observations = [
            obs
            for obs in (GarmentObservation.from_record(record) for record in records)
            if obs is not None
        ]
        evidence = classify_team_from_observations(model, observations, min_quality=min_quality)
        team_evidence = evidence.as_dict()
        team = evidence.team
        team_conf = evidence.confidence
        team_conflict = evidence.conflict
        if evidence.conflict:
            flags.append("team_conflict")
        flags.extend(flag for flag in evidence.reasons if flag not in flags)
    elif role == "referee":
        team_evidence = {"reason": "referee_no_team"}
    else:
        team_evidence = {"reason": "role_unknown_no_team"}

    resolved_team = team
    resolved_conf = team_conf
    if role != "player" or team_conflict:
        resolved_team = _UNKNOWN
        resolved_conf = 0.0
    if model is not None and model.collapsed:
        flags.append("team_model_collapsed")
    elif model is not None and model.reliability < 0.35:
        flags.append("team_model_low_reliability")
    needs_resplit = role_conflict or team_conflict
    evidence: dict[str, Any] = {
        "role_votes": role_votes,
        "team_evidence": team_evidence,
    }
    return SegmentSemantics(
        role=role,
        role_confidence=role_conf,
        team=resolved_team,
        team_confidence=resolved_conf,
        needs_resplit=needs_resplit,
        flags=tuple(dict.fromkeys(flags)),
        evidence=evidence,
    )


def detect_corpus_team_collapse(
    counts: Mapping[str, int],
    *,
    min_total: int = 20,
    min_share: float = 0.10,
    max_share: float = 0.90,
) -> tuple[bool, tuple[str, ...]]:
    """Detect a whole-game team collapse (both squads landing in one label)."""
    a = int(counts.get(_TEAM_A, 0))
    b = int(counts.get(_TEAM_B, 0))
    total = a + b
    if total < min_total:
        return False, ()
    share_a = a / total
    share_b = b / total
    reasons: list[str] = []
    if min(share_a, share_b) < min_share:
        reasons.append("one_label_missing")
    if max(share_a, share_b) > max_share:
        reasons.append("single_label_dominates")
    return bool(reasons), tuple(reasons)


def low_luminance_team_labels(model: MatchTeamModel | None) -> tuple[str, ...]:
    """Team labels with a dark torso, used to tighten generic match thresholds."""
    return model.low_luminance_labels() if model is not None else ()


def role_team_records(
    crops: Sequence[np.ndarray],
    *,
    bboxes: Sequence[Sequence[float] | None] | None = None,
    frame_heights: Sequence[int | None] | None = None,
    frame_indices: Sequence[int] | None = None,
    qualities: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Build semantic records (role + garment summary) for a segment's crops."""
    records: list[dict[str, Any]] = []
    for index, crop in enumerate(crops):
        bbox = bboxes[index] if bboxes is not None and index < len(bboxes) else None
        frame_height = (
            frame_heights[index]
            if frame_heights is not None and index < len(frame_heights)
            else None
        )
        frame_idx = (
            frame_indices[index] if frame_indices is not None and index < len(frame_indices) else 0
        )
        quality = qualities[index] if qualities is not None and index < len(qualities) else 1.0
        role = classify_role_from_crop(crop, bbox_xyxy=bbox, frame_height=frame_height).role
        observation = extract_garment_observation(
            crop,
            bbox_xyxy=bbox,
            frame_height=frame_height,
            frame_idx=frame_idx,
            quality=quality,
        )
        record: dict[str, Any] = {"role": role}
        if observation is not None:
            record.update(observation.as_record())
        records.append(record)
    return records
