"""Build L0 ``SegmentEvidence`` packets from the two existing appearance views.

The builder is intentionally pure: it receives the stored segment JSON, feature
JSON and both vectors, and returns a frozen packet.  Bulk persistence lives in
``app.storage.segment_evidence``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from app.features.segment_evidence import ScoredLabel, SegmentEvidence, State, unknown_label


def _labels(value: Any, confidence: Any = None) -> tuple[ScoredLabel, ...]:
    """Parse an optional metadata label without inventing certainty."""
    if value is None:
        return ()
    if isinstance(value, Mapping):
        value = value.get("label")
    label = str(value)
    if not label or label.lower() == "unknown":
        return ()
    p = 1.0 if confidence is None else float(confidence)
    p = min(max(p, 0.0), 1.0)
    state = State.PROBABLE if p > 0 else State.UNKNOWN
    return (ScoredLabel(label=label, p=p, state=state, reason="segment_metadata"),)


def _track_stats(
    observations: Sequence[Mapping[str, Any]], t0: float, t1: float
) -> dict[str, float]:
    span = max(0.0, float(t1) - float(t0))
    times = sorted({float(item.get("timestamp_s", 0.0)) for item in observations})
    max_gap = 0.0
    for left, right in zip(times, times[1:]):
        max_gap = max(max_gap, right - left)
    areas = []
    for item in observations:
        box = item.get("bbox_xyxy") or (0.0, 0.0, 0.0, 0.0)
        areas.append(
            max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
        )
    stability = 0.0
    if areas:
        mean_area = float(np.mean(areas))
        if mean_area > 0:
            stability = max(0.0, 1.0 - min(1.0, float(np.std(areas)) / mean_area))
    return {
        "obs": float(len(observations)),
        "span": span,
        "gap_ratio": (max_gap / span) if span > 0 else 0.0,
        "bbox_stability": stability,
    }


def _normalized(vector: Any, dim: int, name: str) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (dim,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite ({dim},) vector")
    norm = float(np.linalg.norm(array.astype(np.float64)))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"{name} must be L2-normalized, got norm={norm:.6f}")
    array = array.copy()
    array.setflags(write=False)
    return array


def build_segment_evidence(
    segment_json: str | Mapping[str, Any],
    feature_json: str | Mapping[str, Any],
    appearance_768: Any,
    appearance_512: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
    feature_version: str = "dual-v1",
) -> SegmentEvidence:
    """Assemble one packet; both views must describe the same segment."""
    segment = json.loads(segment_json) if isinstance(segment_json, str) else dict(segment_json)
    feature = json.loads(feature_json) if isinstance(feature_json, str) else dict(feature_json)
    meta = dict(metadata or {})
    if feature.get("segment_id") not in (None, segment["segment_id"]):
        raise ValueError("feature and segment IDs differ")

    observations = segment.get("observations") or ()
    t0 = float(segment["start_time_s"])
    t1 = float(segment["end_time_s"])
    appearance = feature.get("appearance") or {}
    jersey = feature.get("jersey") or {}
    votes = {int(key): float(value) for key, value in (jersey.get("votes") or {}).items()}
    number = jersey.get("number")
    number = int(number) if number is not None else None
    confidence = float(jersey.get("confidence") or 0.0)

    role = _labels(meta.get("role"), meta.get("role_conf"))
    team = _labels(meta.get("team"), meta.get("team_conf"))
    on_court = unknown_label("on_court")
    if meta.get("on_court"):
        labels = _labels(meta.get("on_court"), meta.get("on_court_conf"))
        on_court = labels[0] if labels else on_court

    return SegmentEvidence(
        segment_id=str(segment["segment_id"]),
        video_id=str(segment["video_id"]),
        t0=t0,
        t1=t1,
        appearance_768=_normalized(appearance_768, 768, "appearance_768"),
        appearance_512=_normalized(appearance_512, 512, "appearance_512"),
        quality=min(max(float(appearance.get("quality_score") or 0.0), 0.0), 1.0),
        n_crops=len(observations),
        jersey_votes=votes,
        jersey_number=number,
        jersey_conf=min(max(confidence, 0.0), 1.0),
        role=role,
        team=team,
        on_court=on_court,
        palette={str(key): float(value) for key, value in (meta.get("palette") or {}).items()},
        track=_track_stats(observations, t0, t1),
        meta={
            "builder": "dual-view-l0",
            "feature_version": feature_version,
            "jersey_legible": bool(jersey.get("legible", False)),
            "jersey_raw_text": jersey.get("raw_text"),
            "observation_count": int(segment.get("observation_count") or len(observations)),
            "local_track_id": int(segment.get("local_track_id", -1)),
            "input_hash": meta.get("input_hash"),
        },
    )
