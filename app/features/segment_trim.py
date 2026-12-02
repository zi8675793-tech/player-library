"""Trim contiguous rejected edges, preserving wholly rejected segments as pending.

This is an offline opt-in pass, not a court-geometry classifier. Person-mask
occupancy, clipping at the box edges, and mask/box motion agreement provide
new validity evidence; none is derived from SegmentEvidence.on_court. They
cannot certify a person's role or team, or distinguish every bench spectator.
Partial boundary windows are supported: unscored frames stop trimming. Missing
evidence is never fabricated into a rejection. Thresholds need paired remote
coverage/purity validation before any default activation.

Set PLAYER_LIBRARY_SEGMENT_TRIM_SCORES to the remote drift-scores.json to replay
selected machine evidence in run_real_batches. Frame boxes/times must match.
TrimAuditExtractor writes the trim JSON through the existing immutable
dual-stream operation audit inside the workflow's extraction transaction.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from app.features.dual_stream import TrackletSegment, TrackObservation
from app.features.track_drift import Box, CropInput, DriftScorer, confidence, pixel_box


@dataclass(frozen=True)
class HumanValidity:
    valid: bool
    person_area_ratio: float
    edge_ratio: float
    motion_consistency: float
    reasons: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.valid) is not bool:
            raise ValueError("Human validity must be boolean")
        for value in (self.person_area_ratio, self.edge_ratio, self.motion_consistency):
            confidence(value)
        if not isinstance(self.reasons, tuple) or not all(isinstance(r, str) for r in self.reasons):
            raise ValueError("Human validity reasons must be a tuple of strings")


def human_validity(
    segment: TrackletSegment,
    masks: Mapping[int, np.ndarray],
    *,
    boxes: Mapping[int, Box] | None = None,
    min_area_ratio: float = 0.12,
    max_edge_ratio: float = 0.55,
    min_motion_consistency: float = 0.25,
) -> tuple[HumanValidity, ...]:
    """Use target masks in common image coordinates; empty masks are invalid.

    Edge ratio is the fraction of pixels occupied along the box's 5% border.
    Motion compares mask-centroid displacement with upstream-box displacement,
    normalized by box diagonal and actual frame gap. No absolute court position,
    jersey color or legacy on_court flag is consumed.
    """
    for value in (min_area_ratio, max_edge_ratio, min_motion_consistency):
        confidence(value)
    observations = segment.observations
    if set(masks) != {o.frame_idx for o in observations}:
        raise ValueError("Validity masks must cover exactly the observation frames")
    centers = []
    box_centers = []
    measurements = []
    for obs in observations:
        mask = np.asarray(masks[obs.frame_idx])
        if mask.ndim != 2 or mask.dtype != bool:
            raise ValueError("Person masks must be 2D boolean arrays")
        box = boxes[obs.frame_idx] if boxes is not None else obs.bbox_xyxy
        x1, y1, x2, y2 = pixel_box(box, mask.shape)
        inside = mask[y1:y2, x1:x2]
        area = int(inside.sum())
        h, w = inside.shape
        border = np.ones((h, w), bool)
        by, bx = max(1, math.ceil(h * 0.05)), max(1, math.ceil(w * 0.05))
        border[by : h - by, bx : w - bx] = False
        area_ratio = area / (h * w)
        edge_ratio = int((inside & border).sum()) / int(border.sum()) if area else 1.0
        yy, xx = np.nonzero(mask)
        centers.append(np.array([xx.mean(), yy.mean()]) if xx.size else None)
        box_centers.append(np.array([(x1 + x2) / 2, (y1 + y2) / 2]))
        measurements.append((area_ratio, edge_ratio, math.hypot(w, h)))
    pair_motion = []
    for i in range(1, len(observations)):
        if centers[i] is None or centers[i - 1] is None:
            pair_motion.append(None)
            continue
        gap = observations[i].frame_idx - observations[i - 1].frame_idx
        if gap <= 0:
            raise ValueError("Validity observations must be strictly frame ordered")
        residual = np.linalg.norm(
            (centers[i] - centers[i - 1]) - (box_centers[i] - box_centers[i - 1])
        ) / (gap * min(measurements[i][2], measurements[i - 1][2]))
        pair_motion.append(float(math.exp(-4 * residual)))
    results = []
    for i, (area, edge, _) in enumerate(measurements):
        neighbors = [p for p in pair_motion[max(0, i - 1) : i + 1] if p is not None]
        motion = min(neighbors) if neighbors else (1.0 if centers[i] is not None else 0.0)
        reasons = []
        if area < min_area_ratio:
            reasons.append("person_area")
        if edge > max_edge_ratio:
            reasons.append("edge_occupancy")
        if motion < min_motion_consistency:
            reasons.append("motion_inconsistency")
        results.append(HumanValidity(not reasons, area, edge, motion, tuple(reasons)))
    return tuple(results)


@dataclass(frozen=True)
class TrimResult:
    segment: TrackletSegment
    status: str  # unchanged / trimmed / pending
    audit: dict[str, Any]


def trim_segment(
    segment: TrackletSegment,
    drift: Sequence[float | None],
    validity: Sequence[bool | HumanValidity | None],
    *,
    drift_threshold: float = 0.75,
) -> TrimResult:
    """Remove only contiguous rejected head/tail observations (inclusive frames)."""
    confidence(drift_threshold)
    observations = segment.observations
    if not observations or len(drift) != len(observations) or len(validity) != len(observations):
        raise ValueError("Evidence lengths must equal the nonempty observation count")
    frames = [o.frame_idx for o in observations]
    if frames != sorted(set(frames)):
        raise ValueError("Observations must have unique ordered frames")
    if (segment.start_frame, segment.end_frame, segment.observation_count) != (
        frames[0],
        frames[-1],
        len(frames),
    ):
        raise ValueError("Segment boundaries/count disagree with observations")
    values = [None if value is None else confidence(value) for value in drift]
    reasons = []
    for score, valid in zip(values, validity, strict=True):
        if valid is not None and not isinstance(valid, (bool, HumanValidity)):
            raise ValueError("Validity must be a bool, HumanValidity or None")
        rejected = []
        if score is not None and score >= drift_threshold:
            rejected.append("track_drift")
        if isinstance(valid, HumanValidity) and not valid.valid:
            rejected.extend(valid.reasons or ("invalid_person",))
        elif valid is False:
            rejected.append("invalid_person")
        reasons.append(rejected)
    start, stop = 0, len(observations)
    while start < stop and reasons[start]:
        start += 1
    while stop > start and reasons[stop - 1]:
        stop -= 1
    whole = start == len(observations)
    status = "pending" if whole else ("trimmed" if start or stop < len(frames) else "unchanged")
    records = []
    ranges = (
        [("whole", 0, len(frames))] if whole else [("head", 0, start), ("tail", stop, len(frames))]
    )
    for side, a, b in ranges:
        if a == b:
            continue
        records.append(
            {
                "side": side,
                "action": "defer" if whole else "trim",
                "reason": "+".join(sorted({reason for item in reasons[a:b] for reason in item})),
                "frame_interval": [frames[a], frames[b - 1]],
                "frames": frames[a:b],
                "drift": values[a:b],
                "validity": [
                    asdict(v) if isinstance(v, HumanValidity) else v for v in validity[a:b]
                ],
            }
        )
    trimmed = segment
    if status == "trimmed":
        kept = observations[start:stop]
        first, last = kept[0], kept[-1]
        trimmed = replace(
            segment,
            segment_id=f"{segment.video_id}_{segment.local_track_id}_{first.frame_idx}",
            start_frame=first.frame_idx,
            end_frame=last.frame_idx,
            start_time_s=first.timestamp_s,
            end_time_s=last.timestamp_s,
            observation_count=len(kept),
            observations=kept,
        )
    audit = {
        "version": "segment-trim-v1",
        "source_segment_id": segment.segment_id,
        "segment_id": trimmed.segment_id,
        "status": status,
        "original_bounds": [segment.start_frame, segment.end_frame],
        "result_bounds": [trimmed.start_frame, trimmed.end_frame],
        "drift_threshold": drift_threshold,
        "records": records,
    }
    return TrimResult(trimmed, status, audit)


def segment_from_rows(rows: Sequence[dict[str, Any]]) -> TrackletSegment:
    first, last = rows[0], rows[-1]
    video, track = str(first["video_id"]), int(first["track_id"])
    observations = tuple(
        TrackObservation(
            video,
            track,
            row["frame_idx"],
            row["timestamp_s"],
            tuple(row["bbox_xyxy"]),
            row["det_score"],
            row.get("crop_path"),
        )
        for row in rows
    )
    return TrackletSegment(
        f"{video}_{track}_{first['frame_idx']}",
        video,
        track,
        first["frame_idx"],
        last["frame_idx"],
        first["timestamp_s"],
        last["timestamp_s"],
        len(rows),
        observations,
    )


@dataclass
class TrimContext:
    scorer: DriftScorer | None = None
    crops: Mapping[int, CropInput] = field(default_factory=dict)
    drift: Mapping[int, float] = field(default_factory=dict)
    validity: Mapping[int, bool | HumanValidity] = field(default_factory=dict)
    audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_segment_ids: set[str] = field(default_factory=set)
    source_sha256: str | None = None

    @classmethod
    def from_environment(cls, rows: Sequence[dict[str, Any]]) -> TrimContext | None:
        path = os.environ.get("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES")
        if not path:
            return None
        raw = Path(path).read_bytes()
        payload = json.loads(raw)
        if payload.get("schema") != "samurai-drift-v1":
            raise ValueError("Unsupported segment trim score schema")
        context = cls(source_sha256=hashlib.sha256(raw).hexdigest())
        by_frame = {row["frame_idx"]: row for row in rows}
        first = rows[0]
        for source in payload["segments"]:
            if (source["video_id"], source["local_track_id"]) != (
                str(first["video_id"]),
                int(first["track_id"]),
            ):
                continue
            for item in source["frames"]:
                frame = item["frame_idx"]
                if frame not in by_frame:
                    continue
                row = by_frame[frame]
                if tuple(item["bbox_xyxy"]) != tuple(row["bbox_xyxy"]) or not math.isclose(
                    item["timestamp_s"], row["timestamp_s"], abs_tol=1e-8, rel_tol=0
                ):
                    raise ValueError("Stale trim evidence: observation geometry/time differs")
                score = confidence(item["drift"])
                valid = HumanValidity(
                    **{**item["validity"], "reasons": tuple(item["validity"]["reasons"])}
                )
                if frame in context.drift and (
                    context.drift[frame] != score or context.validity[frame] != valid
                ):
                    raise ValueError("Conflicting trim evidence for one observation frame")
                context.drift[frame] = score
                context.validity[frame] = valid
        return context

    def apply(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        segment = segment_from_rows(rows)
        frames = [o.frame_idx for o in segment.observations]
        drift = [self.drift.get(f) for f in frames]
        valid = [self.validity.get(f) for f in frames]
        if self.scorer is not None:
            drift = self.scorer.score(segment, {f: self.crops[f] for f in frames})
            if hasattr(self.scorer, "last_masks"):
                valid = human_validity(
                    segment, self.scorer.last_masks, boxes=self.scorer.last_boxes
                )
        if all(v is None for v in drift) and all(v is None for v in valid):
            return rows
        result = trim_segment(segment, drift, valid)
        audit = {**result.audit, "score_source_sha256": self.source_sha256}
        previous = self.audits.get(result.segment.segment_id)
        if previous is not None and previous != audit:
            raise ValueError("Conflicting trim audit for one child segment")
        self.audits[result.segment.segment_id] = audit
        if result.status == "pending":
            self.pending_segment_ids.add(result.segment.segment_id)
        return [
            r
            for r in rows
            if result.segment.start_frame <= r["frame_idx"] <= result.segment.end_frame
        ]


class TrimAuditExtractor:
    """Decorate extraction with a transactional immutable dual-stream audit.

    The workflow opens its transaction and ensures the match before extract().
    A separate request binding stores JSON without editing frozen contracts or
    overwriting segment metadata. Any later inference/storage failure rolls this
    audit back together with the new evidence. Replay never re-extracts.
    """

    def __init__(self, extractor, connection, *, match_id: str, audits: Mapping[str, Any]):
        from app.storage.dual_stream import find_dual_stream_operation
        from app.storage.repositories import StorageConflict

        self._extractor = extractor
        self._connection = connection
        self._match_id = match_id
        self._payload = json.loads(json.dumps({"segment_trim": audits}, allow_nan=False))
        # Workflows skip extraction on content replay. Check the independent
        # audit binding here too, so changed scores cannot silently replay under
        # identical retained segment/crop bytes.
        for sid, audit in self._payload["segment_trim"].items():
            previous = find_dual_stream_operation(
                connection, match_id, request_id=f"segment-trim:{sid}"
            )
            if previous is not None and previous["payload"] != {"segment_trim": audit}:
                raise StorageConflict(f"Immutable segment trim audit changed: {sid}")

    def __getattr__(self, name):
        return getattr(self._extractor, name)

    def extract(self, segment):
        from app.storage.dual_stream import put_dual_stream_operation

        feature = self._extractor.extract(segment)
        audit = self._payload["segment_trim"].get(segment.segment_id)
        if audit is not None:
            payload = {"segment_trim": audit}
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            put_dual_stream_operation(
                self._connection,
                self._match_id,
                f"segment-trim:{segment.segment_id}",
                digest,
                payload,
                {"segment_id": segment.segment_id, "status": audit["status"]},
            )
        return feature
