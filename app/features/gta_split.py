"""GTA-style single-track identity-switch detection, adapted for this pipeline.

The splitter core is ported from GTA (ACCV 2024 Workshop, MIT, commit
``e4d5cc4``, https://github.com/sjc042/gta-link): per-crop embeddings of one
track are clustered with cosine DBSCAN, and a track containing more than one
appearance cluster is treated as a suspected identity switch.
See ``third_party/gta-link/NOTICE.md`` for the attribution and the deliberate
deviations.

The original GTA splitter is a pure clustering post-process.  Archiving a
basketball gallery needs a stricter contract, so this adapter adds the five
stages requested for the production entry point:

1. ``find_gta_suspects``  - 发现疑点: DBSCAN over one track's crop embeddings.
2. ``GtaSuspect.refine_frames`` - 补看定位: bounded extra frames around the
   suspected boundary, decoded by the caller (no forced nearest-cluster
   assignment of noise, unlike upstream GTA).
3. transition window - 隔离不确定画面: every sample that is not confidently
   closer to one side centroid stays uncertain and is emitted as a transition
   buffer by ``split_track_observations``.
4. ``resolve_gta_suspect`` - 分别核验两侧: each side gets its own appearance
   cohesion/separation statistics and its own strong-OCR consensus.  A split is
   emitted only when the two sides are independently verified.
5. Verdict - 控制后续归档与再合并: ``verified_*`` yields one change point;
   ``same_identity`` keeps the track intact; ambiguous or ping-pong tracks are
   deferred whole (no gallery entry).  Verified sides are separated by the
   transition segment, which the constraint engine already turns into a
   cannot-link edge, so the two sides cannot be re-merged later.

Defaults are intentionally conservative and are *not* claimed to be calibrated
for quality: this module only ships the mechanism.  Inference never reads
``annotations.csv`` or ``test/target``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.features.appearance import AppearanceExtractor
from app.features.jersey_number import JerseyNumberExtractor
from app.features.split import ChangePoint

# DBSCAN over normalized appearance vectors.  Upstream GTA uses eps=0.7 on
# StandardScaler-ed OSNet features; this project consumes already L2-normalized
# 512/768-d ViT vectors, whose same-person distances are much smaller.  The
# defaults below were swept on five MuPNIT games (16 reviewed switch segments,
# 52 clean segments); see docs/gta-split-calibration-20261129.md.
_DEFAULT_EPS = 0.21
_DEFAULT_MIN_SAMPLES = 4
_DEFAULT_MAX_CLUSTERS = 3
_DEFAULT_MIN_TRACK_SAMPLES = 12
_DEFAULT_MIN_SIDE_SAMPLES = 3
_DEFAULT_MIN_SIDE_SPAN = 12
_DEFAULT_MIN_SWITCH_SEPARATION = 0.20

# Boundary look-closer and uncertainty isolation.
_DEFAULT_REFINE_RADIUS = 18
_DEFAULT_MAX_REFINE_SAMPLES = 16
_ASSIGN_MARGIN = 0.04
_ASSIGN_MAX_DISTANCE = 0.35

# Two-sided verification.
_DEFAULT_VERIFY_MIN_CROSS = 0.26
_DEFAULT_VERIFY_MIN_MARGIN = 0.08
_DEFAULT_VERIFY_MAX_INTRA = 0.22
_DEFAULT_OCR_CONF = 0.80
_DEFAULT_OCR_SUPPORT = 2
_DEFAULT_OCR_DOMINANCE = 0.60


@dataclass
class _Sample:
    frame: int
    embedding: np.ndarray
    number: int | None
    confidence: float
    quality: float
    cluster: int = -1
    side: str = "uncertain"
    left_distance: float = 1.0
    right_distance: float = 1.0


@dataclass
class GtaSuspect:
    """One suspected identity switch inside a single machine track."""

    samples: list[_Sample]
    left_cluster: int
    right_cluster: int
    left_centroid: np.ndarray
    right_centroid: np.ndarray
    switch_count: int
    refine_frames: tuple[int, ...] = ()
    clean: bool = True
    cluster_labels: tuple[int, ...] = ()
    field_notes: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GtaSideEvidence:
    start_frame: int
    end_frame: int
    sample_count: int
    dominant_number: int | None
    number_support: int
    strong_reads: int
    mean_intra_distance: float


@dataclass(frozen=True)
class GtaSwitchPlan:
    verdict: str
    transition_start: int
    transition_end: int
    switch_count: int
    left: GtaSideEvidence
    right: GtaSideEvidence
    change_point: ChangePoint | None
    reason: str
    deferred: bool


def _pairwise_cosine(vectors: np.ndarray) -> np.ndarray:
    similarity = np.clip(vectors @ vectors.T, -1.0, 1.0)
    return np.clip(1.0 - similarity, 0.0, 2.0)


def _dbscan_cosine(vectors: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Minimal DBSCAN with cosine distance (mirrors ``sklearn.DBSCAN``).

    Core points have at least ``min_samples`` neighbours inside ``eps``
    (including themselves).  Density-reachable border points are assigned to
    the cluster that reaches them; everything else stays noise ``-1``.
    """
    count = len(vectors)
    if count == 0:
        return np.zeros(0, dtype=int)
    distances = _pairwise_cosine(vectors)
    neighbours = [np.flatnonzero(distances[index] <= eps) for index in range(count)]
    labels = np.full(count, -1, dtype=int)
    visited = np.zeros(count, dtype=bool)
    cluster = 0
    for seed_index in range(count):
        if visited[seed_index]:
            continue
        visited[seed_index] = True
        if len(neighbours[seed_index]) < min_samples:
            continue
        labels[seed_index] = cluster
        seeds = list(neighbours[seed_index])
        cursor = 0
        while cursor < len(seeds):
            candidate = int(seeds[cursor])
            cursor += 1
            if not visited[candidate]:
                visited[candidate] = True
                if len(neighbours[candidate]) >= min_samples:
                    seeds.extend(int(item) for item in neighbours[candidate])
            if labels[candidate] == -1:
                labels[candidate] = cluster
        cluster += 1
    return labels


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("GTA splitter received a zero appearance vector")
    return np.asarray(vector / norm, dtype=np.float64)


def _centroid(vectors: Sequence[np.ndarray]) -> np.ndarray:
    return _normalize(np.mean(np.stack(vectors, axis=0), axis=0))


def _encode_crops(
    crops: Sequence[tuple[int, np.ndarray, float]],
    *,
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor | None,
) -> list[_Sample]:
    samples: list[_Sample] = []
    for frame, bgr, quality in sorted(crops, key=lambda item: item[0]):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            embedding = np.asarray(appearance_extractor.extract(rgb).vector, dtype=np.float64)
        except (ValueError, RuntimeError):
            # A refined crop can be blurred/backlit/too small.  It contributes no
            # evidence; dropping it is safer than aborting the whole batch.
            continue
        number, confidence = None, 0.0
        if jersey_extractor is not None:
            prediction = jersey_extractor.extract(rgb)
            number, confidence = prediction.number, prediction.confidence
        samples.append(
            _Sample(
                frame=int(frame),
                embedding=_normalize(embedding),
                number=number,
                confidence=float(confidence),
                quality=float(quality),
            )
        )
    return samples


def _temporal_runs(samples: Sequence[_Sample], labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Return ``(label, start_frame, end_frame)`` runs in temporal order."""
    runs: list[tuple[int, int, int]] = []
    for sample, label in zip(samples, labels, strict=True):
        if runs and runs[-1][0] == int(label):
            runs[-1] = (runs[-1][0], runs[-1][1], sample.frame)
        else:
            runs.append((int(label), sample.frame, sample.frame))
    return runs


def _label_switch_count(runs: Sequence[tuple[int, int, int]]) -> int:
    sequence = [label for label, _start, _end in runs if label != -1]
    return sum(1 for left, right in zip(sequence, sequence[1:]) if left != right)


def _multi_switch_boundary(
    suspect: GtaSuspect,
    *,
    min_side_samples: int,
    min_side_span: int,
) -> tuple[int, list[_Sample], list[_Sample]] | None:
    """Pick the strongest sizeable transition inside a multi-switch track.

    GTA's dominant-pair view cannot name a single cut for a track that visits
    three or more identities.  Instead of deferring the whole track, find a
    temporal run boundary that has enough evidence on both sides and split
    there; the caller recurses into the two halves.
    """
    runs = _temporal_runs(
        suspect.samples, np.asarray([sample.cluster for sample in suspect.samples], dtype=int)
    )
    candidates: list[tuple[float, int, list[_Sample], list[_Sample]]] = []
    for left_run, right_run in zip(runs, runs[1:]):
        left_label, left_start, left_end = left_run
        right_label, right_start, right_end = right_run
        if left_label == -1 or right_label == -1 or left_label == right_label:
            continue
        if left_end - left_start < min_side_span or right_end - right_start < min_side_span:
            continue
        left_samples = [
            sample
            for sample in suspect.samples
            if sample.cluster == left_label and left_start <= sample.frame <= left_end
        ]
        right_samples = [
            sample
            for sample in suspect.samples
            if sample.cluster == right_label and right_start <= sample.frame <= right_end
        ]
        if len(left_samples) < min_side_samples or len(right_samples) < min_side_samples:
            continue
        separation = 1.0 - float(
            _centroid([sample.embedding for sample in left_samples])
            @ _centroid([sample.embedding for sample in right_samples])
        )
        candidates.append((separation, (left_end + right_start) // 2, left_samples, right_samples))
    if not candidates:
        return None
    _separation, _boundary, left_samples, right_samples = max(
        candidates, key=lambda item: (item[0], -item[1])
    )
    return _boundary, left_samples, right_samples


def _dominant_pair(runs: Sequence[tuple[int, int, int]]) -> tuple[int, int] | None:
    sequence = [label for label, _start, _end in runs if label != -1]
    if len(sequence) < 2:
        return None
    counts = Counter(sequence)
    ranked = [label for label, _count in counts.most_common(2)]
    if len(ranked) < 2:
        return None
    left, right = ranked
    if sequence.index(left) > sequence.index(right):
        left, right = right, left
    return left, right


def _refine_frames(
    *,
    track_frames: Sequence[int] | None,
    sampled_frames: set[int],
    boundary_left: int,
    boundary_right: int,
    radius: int,
    limit: int,
) -> tuple[int, ...]:
    if not track_frames or limit <= 0:
        return ()
    lo, hi = boundary_left - radius, boundary_right + radius
    candidates = sorted(
        {int(frame) for frame in track_frames if lo <= frame <= hi} - sampled_frames
    )
    if not candidates:
        return ()
    if len(candidates) > limit:
        picks = np.linspace(0, len(candidates) - 1, num=limit, dtype=int)
        candidates = sorted({candidates[int(index)] for index in picks})
    return tuple(candidates)


def find_gta_suspects(
    crops: Sequence[tuple[int, np.ndarray, float]],
    *,
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor | None = None,
    track_frames: Sequence[int] | None = None,
    eps: float = _DEFAULT_EPS,
    min_samples: int = _DEFAULT_MIN_SAMPLES,
    max_clusters: int = _DEFAULT_MAX_CLUSTERS,
    min_track_samples: int = _DEFAULT_MIN_TRACK_SAMPLES,
    min_side_samples: int = _DEFAULT_MIN_SIDE_SAMPLES,
    min_side_span: int = _DEFAULT_MIN_SIDE_SPAN,
    min_switch_separation: float = _DEFAULT_MIN_SWITCH_SEPARATION,
    refine_radius: int = _DEFAULT_REFINE_RADIUS,
    max_refine_samples: int = _DEFAULT_MAX_REFINE_SAMPLES,
) -> list[GtaSuspect]:
    """Stage 1+2: find one-track switch suspicions and boundary look-closer frames."""
    if len(crops) < min_track_samples:
        return []
    samples = _encode_crops(
        crops,
        appearance_extractor=appearance_extractor,
        jersey_extractor=jersey_extractor,
    )
    vectors = np.stack([sample.embedding for sample in samples], axis=0)
    labels = _dbscan_cosine(vectors, eps=eps, min_samples=min_samples)

    # Only the largest clusters are eligible sides; small clusters and DBSCAN
    # noise stay uncertain instead of being forced onto a side.
    counts = Counter(int(label) for label in labels if label != -1)
    eligible = [
        label for label, count in counts.most_common(max_clusters) if count >= min_side_samples
    ]
    for index, label in enumerate(labels):
        if int(label) not in eligible:
            labels[index] = -1
        samples[index].cluster = int(labels[index])
    runs = _temporal_runs(samples, labels)
    pair = _dominant_pair(runs)
    if pair is None:
        return []
    left_cluster, right_cluster = pair
    left_samples = [
        sample for sample, label in zip(samples, labels, strict=True) if int(label) == left_cluster
    ]
    right_samples = [
        sample for sample, label in zip(samples, labels, strict=True) if int(label) == right_cluster
    ]
    if len(left_samples) < min_side_samples or len(right_samples) < min_side_samples:
        return []
    left_centroid = _centroid([s.embedding for s in left_samples])
    right_centroid = _centroid([s.embedding for s in right_samples])
    separation = 1.0 - float(left_centroid @ right_centroid)
    if separation < min_switch_separation:
        return []
    boundary_left = max(sample.frame for sample in left_samples)
    boundary_right = min(sample.frame for sample in right_samples)
    clean = boundary_left < boundary_right
    switch_count = _label_switch_count(runs)
    if not clean:
        switch_count = max(switch_count, 2)
    span_left = boundary_left - min(sample.frame for sample in left_samples)
    span_right = max(sample.frame for sample in right_samples) - boundary_right
    if switch_count == 1 and (span_left < min_side_span or span_right < min_side_span):
        return []
    refine = _refine_frames(
        track_frames=track_frames,
        sampled_frames={sample.frame for sample in samples},
        boundary_left=boundary_left,
        boundary_right=boundary_right,
        radius=refine_radius,
        limit=max_refine_samples if switch_count == 1 else 0,
    )
    return [
        GtaSuspect(
            samples=samples,
            left_cluster=left_cluster,
            right_cluster=right_cluster,
            left_centroid=left_centroid,
            right_centroid=right_centroid,
            switch_count=switch_count,
            refine_frames=refine,
            clean=clean,
            cluster_labels=tuple(int(label) for label in labels),
            field_notes={"cluster_separation": separation},
        )
    ]


def _assign_sides(suspect: GtaSuspect, extra_samples: Sequence[_Sample]) -> None:
    samples = sorted([*suspect.samples, *extra_samples], key=lambda sample: sample.frame)
    for sample in samples:
        left_distance = 1.0 - float(sample.embedding @ suspect.left_centroid)
        right_distance = 1.0 - float(sample.embedding @ suspect.right_centroid)
        sample.left_distance = left_distance
        sample.right_distance = right_distance
        if (
            left_distance + _ASSIGN_MARGIN < right_distance
            and left_distance <= _ASSIGN_MAX_DISTANCE
        ):
            sample.side = "left"
        elif (
            right_distance + _ASSIGN_MARGIN < left_distance
            and right_distance <= _ASSIGN_MAX_DISTANCE
        ):
            sample.side = "right"
        else:
            sample.side = "uncertain"
    suspect.samples = samples


def _side_evidence(
    samples: Sequence[_Sample],
    *,
    ocr_conf_min: float,
    ocr_support: int,
    ocr_dominance: float,
) -> tuple[GtaSideEvidence, np.ndarray | None]:
    if not samples:
        return (
            GtaSideEvidence(
                start_frame=0,
                end_frame=0,
                sample_count=0,
                dominant_number=None,
                number_support=0,
                strong_reads=0,
                mean_intra_distance=1.0,
            ),
            None,
        )
    centroid = _centroid([sample.embedding for sample in samples])
    intra = float(np.mean([1.0 - float(sample.embedding @ centroid) for sample in samples]))
    strong = [
        sample.number
        for sample in samples
        if sample.number is not None and sample.confidence >= ocr_conf_min
    ]
    dominant: int | None = None
    support = 0
    if strong:
        counts = Counter(strong)
        number, count = counts.most_common(1)[0]
        support = count
        if count >= ocr_support and count / len(strong) >= ocr_dominance:
            dominant = int(number)
    return (
        GtaSideEvidence(
            start_frame=min(sample.frame for sample in samples),
            end_frame=max(sample.frame for sample in samples),
            sample_count=len(samples),
            dominant_number=dominant,
            number_support=support,
            strong_reads=len(strong),
            mean_intra_distance=intra,
        ),
        centroid,
    )


def _expand_transition_window(
    *,
    transition_start: int,
    transition_end: int,
    track_frames: Sequence[int] | None,
) -> tuple[int, int]:
    """Ensure at least one raw observation sits strictly inside the buffer."""
    if not track_frames:
        return transition_start, transition_end
    ordered = sorted(int(frame) for frame in track_frames)
    between = [frame for frame in ordered if transition_start < frame < transition_end]
    if between:
        return transition_start, transition_end
    # Consume the two boundary observations themselves into the buffer so the
    # uncertain frames are isolated instead of being forced onto a side.
    left_pool = [frame for frame in ordered if frame < transition_start]
    right_pool = [frame for frame in ordered if frame > transition_end]
    if left_pool:
        transition_start = left_pool[-1]
    if right_pool:
        transition_end = right_pool[0]
    return transition_start, transition_end


def resolve_gta_suspect(
    suspect: GtaSuspect,
    *,
    extra_crops: Sequence[tuple[int, np.ndarray, float]] = (),
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor | None = None,
    track_frames: Sequence[int] | None = None,
    verify_min_cross: float = _DEFAULT_VERIFY_MIN_CROSS,
    verify_min_margin: float = _DEFAULT_VERIFY_MIN_MARGIN,
    verify_max_intra: float = _DEFAULT_VERIFY_MAX_INTRA,
    ocr_conf_min: float = _DEFAULT_OCR_CONF,
    ocr_support: int = _DEFAULT_OCR_SUPPORT,
    ocr_dominance: float = _DEFAULT_OCR_DOMINANCE,
) -> GtaSwitchPlan:
    """Stage 3+4+5: isolate uncertainty, verify both sides, decide the verdict."""
    extra_samples: list[_Sample] = []
    if extra_crops:
        sampled = {sample.frame for sample in suspect.samples}
        extra_samples = [
            sample
            for sample in _encode_crops(
                [crop for crop in extra_crops if crop[0] not in sampled],
                appearance_extractor=appearance_extractor,
                jersey_extractor=jersey_extractor,
            )
        ]
    _assign_sides(suspect, extra_samples)

    if suspect.switch_count != 1 or not suspect.clean:
        return GtaSwitchPlan(
            verdict="deferred_oscillation",
            transition_start=min(sample.frame for sample in suspect.samples),
            transition_end=max(sample.frame for sample in suspect.samples),
            switch_count=suspect.switch_count,
            left=GtaSideEvidence(0, 0, 0, None, 0, 0, 1.0),
            right=GtaSideEvidence(0, 0, 0, None, 0, 0, 1.0),
            change_point=None,
            reason=(
                f"gta_oscillation:switches={suspect.switch_count},"
                f"clusters={suspect.left_cluster}/{suspect.right_cluster}"
            ),
            deferred=True,
        )

    left_samples = [sample for sample in suspect.samples if sample.side == "left"]
    right_samples = [sample for sample in suspect.samples if sample.side == "right"]
    left, left_centroid = _side_evidence(
        left_samples,
        ocr_conf_min=ocr_conf_min,
        ocr_support=ocr_support,
        ocr_dominance=ocr_dominance,
    )
    right, right_centroid = _side_evidence(
        right_samples,
        ocr_conf_min=ocr_conf_min,
        ocr_support=ocr_support,
        ocr_dominance=ocr_dominance,
    )
    if left_centroid is None or right_centroid is None:
        return GtaSwitchPlan(
            verdict="deferred_ambiguous",
            transition_start=min(sample.frame for sample in suspect.samples),
            transition_end=max(sample.frame for sample in suspect.samples),
            switch_count=1,
            left=left,
            right=right,
            change_point=None,
            reason="gta_no_side_support",
            deferred=True,
        )

    d_cross = 1.0 - float(left_centroid @ right_centroid)
    margin = d_cross - max(left.mean_intra_distance, right.mean_intra_distance)
    appearance_verified = (
        d_cross >= verify_min_cross
        and margin >= verify_min_margin
        and max(left.mean_intra_distance, right.mean_intra_distance) <= verify_max_intra
    )
    same_number = left.dominant_number is not None and left.dominant_number == right.dominant_number
    conflicting_number = (
        left.dominant_number is not None
        and right.dominant_number is not None
        and left.dominant_number != right.dominant_number
    )

    boundary_left = left.end_frame
    boundary_right = right.start_frame
    if boundary_left >= boundary_right:
        return GtaSwitchPlan(
            verdict="deferred_ambiguous",
            transition_start=boundary_left,
            transition_end=boundary_right,
            switch_count=1,
            left=left,
            right=right,
            change_point=None,
            reason=f"gta_side_interleaved:left_end={boundary_left},right_start={boundary_right}",
            deferred=True,
        )
    transition_start, transition_end = _expand_transition_window(
        transition_start=boundary_left,
        transition_end=boundary_right,
        track_frames=track_frames,
    )

    # A shared jersey number used to be an unconditional keep.  OCR reads are
    # sparse and can be wrong, so same-number now only keeps the track when the
    # number is strongly supported on both sides AND appearance stays cohesive.
    same_number_keep = (
        same_number
        and left.number_support >= 3
        and right.number_support >= 3
        and d_cross < verify_min_cross * 0.75
    )
    if same_number_keep:
        verdict = "same_identity"
        reason = (
            f"gta_same_number_strong={left.dominant_number},"
            f"support={left.number_support}/{right.number_support},d_cross={d_cross:.3f}"
        )
        deferred = False
        change_point = None
    elif conflicting_number:
        verdict = "verified_ocr"
        reason = (
            f"gta_ocr_switch={left.dominant_number}->{right.dominant_number},"
            f"support={left.number_support}/{right.number_support},d_cross={d_cross:.3f}"
        )
        deferred = False
        change_point = _make_change_point(
            transition_start=transition_start,
            transition_end=transition_end,
            d_cross=d_cross,
            margin=margin,
            left=left,
            right=right,
            reason=reason,
        )
    elif appearance_verified:
        verdict = "verified_appearance"
        reason = (
            f"gta_appearance_switch:d_cross={d_cross:.3f},margin={margin:.3f},"
            f"intra={left.mean_intra_distance:.3f}/{right.mean_intra_distance:.3f}"
        )
        if same_number:
            reason = (
                f"gta_same_number_overridden={left.dominant_number},"
                f"support={left.number_support}/{right.number_support},{reason}"
            )
        deferred = False
        change_point = _make_change_point(
            transition_start=transition_start,
            transition_end=transition_end,
            d_cross=d_cross,
            margin=margin,
            left=left,
            right=right,
            reason=reason,
        )
    elif same_number:
        verdict = "deferred_ambiguous"
        reason = (
            f"gta_same_number_unconfirmed={left.dominant_number},"
            f"support={left.number_support}/{right.number_support},d_cross={d_cross:.3f}"
        )
        deferred = True
        change_point = None
    else:
        verdict = "deferred_ambiguous"
        reason = (
            f"gta_unverified:d_cross={d_cross:.3f},margin={margin:.3f},"
            f"intra={left.mean_intra_distance:.3f}/{right.mean_intra_distance:.3f},"
            f"numbers={left.dominant_number}/{right.dominant_number}"
        )
        deferred = True
        change_point = None

    return GtaSwitchPlan(
        verdict=verdict,
        transition_start=transition_start,
        transition_end=transition_end,
        switch_count=1,
        left=left,
        right=right,
        change_point=change_point,
        reason=reason,
        deferred=deferred,
    )


def _boundary_plan(
    *,
    left_samples: Sequence[_Sample],
    right_samples: Sequence[_Sample],
    track_frames: Sequence[int] | None,
) -> GtaSwitchPlan | None:
    """Verify a recursive partition boundary as an appearance switch."""
    left, left_centroid = _side_evidence(
        left_samples,
        ocr_conf_min=_DEFAULT_OCR_CONF,
        ocr_support=_DEFAULT_OCR_SUPPORT,
        ocr_dominance=_DEFAULT_OCR_DOMINANCE,
    )
    right, right_centroid = _side_evidence(
        right_samples,
        ocr_conf_min=_DEFAULT_OCR_CONF,
        ocr_support=_DEFAULT_OCR_SUPPORT,
        ocr_dominance=_DEFAULT_OCR_DOMINANCE,
    )
    if left_centroid is None or right_centroid is None:
        return None
    d_cross = 1.0 - float(left_centroid @ right_centroid)
    margin = d_cross - max(left.mean_intra_distance, right.mean_intra_distance)
    if (
        d_cross < _DEFAULT_VERIFY_MIN_CROSS
        or margin < _DEFAULT_VERIFY_MIN_MARGIN
        or max(left.mean_intra_distance, right.mean_intra_distance) > _DEFAULT_VERIFY_MAX_INTRA
    ):
        return None
    transition_start = left.end_frame
    transition_end = right.start_frame
    if transition_start >= transition_end:
        return None
    transition_start, transition_end = _expand_transition_window(
        transition_start=transition_start,
        transition_end=transition_end,
        track_frames=track_frames,
    )
    reason = (
        f"gta_recursive_partition:d_cross={d_cross:.3f},margin={margin:.3f},"
        f"intra={left.mean_intra_distance:.3f}/{right.mean_intra_distance:.3f}"
    )
    return GtaSwitchPlan(
        verdict="verified_appearance",
        transition_start=transition_start,
        transition_end=transition_end,
        switch_count=1,
        left=left,
        right=right,
        change_point=_make_change_point(
            transition_start=transition_start,
            transition_end=transition_end,
            d_cross=d_cross,
            margin=margin,
            left=left,
            right=right,
            reason=reason,
        ),
        reason=reason,
        deferred=False,
    )


def split_track_gta(
    crops: Sequence[tuple[int, np.ndarray, float]],
    *,
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor | None = None,
    track_frames: Sequence[int] | None = None,
    extra_crops: Sequence[tuple[int, np.ndarray, float]] = (),
    depth: int = 0,
    max_depth: int = 3,
    min_track_samples: int = _DEFAULT_MIN_TRACK_SAMPLES,
) -> list[GtaSwitchPlan]:
    """Recursively split a track that visits more than two identities.

    The original adapter resolved exactly one dominant pair and deferred every
    oscillating track as a whole.  Here a verified cut is emitted and both
    temporal sides are re-examined; a multi-switch track is first divided at its
    strongest sizeable run boundary and each half is recursed.  Ambiguous
    single switches still return a deferred plan, so the caller can quarantine
    the track without inventing a cut.
    """
    if depth > max_depth or len(crops) < min_track_samples:
        return []
    suspects = find_gta_suspects(
        crops,
        appearance_extractor=appearance_extractor,
        jersey_extractor=jersey_extractor,
        track_frames=track_frames,
        min_track_samples=min_track_samples,
    )
    if not suspects:
        return []
    suspect = suspects[0]
    plan = resolve_gta_suspect(
        suspect,
        extra_crops=extra_crops if depth == 0 else (),
        appearance_extractor=appearance_extractor,
        jersey_extractor=jersey_extractor,
        track_frames=track_frames,
    )
    child_min = max(6, min_track_samples - 4)

    if plan.deferred and suspect.switch_count > 1 and depth < max_depth:
        split = _multi_switch_boundary(
            suspect,
            min_side_samples=_DEFAULT_MIN_SIDE_SAMPLES,
            min_side_span=_DEFAULT_MIN_SIDE_SPAN,
        )
        if split is not None:
            boundary, boundary_left, boundary_right = split
            left = [crop for crop in crops if crop[0] <= boundary]
            right = [crop for crop in crops if crop[0] > boundary]
            if len(left) >= child_min and len(right) >= child_min:
                plans = []
                boundary_plan = _boundary_plan(
                    left_samples=boundary_left,
                    right_samples=boundary_right,
                    track_frames=track_frames,
                )
                if boundary_plan is not None:
                    plans.append(boundary_plan)
                plans.extend(
                    split_track_gta(
                        left,
                        appearance_extractor=appearance_extractor,
                        jersey_extractor=jersey_extractor,
                        track_frames=track_frames,
                        depth=depth + 1,
                        max_depth=max_depth,
                        min_track_samples=child_min,
                    )
                )
                plans.extend(
                    split_track_gta(
                        right,
                        appearance_extractor=appearance_extractor,
                        jersey_extractor=jersey_extractor,
                        track_frames=track_frames,
                        depth=depth + 1,
                        max_depth=max_depth,
                        min_track_samples=child_min,
                    )
                )
                return plans or [plan]

    if plan.change_point is not None and not plan.deferred and depth < max_depth:
        left = [crop for crop in crops if crop[0] <= plan.transition_start]
        right = [crop for crop in crops if crop[0] >= plan.transition_end]
        plans = [plan]
        if len(left) >= child_min:
            plans.extend(
                split_track_gta(
                    left,
                    appearance_extractor=appearance_extractor,
                    jersey_extractor=jersey_extractor,
                    track_frames=track_frames,
                    depth=depth + 1,
                    max_depth=max_depth,
                    min_track_samples=child_min,
                )
            )
        if len(right) >= child_min:
            plans.extend(
                split_track_gta(
                    right,
                    appearance_extractor=appearance_extractor,
                    jersey_extractor=jersey_extractor,
                    track_frames=track_frames,
                    depth=depth + 1,
                    max_depth=max_depth,
                    min_track_samples=child_min,
                )
            )
        return plans
    return [plan]


def _make_change_point(
    *,
    transition_start: int,
    transition_end: int,
    d_cross: float,
    margin: float,
    left: GtaSideEvidence,
    right: GtaSideEvidence,
    reason: str,
) -> ChangePoint:
    return ChangePoint(
        left_frame=transition_start,
        right_frame=transition_end,
        transition_start=transition_start,
        transition_end=transition_end,
        d_step=d_cross,
        d_sat=0.0,
        chi2=0.0,
        d_cross=d_cross,
        margin=margin,
        reason=reason,
        left_number=left.dominant_number,
        right_number=right.dominant_number,
        ocr_purity=0.0,
    )


def merge_gta_change_point(
    existing: list[ChangePoint], candidate: ChangePoint, *, tolerance: int = 24
) -> bool:
    """Append a verified GTA cut unless it duplicates a calibrated cut.

    The calibrated splitter remains authoritative: GTA is a complement, so an
    existing cut is never replaced or removed.  A candidate whose transition
    window sits within ``tolerance`` frames of an existing one is treated as the
    same switch.  Returns ``True`` when the candidate was appended.
    """
    duplicate = any(
        abs(candidate.transition_start - old.transition_start) <= tolerance
        and abs(candidate.transition_end - old.transition_end) <= tolerance
        for old in existing
    )
    if duplicate:
        return False
    existing.append(candidate)
    existing.sort(key=lambda item: item.transition_start)
    return True
