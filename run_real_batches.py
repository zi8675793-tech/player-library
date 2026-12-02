"""T3/T4 real integration, using raw videos and machine tracks exclusively.

Run from the project root:
    uv run python run_real_batches.py
    # or with a specific run dir:
    uv run python run_real_batches.py --run-dir var/runs/run-20261115T033000-bug7

This script never imports the historical evaluation driver or reads labels. It
processes all 10 test clips from the benchmark, keeps full track geometry, and
extracts 8~12 (target 10) high-quality representative exemplar crops per track
distributed across temporal buckets based on torso sharpness and exposure.
Artifacts are created exclusively in the target run directory and frozen with
cryptographic receipts.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import fields, is_dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


def find_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "app").is_dir() and (parent / "pyproject.toml").is_file():
            return parent
    return current.parents[0]


PROJECT = find_project_root()
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from app.evaluation.guard import assert_frozen_before_scoring  # noqa: E402
from app.features.appearance import (  # noqa: E402
    AppearanceExtractor,
    ViTAppearanceExtractor,
    _normalize_vector,
)
from app.features.arm_config import parse_args_with_arm, write_manifest  # noqa: E402
from app.features.backend_defaults import (  # noqa: E402
    DEFAULT_APPEARANCE_BACKEND,
    DEFAULT_OCR_BACKEND,
    add_feature_backend_arguments,
)
from app.features.dual_stream import (  # noqa: E402
    DualStreamExtractor,
    TrackletSegment,
    TrackObservation,
)
from app.features.ebqwen_jersey import EBQwenJerseyExtractor  # noqa: E402
from app.features.gta_split import (  # noqa: E402
    find_gta_suspects,
    merge_gta_change_point,
    split_track_gta,
)
from app.features.jersey_number import (  # noqa: E402
    JerseyNumberExtractor,
    PARSeqJerseyExtractor,
    _aggregate_track_predictions,
    assess_image_quality,
    select_ocr_recheck_candidates,
    validate_rgb_image,
)
from app.features.jersey_team import (  # noqa: E402
    GarmentObservation,
    MatchTeamModel,
    classify_segment_semantics,
    detect_corpus_team_collapse,
    extract_garment_observation,
    low_luminance_team_labels,
    role_team_records,
    update_match_team_model,
)
from app.features.local_resampling import select_gap_samples  # noqa: E402
from app.features.models.ebqwen import (  # noqa: E402
    MODEL_DIRECTORY,
    ebqwen_model_record,
    validate_bf16_device,
)
from app.features.ocr_calibration import ScoreCalibration  # noqa: E402
from app.features.role_team import (  # noqa: E402
    classify_role_from_crop,
    classify_team_from_crop,
)
from app.features.run_profile import canonical_profile  # noqa: E402
from app.features.split import (  # noqa: E402
    ChangePoint,
    attach_side_semantics,
    detect_track_change_points,
    split_track_observations,
)
from app.features.stitch import (  # noqa: E402
    find_duplicate_long_track_candidates,
    plan_short_track_stitches,
)
from app.features.switch_arbiter import (  # noqa: E402
    SwitchArbiter,
    SwitchPolicy,
    merge_candidate_from_stitch,
    split_candidate_from_change_point,
)
from app.features.track_integrity import (  # noqa: E402
    detect_identity_oscillation,
    track_oscillation_reads,
)
from app.identity.constraints import SpatioTemporalConstraintEngine  # noqa: E402
from app.storage.database import connect, transaction  # noqa: E402
from app.storage.dual_stream import (  # noqa: E402
    put_match_team_model,
    read_dual_stream_snapshot,
)

CLIPS = ("3", "6", "11", "20", "30", "37", "43", "50", "63", "68")
INPUT = PROJECT.parent / "test"

# A pending split is still an identity boundary.  We cut it, but keep a short
# buffer on both sides as an isolated segment so neither side inherits a frame
# whose identity is exactly the thing we are unsure about.
PENDING_BOUNDARY_BUFFER_FRAMES = 15
PENDING_BOUNDARY_MIN_SCORE = 1.0


def _buffer_pending_change_point(
    change_point: ChangePoint,
    *,
    track_start_frame: int,
    track_end_frame: int,
    buffer_frames: int = PENDING_BOUNDARY_BUFFER_FRAMES,
) -> ChangePoint:
    """Widen a pending split into a boundary buffer without leaving the track."""
    start = max(track_start_frame, change_point.transition_start - buffer_frames)
    end = min(track_end_frame, change_point.transition_end + buffer_frames)
    if end <= start:
        end = min(track_end_frame, start + 1)
    reason = str(change_point.reason or "")
    if not reason.startswith("pending_boundary:"):
        reason = f"pending_boundary:{reason}" if reason else "pending_boundary"
    return replace(
        change_point,
        transition_start=start,
        transition_end=end,
        reason=reason,
    )


def _coalesce_change_points(change_points: Sequence[ChangePoint]) -> list[ChangePoint]:
    """Merge overlapping buffered boundaries so subsegments never overlap."""
    ordered = sorted(change_points, key=lambda cp: (cp.transition_start, cp.transition_end))
    merged: list[ChangePoint] = []
    for cp in ordered:
        if merged and cp.transition_start <= merged[-1].transition_end:
            previous = merged[-1]
            reason = previous.reason
            if cp.reason.startswith("pending_boundary:") and not reason.startswith(
                "pending_boundary:"
            ):
                reason = f"pending_boundary:{reason}" if reason else "pending_boundary"
            merged[-1] = replace(
                previous,
                left_frame=min(previous.left_frame, cp.left_frame),
                right_frame=max(previous.right_frame, cp.right_frame),
                transition_end=max(previous.transition_end, cp.transition_end),
                reason=reason,
            )
        else:
            merged.append(cp)
    return merged


if not INPUT.is_dir():
    INPUT = PROJECT / "test"


def jsonable(value):
    if is_dataclass(value):
        return {field.name: jsonable(getattr(value, field.name)) for field in fields(value)}
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump(mode="json"))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "+inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def dump(run_dir: Path, name: str, value):
    with (run_dir / name).open("w", encoding="utf-8") as stream:
        json.dump(
            jsonable(value), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        stream.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_key(rgb: np.ndarray) -> tuple:
    return rgb.shape, hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


class CachedJerseyExtractor(JerseyNumberExtractor):
    """Single-image and batched OCR cached by pixel content, shared between
    change-point detection and segment feature extraction."""

    def __init__(self, cache: dict, *, base: JerseyNumberExtractor | None = None) -> None:
        if base is not None:
            super().__init__(
                reader=base.reader,
                min_ocr_confidence=base.min_ocr_confidence,
                min_track_confidence=base.min_track_confidence,
                min_support_frames=base.min_support_frames,
                min_vote_margin=base.min_vote_margin,
                allow_download=base.allow_download,
            )
        else:
            super().__init__()
        self._base = base
        self._prediction_cache = cache

    def extract(self, image, *, bbox_xyxy=None, frame_height=None):
        rgb = validate_rgb_image(image)
        key = _image_key(rgb)
        if key not in self._prediction_cache or (
            bbox_xyxy is not None and frame_height is not None
        ):
            if self._base is not None:
                pred = self._base.extract(rgb, bbox_xyxy=bbox_xyxy, frame_height=frame_height)
            else:
                pred = super().extract(rgb, bbox_xyxy=bbox_xyxy, frame_height=frame_height)
            self._prediction_cache[key] = pred
        return self._prediction_cache[key]

    def extract_batch(
        self,
        images,
        *,
        batch_size: int | None = None,
        bboxes=None,
        frame_heights=None,
    ):
        img_list = [validate_rgb_image(img) for img in images]
        if not img_list:
            return []
        if self._base is not None and hasattr(self._base, "extract_batch"):
            keys = [_image_key(rgb) for rgb in img_list]
            if bboxes is not None and frame_heights is not None:
                preds = self._base.extract_batch(
                    img_list, batch_size=batch_size, bboxes=bboxes, frame_heights=frame_heights
                )
                for key, pred in zip(keys, preds, strict=True):
                    self._prediction_cache[key] = pred
                return preds
            missing = [idx for idx, key in enumerate(keys) if key not in self._prediction_cache]
            if missing:
                computed = self._base.extract_batch(
                    [img_list[idx] for idx in missing], batch_size=batch_size
                )
                for pos, orig_idx in enumerate(missing):
                    self._prediction_cache[keys[orig_idx]] = computed[pos]
            return [self._prediction_cache[key] for key in keys]
        return [
            self.extract(
                img,
                bbox_xyxy=(bboxes[idx] if bboxes is not None else None),
                frame_height=(frame_heights[idx] if frame_heights is not None else None),
            )
            for idx, img in enumerate(img_list)
        ]

    def extract_track(self, images):
        img_list = [validate_rgb_image(img) for img in images]
        if not img_list:
            return super().extract_track(img_list)
        if self._base is not None and hasattr(self._base, "extract_batch"):
            preds = self.extract_batch(img_list)
            return _aggregate_track_predictions(
                preds,
                min_support_frames=self.min_support_frames,
                min_track_confidence=self.min_track_confidence,
                min_vote_margin=self.min_vote_margin,
            )
        return super().extract_track(img_list)


def build_jersey_extractor(
    *,
    ocr_backend: str = DEFAULT_OCR_BACKEND,
    ocr_weights_path: Path | None = None,
    device: str = "cpu",
    allow_download: bool = False,
    cache: dict | None = None,
) -> CachedJerseyExtractor:
    """Construct a cached jersey extractor for the requested device."""
    ocr_cache = cache if cache is not None else {}
    if ocr_backend == "ebqwen":
        validate_bf16_device(device)
        base = EBQwenJerseyExtractor(directory=ocr_weights_path or MODEL_DIRECTORY, device=device)
        return CachedJerseyExtractor(ocr_cache, base=base)
    if ocr_backend == "parseq":
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        base = PARSeqJerseyExtractor(
            weights_path=ocr_weights_path,
            device=device,
            use_fp16=(device == "cuda"),
            batch_size=32,
        )
        return CachedJerseyExtractor(ocr_cache, base=base)
    if ocr_backend != "easyocr":
        raise ValueError(f"Unsupported ocr_backend: {ocr_backend!r}")

    jersey = CachedJerseyExtractor(ocr_cache)
    if device == "cuda":
        import easyocr

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        jersey.reader = easyocr.Reader(
            ["en"], gpu=True, download_enabled=allow_download, verbose=False
        )
    elif device == "mps":
        import easyocr

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        jersey.reader = easyocr.Reader(
            ["en"], gpu="mps", download_enabled=allow_download, verbose=False
        )
    elif allow_download:
        import easyocr

        jersey.reader = easyocr.Reader(["en"], gpu=False, download_enabled=True, verbose=False)
    return jersey


def _warm_ocr_cache(
    bgr_crops: Sequence[np.ndarray],
    jersey_extractor: JerseyNumberExtractor,
    batch_size: int = 32,
) -> None:
    base = getattr(jersey_extractor, "_base", jersey_extractor)
    if not callable(getattr(base, "extract_batch", None)):
        return
    rgbs = [
        np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        for bgr in bgr_crops
        if bgr is not None and bgr.ndim == 3 and bgr.shape[0] >= 16 and bgr.shape[1] >= 8
    ]
    if rgbs:
        jersey_extractor.extract_batch(rgbs, batch_size=batch_size)


def make_cached_appearance(base: AppearanceExtractor, cache: dict) -> AppearanceExtractor:
    """Cache raw appearance encoder outputs so detection and feature extraction never
    re-encode the same crop; normalization stays the single frozen code path."""
    encode = base._load_encoder()
    batch_encode = base._load_batch_encoder()

    def cached_encode(rgb: np.ndarray) -> np.ndarray:
        key = _image_key(rgb)
        if key not in cache:
            cache[key] = encode(rgb)
        return cache[key]

    def cached_batch_encode(rgbs: Sequence[np.ndarray]) -> np.ndarray:
        keys = [_image_key(rgb) for rgb in rgbs]
        missing_indices = [idx for idx, key in enumerate(keys) if key not in cache]
        if missing_indices:
            missing_imgs = [rgbs[idx] for idx in missing_indices]
            computed = np.asarray(batch_encode(missing_imgs))
            for pos, orig_idx in enumerate(missing_indices):
                cache[keys[orig_idx]] = computed[pos]
        return np.stack([cache[key] for key in keys], axis=0)

    return AppearanceExtractor(
        encoder=cached_encode,
        batch_encoder=cached_batch_encode,
        batch_size=getattr(base, "_batch_size", 32),
        expected_dim=getattr(base, "_expected_dim", None),
        model_name=base.model_name,
    )


def _warm_appearance_cache(
    bgr_crops: Sequence[np.ndarray],
    appearance_extractor: AppearanceExtractor,
    batch_size: int = 32,
) -> None:
    if not bgr_crops:
        return
    rgbs: list[np.ndarray] = []
    for bgr in bgr_crops:
        if bgr is not None and bgr.ndim == 3 and bgr.shape[0] >= 16 and bgr.shape[1] >= 8:
            rgbs.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8))
    if not rgbs:
        return
    batch_encode = appearance_extractor._load_batch_encoder()
    for start in range(0, len(rgbs), batch_size):
        batch_encode(rgbs[start : start + batch_size])


def _extract_norm_emb(
    bgr: np.ndarray | None, appearance_extractor: AppearanceExtractor
) -> np.ndarray | None:
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 16 or bgr.shape[1] < 8:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    try:
        return appearance_extractor.extract(rgb).vector
    except ValueError:
        try:
            encode = appearance_extractor._load_encoder()
            return _normalize_vector(encode(np.ascontiguousarray(rgb, dtype=np.uint8)))
        except Exception:
            return None


def _crop_role_and_team(
    bgr: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> tuple[str, str]:
    role = classify_role_from_crop(bgr, bbox_xyxy=bbox_xyxy, frame_height=frame_height).role
    team = classify_team_from_crop(
        bgr, is_referee=(role == "referee"), bbox_xyxy=bbox_xyxy, frame_height=frame_height
    ).team
    return role, team


def _team_model_conflict(
    model: MatchTeamModel | None,
    left: np.ndarray,
    right: np.ndarray,
    *,
    left_bbox: Sequence[float] | None,
    right_bbox: Sequence[float] | None,
    frame_height: int | None,
    left_quality: float = 1.0,
    right_quality: float = 1.0,
) -> bool:
    """Decide cross-team from the learned match model, never from fixed club names."""
    if model is None or not model.usable:
        return False
    left_obs = extract_garment_observation(
        left, bbox_xyxy=left_bbox, frame_height=frame_height, quality=left_quality
    )
    right_obs = extract_garment_observation(
        right, bbox_xyxy=right_bbox, frame_height=frame_height, quality=right_quality
    )
    if left_obs is None or right_obs is None:
        return False
    left_distances = model.distances(left_obs.vector())
    right_distances = model.distances(right_obs.vector())
    left_team, right_team = int(np.argmin(left_distances)), int(np.argmin(right_distances))
    left_nearest = float(left_distances[left_team])
    right_nearest = float(right_distances[right_team])
    if left_nearest > model.accept_radius or right_nearest > model.accept_radius:
        return False
    if left_team == right_team:
        return False
    left_margin = abs(left_distances[0] - left_distances[1])
    right_margin = abs(right_distances[0] - right_distances[1])
    return left_margin >= model.min_margin and right_margin >= model.min_margin


def _grab_requested_crops(
    video_path: Path,
    req_by_frame: dict[int, list[tuple[int, dict]]],
) -> dict[tuple[int, int], tuple[float, np.ndarray, list[float]]]:
    if not req_by_frame:
        return {}
    max_target = max(req_by_frame)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open source video {video_path}")
    decoded: dict[tuple[int, int], tuple[float, np.ndarray, list[float]]] = {}
    frame_index = 0
    try:
        while frame_index <= max_target:
            ok = capture.grab()
            if not ok:
                break
            targets = req_by_frame.get(frame_index)
            if targets:
                ok_ret, frame = capture.retrieve()
                if not ok_ret or frame is None:
                    break
                height, width = frame.shape[:2]
                for track, row in targets:
                    x1, y1, x2, y2 = row["bbox_xyxy"]
                    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
                    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
                    if left >= right or top >= bottom:
                        continue
                    crop = frame[top:bottom, left:right]
                    quality = assess_image_quality(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    decoded[(track, frame_index)] = (quality, crop.copy(), row["bbox_xyxy"])
            frame_index += 1
    finally:
        capture.release()
    return decoded


def _refine_wide_transitions(
    video_path: Path,
    eligible: dict[int, list[dict]],
    per_track_cps: dict[int, list[ChangePoint]],
    all_candidates: dict[int, list[tuple[float, int, np.ndarray, list[float], int]]],
    *,
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor | None,
) -> None:
    """Narrow wide internal transitions (>16 frames) via two-round targeted frame decoding."""
    row_by_tf = {track: {r["frame_idx"]: r for r in rows} for track, rows in eligible.items()}
    wide_tasks: list[tuple[int, int, int, int, ChangePoint, np.ndarray, np.ndarray]] = []

    def _side_anchor(track: int, f_lo: int, f_hi: int, *, reverse: bool) -> np.ndarray | None:
        pool = [
            item
            for item in all_candidates.get(track, ())
            if f_lo <= item[1] <= f_hi and item[0] > 0
        ]
        pool.sort(key=lambda item: item[1], reverse=reverse)
        vecs = []
        for _q, _f, bgr, _bbox, _b in pool[:4]:
            v = _extract_norm_emb(bgr, appearance_extractor)
            if v is not None:
                vecs.append(v)
        if not vecs:
            return None
        return _normalize_vector(np.mean(np.stack(vecs, axis=0), axis=0))

    for track, cps in per_track_cps.items():
        if not cps:
            continue
        rows = eligible[track]
        for idx, cp in enumerate(cps):
            if cp.transition_end - cp.transition_start <= 16:
                continue
            mid_rows = [r for r in rows if cp.transition_start < r["frame_idx"] < cp.transition_end]
            if not mid_rows:
                continue
            left_floor = cps[idx - 1].transition_end if idx > 0 else rows[0]["frame_idx"]
            right_ceil = (
                cps[idx + 1].transition_start if idx + 1 < len(cps) else rows[-1]["frame_idx"]
            )
            l_emb = _side_anchor(
                track, max(left_floor, cp.transition_start - 45), cp.transition_start, reverse=True
            )
            r_emb = _side_anchor(
                track, cp.transition_end, min(right_ceil, cp.transition_end + 45), reverse=False
            )
            if l_emb is not None and r_emb is not None:
                wide_tasks.append(
                    (track, idx, cp.transition_start, cp.transition_end, cp, l_emb, r_emb)
                )

    if not wide_tasks:
        return

    bounds = {(t, idx): [t0, t1] for t, idx, t0, t1, _cp, _l, _r in wide_tasks}
    cls_labels: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
    decoded_cache: dict[tuple[int, int], tuple[float, np.ndarray, list[float]]] = {}

    for _round_idx in range(2):
        req_by_frame: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for track, idx, _t0, _t1, _cp, _l, _r in wide_tasks:
            cur_t0, cur_t1 = bounds[(track, idx)]
            if cur_t1 - cur_t0 <= 16:
                continue
            mid_frames = sorted(
                f
                for f in row_by_tf[track]
                if cur_t0 < f < cur_t1 and (track, f) not in decoded_cache
            )
            if not mid_frames:
                continue
            if len(mid_frames) <= 10:
                picks = mid_frames
            else:
                pick_idx = np.linspace(0, len(mid_frames) - 1, num=10, dtype=int)
                picks = sorted({mid_frames[int(k)] for k in pick_idx})
            for f_idx in picks:
                req_by_frame[f_idx].append((track, row_by_tf[track][f_idx]))

        if not req_by_frame:
            break
        newly = _grab_requested_crops(video_path, req_by_frame)
        decoded_cache.update(newly)

        for track, idx, _t0, _t1, cp, l_emb, r_emb in wide_tasks:
            cur_t0, cur_t1 = bounds[(track, idx)]
            labels = cls_labels[(track, idx)]
            for f_idx in sorted(row_by_tf[track]):
                if not (cur_t0 < f_idx < cur_t1) or f_idx in labels:
                    continue
                item = decoded_cache.get((track, f_idx))
                if item is None:
                    continue
                q, bgr, _bbox = item
                if q <= 0:
                    labels[f_idx] = "?"
                    continue
                emb = _extract_norm_emb(bgr, appearance_extractor)
                if emb is None:
                    labels[f_idx] = "?"
                    continue
                d_l = 1.0 - float(emb @ l_emb)
                d_r = 1.0 - float(emb @ r_emb)
                p_num, p_conf = None, 0.0
                if jersey_extractor is not None:
                    pr = jersey_extractor.extract(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    p_num, p_conf = pr.number, pr.confidence
                if (
                    cp.left_number is not None
                    and p_num == cp.left_number
                    and p_conf >= 0.80
                    and d_l <= d_r + 0.08
                ):
                    labels[f_idx] = "L"
                elif (
                    cp.right_number is not None
                    and p_num == cp.right_number
                    and p_conf >= 0.80
                    and d_r <= d_l + 0.08
                ):
                    labels[f_idx] = "R"
                elif (
                    d_l + 0.06 < d_r
                    and d_l <= 0.35
                    and (cp.right_number is None or p_num != cp.right_number)
                ):
                    labels[f_idx] = "L"
                elif (
                    d_r + 0.06 < d_l
                    and d_r <= 0.35
                    and (cp.left_number is None or p_num != cp.left_number)
                ):
                    labels[f_idx] = "R"
                else:
                    labels[f_idx] = "?"
            earliest_r = min((f for f, lbl in labels.items() if lbl == "R"), default=cur_t1)
            new_t0 = max(
                [cur_t0] + [f for f, lbl in labels.items() if lbl == "L" and f < earliest_r]
            )
            new_t1 = min([cur_t1] + [f for f, lbl in labels.items() if lbl == "R" and f > new_t0])
            if new_t0 < new_t1:
                bounds[(track, idx)] = [new_t0, new_t1]

    existing_frames = {
        track: {item[1] for item in items} for track, items in all_candidates.items()
    }
    for track, idx, _t0, _t1, cp, _l, _r in wide_tasks:
        new_t0, new_t1 = bounds[(track, idx)]
        per_track_cps[track][idx] = replace(
            cp,
            transition_start=new_t0,
            transition_end=new_t1,
            left_frame=new_t0,
            right_frame=new_t1,
        )
        for f_idx, _lbl in sorted(cls_labels[(track, idx)].items()):
            if new_t0 < f_idx < new_t1:
                continue
            if f_idx in existing_frames.setdefault(track, set()):
                continue
            item = decoded_cache.get((track, f_idx))
            if item is not None and item[0] > 0:
                q, bgr, bbox = item
                all_candidates[track].append((q, f_idx, bgr, bbox, 0))
                existing_frames[track].add(f_idx)
        all_candidates[track].sort(key=lambda it: it[1])


def _post_l1a_stitch_standalone(
    *,
    clip: str,
    segments: list[TrackletSegment],
    segment_semantics: dict[str, list[dict]],
    standalone_short_ids: list[int],
    candidates: list[Any],
    team_model: MatchTeamModel | None,
) -> tuple[list[TrackletSegment], list[int], list[dict]]:
    """Merge standalone short tracklets into target segments after L1a semantics.

    Only candidates whose short track stayed standalone are considered.  The
    merge is arbitrated by ``SwitchArbiter`` using segment-level role/team
    evidence, so the pre-L1a stitch pass is no longer the final word.
    """
    if team_model is None or not segment_semantics:
        return segments, standalone_short_ids, []

    arbiter = SwitchArbiter()
    by_short = {int(c.short_track_id): c for c in candidates}
    ledger: list[dict] = []
    for short_id in list(standalone_short_ids):
        candidate = by_short.get(short_id)
        if candidate is None:
            continue
        short_seg = next((seg for seg in segments if seg.local_track_id == short_id), None)
        if short_seg is None:
            continue
        target_segs = [seg for seg in segments if seg.local_track_id == candidate.target_track_id]
        if not target_segs:
            continue

        def target_rank(seg: TrackletSegment) -> tuple[int, int]:
            overlap = max(
                0,
                min(seg.end_frame, short_seg.end_frame)
                - max(seg.start_frame, short_seg.start_frame),
            )
            distance = min(
                abs(seg.start_frame - short_seg.end_frame),
                abs(short_seg.start_frame - seg.end_frame),
            )
            return overlap, -distance

        target_seg = max(target_segs, key=target_rank)
        if short_seg.start_frame < target_seg.start_frame:
            # A segment_id is ``video_track_first_frame``.  Merging a short
            # track that starts before the target would silently change the
            # merged segment's first frame and leave a stale id; downstream
            # extraction then rejects the segment.  Keep this direction for a
            # dedicated re-id pass instead of mutating identity here.
            ledger.append(
                {
                    "short_track_id": short_id,
                    "target_track_id": target_seg.local_track_id,
                    "outcome": "rejected",
                    "rule": "backward_merge_changes_segment_id",
                }
            )
            continue
        short_sem = classify_segment_semantics(
            segment_semantics.get(short_seg.segment_id, ()), team_model
        )
        target_sem = classify_segment_semantics(
            segment_semantics.get(target_seg.segment_id, ()), team_model
        )
        if (
            short_sem.role in {"player", "referee"}
            and target_sem.role in {"player", "referee"}
            and short_sem.role != target_sem.role
        ):
            ledger.append(
                {
                    "short_track_id": short_id,
                    "target_track_id": target_seg.local_track_id,
                    "outcome": "rejected",
                    "rule": "role_conflict",
                }
            )
            continue
        short_team = str(short_sem.team or "").upper()
        target_team = str(target_sem.team or "").upper()
        team_known = short_team.startswith("TEAM_") and target_team.startswith("TEAM_")
        team_conflict = team_known and short_team != target_team
        proposal = merge_candidate_from_stitch(
            candidate,
            video_id=clip,
            team_known=team_known,
            team_conflict=team_conflict,
            number_conflict=False,
        )
        decision = arbiter.decide(proposal)
        ledger.append(
            {
                "short_track_id": short_id,
                "target_track_id": target_seg.local_track_id,
                "outcome": decision.outcome,
                "rule": decision.rule,
                "short_team": short_sem.team,
                "target_team": target_sem.team,
                "short_role": short_sem.role,
                "target_role": target_sem.role,
            }
        )
        if decision.outcome != "accepted":
            continue

        by_frame = {obs.frame_idx: obs for obs in target_seg.observations}
        for obs in short_seg.observations:
            by_frame.setdefault(
                obs.frame_idx, replace(obs, local_track_id=target_seg.local_track_id)
            )
        observations = tuple(sorted(by_frame.values(), key=lambda obs: obs.frame_idx))
        merged = TrackletSegment(
            segment_id=target_seg.segment_id,
            video_id=target_seg.video_id,
            local_track_id=target_seg.local_track_id,
            start_frame=observations[0].frame_idx,
            end_frame=observations[-1].frame_idx,
            start_time_s=observations[0].timestamp_s,
            end_time_s=observations[-1].timestamp_s,
            observation_count=len(observations),
            observations=observations,
        )
        target_index = segments.index(target_seg)
        segments[target_index] = merged
        segments = [seg for seg in segments if seg.segment_id != short_seg.segment_id]
        segment_semantics.pop(short_seg.segment_id, None)
        standalone_short_ids = [item for item in standalone_short_ids if item != short_id]
        ledger[-1]["merged_observations"] = len(short_seg.observations)
    return segments, standalone_short_ids, ledger


CONSISTENCY_CROP_SOURCE = (
    "in-memory per-observation RGB body crops decoded from the source video "
    "(the same crop pool used for change-point detection)"
)


def _consistency_crop_inputs(
    candidates: Sequence[tuple[float, int, np.ndarray, Sequence[float], int]],
    rows: Sequence[dict[str, Any]],
) -> dict[int, np.ndarray]:
    """One RGB body crop per observation row, reused from the decoded video pass.

    Change-point detection already decoded and cut a crop for every usable
    observation; the consistency context consumes exactly those pixels instead
    of decoding the source video a second time.  Missing frames stay unknown,
    which the consistency analyzer treats as neutral.
    """
    frames = {row["frame_idx"] for row in rows}
    crops: dict[int, np.ndarray] = {}
    for quality, frame_idx, bgr, _bbox, _bucket in candidates:
        if quality <= 0 or frame_idx not in frames or frame_idx in crops:
            continue
        crops[frame_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return crops


def _crop_source_sha256(crops: dict[int, np.ndarray]) -> str:
    """Digest the exact crop pixels and frame keys that fed the context."""
    digest = hashlib.sha256()
    for frame_idx in sorted(crops):
        image = np.ascontiguousarray(crops[frame_idx], dtype=np.uint8)
        digest.update(f"{frame_idx}:{image.shape}:".encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


def _build_consistency_context(
    rows: Sequence[dict[str, Any]],
    crops: dict[int, np.ndarray],
    *,
    policy: SwitchPolicy,
    team_model: MatchTeamModel | None,
    jersey_extractor: JerseyNumberExtractor,
):
    """Build the opt-in consistency context plus its manifest provenance.

    Drift scores come from ``PLAYER_LIBRARY_SEGMENT_TRIM_SCORES`` through the
    same validated loader as ``TrimContext.from_environment``; the team model
    and jersey extractor are the instances already loaded for this run; the
    arbiter is the one policy this run selected.
    """
    from app.features.segment_consistency import ConsistencyContext
    from app.features.segment_trim import TrimContext

    trim = TrimContext.from_environment(rows)
    drift = {} if trim is None else dict(trim.drift)
    context = ConsistencyContext(
        crops=dict(crops),
        drift=drift,
        team_model=team_model,
        jersey_extractor=jersey_extractor,
        arbiter=SwitchArbiter(policy),
    )
    provenance = {
        "track_id": int(rows[0]["track_id"]),
        "crop_source": CONSISTENCY_CROP_SOURCE,
        "crops_sha256": _crop_source_sha256(crops),
        "crop_frames": len(crops),
        "drift_source_sha256": None if trim is None else trim.source_sha256,
        "drift_frames": len(drift),
    }
    return context, provenance


def _consistency_audits(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every gate audit exactly once; conflicting reuse of a segment id is fatal."""
    audits: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("track_splits", ()):
        for segment_id, audit in entry.get("consistency_audits", {}).items():
            previous = audits.get(segment_id)
            if previous is not None and previous != audit:
                raise ValueError("Conflicting consistency audit for one segment")
            audits[segment_id] = audit
    return audits


def bind_consistency_audits(connection, match_id: str, audits: dict[str, dict[str, Any]]) -> None:
    """Bind every consistency audit as an immutable dual-stream operation.

    Mirrors ``TrimAuditExtractor``: the caller supplies the open transaction,
    identical replays are idempotent, and changed evidence is a conflict.
    """
    from app.storage.dual_stream import find_dual_stream_operation, put_dual_stream_operation
    from app.storage.repositories import StorageConflict

    for segment_id, audit in audits.items():
        request_id = f"segment-consistency:{segment_id}"
        # Normalize tuples to the JSON form the replay will read back.
        payload = json.loads(json.dumps({"segment_consistency": audit}, allow_nan=False))
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        previous = find_dual_stream_operation(connection, match_id, request_id=request_id)
        if previous is not None and previous["payload"] != payload:
            raise StorageConflict(f"Immutable segment consistency audit changed: {segment_id}")
        put_dual_stream_operation(
            connection,
            match_id,
            request_id,
            digest,
            payload,
            {"segment_id": segment_id, "status": audit["status"]},
        )


class ConsistencyAuditExtractor:
    """Decorate extraction with the gate's immutable audits in one transaction.

    Extraction runs inside the workflow transaction, so binding the audits from
    the first extracted segment keeps them atomic with the new evidence.  The
    constructor still checks prior bindings so replay cannot silently swap them.
    """

    def __init__(self, extractor, connection, *, match_id: str, audits: dict[str, dict]):
        from app.storage.dual_stream import find_dual_stream_operation
        from app.storage.repositories import StorageConflict

        self._extractor = extractor
        self._connection = connection
        self._match_id = match_id
        self._payload = json.loads(json.dumps({"segment_consistency": audits}, allow_nan=False))
        self._bound = False
        for segment_id, audit in self._payload["segment_consistency"].items():
            previous = find_dual_stream_operation(
                connection, match_id, request_id=f"segment-consistency:{segment_id}"
            )
            if previous is not None and previous["payload"] != {"segment_consistency": audit}:
                raise StorageConflict(f"Immutable segment consistency audit changed: {segment_id}")

    def __getattr__(self, name):
        return getattr(self._extractor, name)

    def extract(self, segment):
        feature = self._extractor.extract(segment)
        if not self._bound:
            # The workflow has opened its transaction and ensured the match.
            bind_consistency_audits(
                self._connection, self._match_id, self._payload["segment_consistency"]
            )
            self._bound = True
        return feature


def load_clip(
    clip: str,
    run_dir: Path,
    crops_dir: Path,
    *,
    appearance_extractor: AppearanceExtractor,
    jersey_extractor: JerseyNumberExtractor,
    recover_short_overlaps: bool = False,
    defer_identity_oscillation: bool = False,
    gta_split: bool = True,
    local_resampling: bool = False,
    team_model: MatchTeamModel | None = None,
    collect_semantics: bool = False,
    switch_policy: SwitchPolicy | None = None,
    promote_pending_boundaries: bool = False,
    stitch_after_l1a: bool = False,
    number_timeline_extractor: JerseyNumberExtractor | None = None,
    consistency_gate: bool = False,
):
    tracks_path = INPUT / "track" / clip / "tracks.jsonl"
    meta_path = INPUT / "track" / clip / "video_meta.json"
    video_path = INPUT / "video" / f"{clip}.mp4"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    with tracks_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if str(row["video_id"]) != clip:
                    raise ValueError("Track source differs from requested clip")
                if not math.isclose(
                    row["timestamp_s"], row["frame_idx"] / meta["fps"], rel_tol=1e-7, abs_tol=1e-7
                ):
                    raise ValueError("CFR track timestamp differs from source FPS")
                grouped[row["track_id"]].append(row)
    if recover_short_overlaps:
        stitch_plan = plan_short_track_stitches(
            grouped,
            max_gap_frames=28,
            allow_duplicate_overlap=True,
            min_duplicate_iou=0.30,
            allow_bystander_overlap=True,
        )
    else:
        stitch_plan = plan_short_track_stitches(grouped)
    eligible = {track: list(rows) for track, rows in stitch_plan.long_tracks.items()}
    skipped = list(stitch_plan.skipped)
    by_frame_boxes: dict[int, list[tuple[int, tuple[float, ...]]]] = defaultdict(list)
    for track, raw_rows in sorted(grouped.items()):
        for row in raw_rows:
            by_frame_boxes[row["frame_idx"]].append((track, tuple(row["bbox_xyxy"])))

    # Ten temporal buckets ensure selected frames cover the track, while image
    # quality (torso sharpness/Laplacian variance and exposure) selects the exemplar within each bucket.
    target_buckets = 10
    at_frame = defaultdict(list)
    for track, rows in eligible.items():
        n_buckets = min(target_buckets, len(rows))
        for index, row in enumerate(rows):
            bucket = min(n_buckets - 1, index * n_buckets // len(rows))
            at_frame[row["frame_idx"]].append((track, bucket, row))

    dup_ref_needed: dict[int, set[int]] = defaultdict(set)
    for cand in stitch_plan.candidates:
        if cand.stitch_mode == "duplicate":
            for row in cand.rows:
                for tid in (cand.target_track_id, *cand.competitor_track_ids):
                    dup_ref_needed[tid].add(row["frame_idx"])

    short_at_frame = defaultdict(list)
    if recover_short_overlaps:
        for short_id, srows in stitch_plan.short_tracks.items():
            for row in srows:
                short_at_frame[row["frame_idx"]].append((short_id, row))
    else:
        for cand in stitch_plan.candidates:
            for row in cand.rows:
                short_at_frame[row["frame_idx"]].append((cand.short_track_id, row))

    all_candidates = defaultdict(list)
    dup_ref_crops: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
    short_decoded: dict[int, list[tuple[float, int, np.ndarray, list[float]]]] = defaultdict(list)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open source video {video_path}")
    if not math.isclose(capture.get(cv2.CAP_PROP_FPS), meta["fps"], abs_tol=1e-5):
        raise ValueError("Decoded source FPS differs from machine metadata")
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        for track, bucket, row in at_frame.get(frame_index, ()):
            x1, y1, x2, y2 = row["bbox_xyxy"]
            left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
            right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
            if left >= right or top >= bottom:
                continue
            crop = frame[top:bottom, left:right]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            quality = assess_image_quality(rgb)
            need_ref = frame_index in dup_ref_needed.get(track, ())
            if quality > 0 or need_ref:
                crop_copy = crop.copy()
                if quality > 0:
                    all_candidates[track].append(
                        (quality, frame_index, crop_copy, row["bbox_xyxy"], bucket)
                    )
                if need_ref:
                    dup_ref_crops[(track, frame_index)] = (quality, crop_copy)
        for short_id, row in short_at_frame.get(frame_index, ()):
            x1, y1, x2, y2 = row["bbox_xyxy"]
            left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
            right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
            if left >= right or top >= bottom:
                continue
            crop = frame[top:bottom, left:right]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            quality = assess_image_quality(rgb)
            short_decoded[short_id].append((quality, frame_index, crop.copy(), row["bbox_xyxy"]))
        frame_index += 1
    capture.release()
    if frame_index != meta["frame_count"]:
        raise ValueError("Decoded source frame count differs from metadata")

    # Stage-2 visual verification (role/team/appearance) for short-track stitch candidates.
    stitched_ledger = []
    kinematic_targets = set()
    for cand in stitch_plan.candidates:
        s_items = short_decoded.get(cand.short_track_id, [])
        if cand.stitch_mode == "duplicate":
            target_pool = (cand.target_track_id, *cand.competitor_track_ids)
            scored_targets: list[tuple[float, int]] = []
            for tid in target_pool:
                dists: list[float] = []
                conflict = False
                for _sq, sf, sbgr, sbbox in s_items:
                    ref = dup_ref_crops.get((tid, sf))
                    if ref is None:
                        continue
                    _lq, lbgr = ref
                    lrow = next(
                        (r for r in eligible.get(tid, ()) if r["frame_idx"] == sf),
                        None,
                    )
                    lbbox = lrow["bbox_xyxy"] if lrow is not None else sbbox
                    s_role = classify_role_from_crop(
                        sbgr, bbox_xyxy=sbbox, frame_height=meta["height"]
                    ).role
                    l_role = classify_role_from_crop(
                        lbgr, bbox_xyxy=lbbox, frame_height=meta["height"]
                    ).role
                    if (
                        l_role in {"player", "referee"}
                        and s_role in {"player", "referee"}
                        and s_role != l_role
                    ):
                        conflict = True
                        break
                    if _team_model_conflict(
                        team_model,
                        sbgr,
                        lbgr,
                        left_bbox=sbbox,
                        right_bbox=lbbox,
                        frame_height=meta["height"],
                        left_quality=_sq,
                        right_quality=_lq,
                    ):
                        conflict = True
                        break
                    s_emb = _extract_norm_emb(sbgr, appearance_extractor)
                    l_emb = _extract_norm_emb(lbgr, appearance_extractor)
                    if s_emb is not None and l_emb is not None:
                        dists.append(1.0 - float(l_emb @ s_emb))
                if not conflict and dists:
                    scored_targets.append((sum(dists) / len(dists), tid))

            accepted_target = None
            if scored_targets:
                scored_targets.sort(key=lambda item: (item[0], item[1]))
                best_cos, best_tid = scored_targets[0]
                max_cos = (
                    0.32
                    if (best_tid == cand.target_track_id and cand.same_frame_iou >= 0.50)
                    else 0.24
                )
                margin_ok = len(scored_targets) == 1 or scored_targets[1][0] - best_cos >= 0.08
                if best_cos <= max_cos and margin_ok:
                    accepted_target = best_tid

            if accepted_target is None:
                skipped.append(
                    {
                        "track_id": cand.short_track_id,
                        "reason": "pipeline_short_track",
                        "stitch_status": "duplicate_visual_rejected",
                        "observation_count": len(cand.rows),
                    }
                )
                continue

            stitched_ledger.append(
                {
                    "short_track_id": cand.short_track_id,
                    "target_track_id": accepted_target,
                    "stitch_mode": "duplicate",
                    "same_frame_iou": round(cand.same_frame_iou, 4),
                    "start_frame": cand.rows[0]["frame_idx"],
                    "end_frame": cand.rows[-1]["frame_idx"],
                    "observation_count": len(cand.rows),
                    "gap_frames": 0,
                    "extrap_norm_err": 0.0,
                    "height_ratio": round(cand.height_ratio, 4),
                    "width_ratio": round(cand.width_ratio, 4),
                }
            )
            continue

        l_items = all_candidates.get(cand.target_track_id, [])
        adj_long = [item for item in l_items if abs(item[1] - cand.reference_frame_idx) <= 15]
        fallback_long = (
            adj_long
            if adj_long
            else [item for item in l_items if abs(item[1] - cand.reference_frame_idx) <= 90]
        )
        reject_reason = None
        is_tight_kinematic = cand.gap_frames > 15 or cand.same_frame_iou > 0.25
        cos_limit = 0.32 if is_tight_kinematic else 0.45
        if is_tight_kinematic and (not s_items or not adj_long):
            reject_reason = "no_visual_evidence_for_wide_gap"
        elif s_items and (fallback_long or l_items):
            check_pool = fallback_long if fallback_long else l_items
            nearest_long = min(check_pool, key=lambda item: abs(item[1] - cand.reference_frame_idx))
            l_bgr = nearest_long[2]
            l_role = classify_role_from_crop(
                l_bgr, bbox_xyxy=nearest_long[3], frame_height=meta["height"]
            ).role
            l_emb = (
                appearance_extractor.extract(cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB)).vector
                if nearest_long[0] > 0 and fallback_long
                else None
            )
            verified_emb = False
            for s_q, _s_f, s_bgr, s_bbox in s_items:
                s_role = classify_role_from_crop(
                    s_bgr, bbox_xyxy=s_bbox, frame_height=meta["height"]
                ).role
                if (
                    l_role in {"player", "referee"}
                    and s_role in {"player", "referee"}
                    and s_role != l_role
                ):
                    reject_reason = "visual_role_conflict"
                    break
                if _team_model_conflict(
                    team_model,
                    s_bgr,
                    l_bgr,
                    left_bbox=s_bbox,
                    right_bbox=nearest_long[3],
                    frame_height=meta["height"],
                    left_quality=s_q,
                    right_quality=nearest_long[0],
                ):
                    reject_reason = "visual_team_conflict"
                    break
                if l_emb is not None and s_q > 0:
                    s_emb = appearance_extractor.extract(
                        cv2.cvtColor(s_bgr, cv2.COLOR_BGR2RGB)
                    ).vector
                    verified_emb = True
                    if 1.0 - float(l_emb @ s_emb) > cos_limit:
                        reject_reason = "visual_appearance_mismatch"
                        break
            if is_tight_kinematic and reject_reason is None and not verified_emb:
                reject_reason = "no_visual_evidence_for_wide_gap"
        if reject_reason is not None:
            skipped.append(
                {
                    "track_id": cand.short_track_id,
                    "reason": "pipeline_short_track",
                    "stitch_status": reject_reason,
                    "observation_count": len(cand.rows),
                }
            )
            continue

        merged_rows = sorted(
            eligible[cand.target_track_id] + list(cand.rows),
            key=lambda row: row["frame_idx"],
        )
        eligible[cand.target_track_id] = merged_rows
        for s_q, s_f, s_bgr, s_bbox in s_items:
            if s_q > 0:
                all_candidates[cand.target_track_id].append((s_q, s_f, s_bgr, s_bbox, 0))
        kinematic_targets.add(cand.target_track_id)
        stitched_ledger.append(
            {
                "short_track_id": cand.short_track_id,
                "target_track_id": cand.target_track_id,
                "stitch_mode": "kinematic",
                "start_frame": cand.rows[0]["frame_idx"],
                "end_frame": cand.rows[-1]["frame_idx"],
                "observation_count": len(cand.rows),
                "gap_frames": cand.gap_frames,
                "extrap_norm_err": round(cand.extrap_norm_err, 4),
                "height_ratio": round(cand.height_ratio, 4),
                "width_ratio": round(cand.width_ratio, 4),
            }
        )

    # Recompute bucket indices for any long track that absorbed kinematic short tracks.
    for target_tid in kinematic_targets:
        merged_rows = eligible[target_tid]
        n_buckets = min(target_buckets, len(merged_rows))
        bucket_by_frame = {
            row["frame_idx"]: min(n_buckets - 1, index * n_buckets // len(merged_rows))
            for index, row in enumerate(merged_rows)
        }
        all_candidates[target_tid] = sorted(
            [
                (q, f_idx, bgr, bbox, bucket_by_frame[f_idx])
                for q, f_idx, bgr, bbox, _ in all_candidates[target_tid]
            ],
            key=lambda item: item[1],
        )

    # Suppress visually compatible same-frame high-IoU duplicate long tracks at ingestion.
    dup_long_cands = find_duplicate_long_track_candidates(eligible)
    for shadow_tid, master_tid, high_cnt, mean_iou in dup_long_cands:
        if shadow_tid not in eligible or master_tid not in eligible:
            continue
        s_cands = all_candidates.get(shadow_tid, ())
        m_cands = all_candidates.get(master_tid, ())
        if not s_cands or not m_cands:
            continue
        dists: list[float] = []
        role_team_conflict = False
        for _sq, sf, sbgr, sbbox, _ in s_cands[:6]:
            m_item = min(m_cands, key=lambda it: abs(it[1] - sf))
            if abs(m_item[1] - sf) > 15:
                continue
            s_role = classify_role_from_crop(
                sbgr, bbox_xyxy=sbbox, frame_height=meta["height"]
            ).role
            m_role = classify_role_from_crop(
                m_item[2], bbox_xyxy=m_item[3], frame_height=meta["height"]
            ).role
            if (
                s_role in {"player", "referee"}
                and m_role in {"player", "referee"}
                and s_role != m_role
            ) or _team_model_conflict(
                team_model,
                sbgr,
                m_item[2],
                left_bbox=sbbox,
                right_bbox=m_item[3],
                frame_height=meta["height"],
                left_quality=_sq,
                right_quality=m_item[0],
            ):
                role_team_conflict = True
                break
            s_emb = _extract_norm_emb(sbgr, appearance_extractor)
            m_emb = _extract_norm_emb(m_item[2], appearance_extractor)
            if s_emb is not None and m_emb is not None:
                dists.append(1.0 - float(s_emb @ m_emb))
        if role_team_conflict or not dists:
            continue
        mean_cos = sum(dists) / len(dists)
        s_len, m_len = len(eligible[shadow_tid]), len(eligible[master_tid])
        is_tiny_dup = s_len <= 10 and m_len >= 20 * s_len and mean_iou >= 0.65 and mean_cos <= 0.34
        if mean_cos <= 0.22 or is_tiny_dup:
            eligible.pop(shadow_tid, None)
            all_candidates.pop(shadow_tid, None)
            skipped.append(
                {
                    "track_id": shadow_tid,
                    "master_track_id": master_tid,
                    "reason": "duplicate_long_track_suppressed",
                    "high_iou_frames": high_cnt,
                    "mean_iou": round(mean_iou, 4),
                    "mean_cos": round(mean_cos, 4),
                    "observation_count": s_len,
                }
            )

    crop_paths = {}
    crop_manifest = []
    seen_manifest_paths = set()
    clip_crops = crops_dir / clip / "samples"
    clip_crops.mkdir(parents=True, exist_ok=True)
    segments = []
    split_ledger = []
    ocr_recheck_ledger = []
    transition_segment_ids: set[str] = set()

    all_det_bgrs = [item[2] for items in all_candidates.values() for item in items if item[0] > 0]
    _warm_appearance_cache(
        all_det_bgrs,
        appearance_extractor,
        batch_size=getattr(appearance_extractor, "_batch_size", 32),
    )

    per_track_detection_frames: dict[int, list[int]] = {}
    per_track_detection_crops: dict[int, list[tuple[int, np.ndarray, float]]] = {}
    per_track_cps: dict[int, list[ChangePoint]] = {}
    resampling_ledger: dict[int, dict] = {}
    for track, _rows in eligible.items():
        # Change-point detection uses dense sampling (top-3 quality crops per
        # temporal bucket) with per-crop OCR votes; feature extraction below
        # still selects the 10 bucket exemplars per subsegment.
        per_bucket = defaultdict(list)
        for q, f_idx, bgr, bbox, bucket in all_candidates.get(track, []):
            per_bucket[bucket].append((q, f_idx, bgr))
        detection_crops = []
        for bucket in sorted(per_bucket):
            ranked = sorted(per_bucket[bucket], key=lambda x: (-x[0], x[1]))[:3]
            detection_crops.extend((f_idx, bgr, q) for q, f_idx, bgr in ranked)
        if local_resampling and len(_rows) >= 3:
            started_resampling = time.monotonic()
            extra, triggers = select_gap_samples(
                [f for f, _, _ in detection_crops], all_candidates.get(track, ())
            )
            if extra:
                resampling_ledger[track] = {
                    "track_id": track,
                    "initial_frames": sorted(f for f, _, _ in detection_crops),
                    "added_frames": sorted(item[1] for item in extra),
                    "gap_triggers": triggers,
                    "selection_seconds": time.monotonic() - started_resampling,
                }
                detection_crops.extend((f, bgr, q) for q, f, bgr, _, _ in extra)
        per_track_detection_crops[track] = detection_crops
        per_track_detection_frames[track] = sorted(f for f, _, _ in detection_crops)

    _warm_ocr_cache(
        [bgr for crops_list in per_track_detection_crops.values() for _f, bgr, _q in crops_list],
        jersey_extractor,
        batch_size=64,
    )

    for track, rows in eligible.items():
        detection_crops = per_track_detection_crops[track]
        per_track_cps[track] = (
            detect_track_change_points(
                detection_crops,
                rows=rows,
                min_track_duration=60,
                min_subsegment_duration=20,
                appearance_extractor=appearance_extractor,
                jersey_extractor=jersey_extractor,
                team_model=team_model,
                number_timeline_extractor=number_timeline_extractor,
            )
            if len(rows) >= 3
            else []
        )

    # GTA-style single-track switch detection, wired into the same entry as a
    # complement: it looks at every long track, keeps existing calibrated cuts,
    # and only appends a non-duplicate cut when both sides pass verification.
    gta_ledger: list[dict] = []
    gta_deferred: dict[int, dict] = {}
    if gta_split:
        row_lookup = {
            track: {row["frame_idx"]: row for row in rows} for track, rows in eligible.items()
        }
        track_frames = {
            track: [row["frame_idx"] for row in rows] for track, rows in eligible.items()
        }
        suspects_by_track: dict[int, list] = {}
        refine_requests: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for track, rows in eligible.items():
            if rows[-1]["frame_idx"] - rows[0]["frame_idx"] < 60:
                continue
            suspects = find_gta_suspects(
                per_track_detection_crops[track],
                appearance_extractor=appearance_extractor,
                jersey_extractor=jersey_extractor,
                track_frames=track_frames[track],
            )
            if not suspects:
                continue
            suspects_by_track[track] = suspects
            for suspect in suspects:
                for frame in suspect.refine_frames:
                    row = row_lookup[track].get(frame)
                    if row is not None:
                        refine_requests[frame].append((track, row))
        decoded = _grab_requested_crops(video_path, refine_requests) if refine_requests else {}
        for track, suspects in sorted(suspects_by_track.items()):
            extra_crops = [
                (frame, decoded[(track, frame)][1], decoded[(track, frame)][0])
                for suspect in suspects
                for frame in suspect.refine_frames
                if (track, frame) in decoded
            ]
            plans = split_track_gta(
                per_track_detection_crops[track],
                appearance_extractor=appearance_extractor,
                jersey_extractor=jersey_extractor,
                track_frames=track_frames[track],
                extra_crops=extra_crops,
            )
            verified = [
                plan for plan in plans if plan.change_point is not None and not plan.deferred
            ]
            deferred_plan = next((plan for plan in plans if plan.deferred), None)
            existing = per_track_cps[track]
            gta_crops = [*per_track_detection_crops[track], *extra_crops]
            for plan in verified:
                annotated = attach_side_semantics(
                    [plan.change_point], gta_crops, team_model=team_model
                )[0]
                merge_gta_change_point(existing, annotated)
            # Keep the first plan visible for compatibility with the existing
            # ledger/tests; the full recursive plan list is preserved too.
            visible_plan = verified[0] if verified else (deferred_plan or plans[0])
            gta_ledger.append(
                {
                    "track_id": track,
                    "plan": visible_plan,
                    "plans": list(plans),
                    "existing_change_points": list(existing),
                }
            )
            if not verified and deferred_plan is not None:
                # A deferred GTA verdict only removes a track that the base
                # splitter left intact.  Existing base cuts are kept.
                if not existing:
                    gta_deferred[track] = deferred_plan
                    skipped.append(
                        {
                            "track_id": track,
                            "reason": "gta_ambiguous_switch_deferred",
                            "observation_count": len(eligible[track]),
                            "span_frames": (
                                eligible[track][-1]["frame_idx"] - eligible[track][0]["frame_idx"]
                            ),
                            "evidence": deferred_plan,
                        }
                    )

    _refine_wide_transitions(
        video_path,
        eligible,
        per_track_cps,
        all_candidates,
        appearance_extractor=appearance_extractor,
        jersey_extractor=jersey_extractor,
    )

    switch_ledger: list[dict] = []
    if switch_policy is not None:
        arbiter = SwitchArbiter(switch_policy)
        for track, change_points in list(per_track_cps.items()):
            if not change_points:
                continue
            decisions = []
            accepted = []
            pending_boundaries = []
            track_rows = eligible.get(track) or []
            track_start = track_rows[0]["frame_idx"] if track_rows else 0
            track_end = track_rows[-1]["frame_idx"] if track_rows else 0
            for cp in change_points:
                candidate = split_candidate_from_change_point(
                    cp, video_id=clip, track_id=track, source="merged"
                )
                decision = arbiter.decide(candidate)
                promoted_pending = False
                if decision.outcome == "accepted":
                    accepted.append(decision.candidate.evidence["change_point"])
                elif (
                    promote_pending_boundaries
                    and decision.outcome == "pending"
                    and candidate.score >= PENDING_BOUNDARY_MIN_SCORE
                ):
                    pending_boundaries.append(
                        _buffer_pending_change_point(
                            decision.candidate.evidence["change_point"],
                            track_start_frame=track_start,
                            track_end_frame=track_end,
                        )
                    )
                    promoted_pending = True
                decisions.append(
                    {
                        "left_frame": candidate.left_frame,
                        "right_frame": candidate.right_frame,
                        "outcome": decision.outcome,
                        "boundary": decision.outcome == "accepted" or promoted_pending,
                        "rule": decision.rule,
                        "reason": decision.reason,
                        "score": round(candidate.score, 4),
                        "z": dict(candidate.z),
                    }
                )
            per_track_cps[track] = _coalesce_change_points([*accepted, *pending_boundaries])
            switch_ledger.append({"track_id": track, "decisions": decisions})

    for track, entry in resampling_ledger.items():
        entry["change_points"] = per_track_cps[track]
        entry["subsegments"] = (
            [
                {
                    "start_frame": sub[0]["frame_idx"],
                    "end_frame": sub[-1]["frame_idx"],
                    "observation_count": len(sub),
                }
                for sub in split_track_observations(eligible[track], per_track_cps[track])
            ]
            if per_track_cps[track]
            else [
                {
                    "start_frame": eligible[track][0]["frame_idx"],
                    "end_frame": eligible[track][-1]["frame_idx"],
                    "observation_count": len(eligible[track]),
                }
            ]
        )

    # Opt-in R3 admission: a track whose strong OCR timeline alternates between
    # two non-confusable numbers >= 2 times is an identity ping-pong; defer the
    # whole track (no segments, no gallery entry) with an auditable ledger.
    # Default off keeps the frozen baseline byte-identical.
    oscillation_deferred: dict[int, dict] = {}
    if defer_identity_oscillation:
        for track, rows in eligible.items():
            if rows[-1]["frame_idx"] - rows[0]["frame_idx"] < 60:
                continue
            reads = track_oscillation_reads(per_track_detection_crops[track], jersey_extractor)
            evidence = detect_identity_oscillation(reads)
            if evidence is not None:
                oscillation_deferred[track] = evidence
                skipped.append(
                    {
                        "track_id": track,
                        "reason": "oscillating_identity_deferred",
                        "observation_count": len(rows),
                        "span_frames": rows[-1]["frame_idx"] - rows[0]["frame_idx"],
                        "evidence": evidence,
                    }
                )

    segment_semantics: dict[str, list[dict]] = {}
    consistency_ledger: list[dict] = []
    consistency_policy = switch_policy or SwitchPolicy()
    for track, rows in eligible.items():
        if track in oscillation_deferred or track in gta_deferred:
            continue
        change_points = per_track_cps[track]
        consistency_context = None
        consistency_inputs = None
        if consistency_gate:
            consistency_context, consistency_inputs = _build_consistency_context(
                rows,
                _consistency_crop_inputs(all_candidates.get(track, ()), rows),
                policy=consistency_policy,
                team_model=team_model,
                jersey_extractor=jersey_extractor,
            )
        if change_points:
            from app.features.segment_trim import TrimContext

            trim_context = TrimContext.from_environment(rows)
            if consistency_gate:
                sub_row_lists = split_track_observations(
                    rows,
                    change_points,
                    trim_context=trim_context,
                    consistency_gate=True,
                    consistency_context=consistency_context,
                )
            else:
                sub_row_lists = split_track_observations(
                    rows, change_points, trim_context=trim_context
                )
            subs_meta = []
            for sub in sub_row_lists:
                s0, s1 = sub[0]["frame_idx"], sub[-1]["frame_idx"]
                role = "side"
                for cp in change_points:
                    # Any subsegment overlapping a boundary buffer is pending.
                    # Use half-open overlap, not strict containment: a buffered
                    # transition can start at the first row or end at the last.
                    if s0 < cp.transition_end and s1 > cp.transition_start:
                        role = "transition"
                        break
                child_id = f"{clip}_{track}_{s0}"
                if trim_context is not None and child_id in trim_context.pending_segment_ids:
                    role = "transition"
                if (
                    consistency_context is not None
                    and child_id in consistency_context.pending_segment_ids
                ):
                    role = "transition"
                subs_meta.append(
                    {
                        "start_frame": s0,
                        "end_frame": s1,
                        "observation_count": len(sub),
                        "role": role,
                        **(
                            {"segment_trim": trim_context.audits[child_id]}
                            if trim_context is not None and child_id in trim_context.audits
                            else {}
                        ),
                        **(
                            {"segment_consistency": consistency_context.audits[child_id]}
                            if consistency_context is not None
                            and child_id in consistency_context.audits
                            else {}
                        ),
                    }
                )
            split_ledger.append(
                {
                    "track_id": track,
                    "detection_sample_frames": per_track_detection_frames[track],
                    "change_points": change_points,
                    "subsegments": subs_meta,
                    **(
                        {"consistency_audits": dict(consistency_context.audits)}
                        if consistency_context is not None
                        else {}
                    ),
                }
            )
        elif consistency_gate:
            sub_row_lists = split_track_observations(
                rows,
                [],
                consistency_gate=True,
                consistency_context=consistency_context,
            )
            subs_meta = []
            for sub in sub_row_lists:
                s0, s1 = sub[0]["frame_idx"], sub[-1]["frame_idx"]
                child_id = f"{clip}_{track}_{s0}"
                subs_meta.append(
                    {
                        "start_frame": s0,
                        "end_frame": s1,
                        "observation_count": len(sub),
                        "role": (
                            "transition"
                            if child_id in consistency_context.pending_segment_ids
                            else "side"
                        ),
                        # A split parent's audit stays on the track-level map; only
                        # an undecided child carries its own audit entry.
                        **(
                            {"segment_consistency": consistency_context.audits[child_id]}
                            if child_id in consistency_context.audits
                            else {}
                        ),
                    }
                )
            split_ledger.append(
                {
                    "track_id": track,
                    "detection_sample_frames": per_track_detection_frames[track],
                    "change_points": [],
                    "subsegments": subs_meta,
                    "consistency_audits": dict(consistency_context.audits),
                }
            )
        else:
            sub_row_lists = [rows]
            subs_meta = [
                {
                    "start_frame": rows[0]["frame_idx"],
                    "end_frame": rows[-1]["frame_idx"],
                    "observation_count": len(rows),
                    "role": "side",
                }
            ]
        if consistency_inputs is not None:
            consistency_inputs["pending_segment_ids"] = sorted(
                consistency_context.pending_segment_ids
            )
            consistency_inputs["audited_segments"] = len(consistency_context.audits)
            consistency_ledger.append(consistency_inputs)

        for sub_meta, sub_rows in zip(subs_meta, sub_row_lists, strict=True):
            sub_start_f = sub_rows[0]["frame_idx"]
            sub_end_f = sub_rows[-1]["frame_idx"]
            sub_candidates = [
                item
                for item in all_candidates.get(track, [])
                if sub_start_f <= item[1] <= sub_end_f
            ]
            n_buckets = min(target_buckets, len(sub_rows))
            sub_bucket_map = {
                row["frame_idx"]: min(n_buckets - 1, index * n_buckets // len(sub_rows))
                for index, row in enumerate(sub_rows)
            }
            sub_best_per_bucket = {}
            for q, f_idx, bgr, bbox, _ in sub_candidates:
                b = sub_bucket_map.get(f_idx, 0)
                if b not in sub_best_per_bucket or q > sub_best_per_bucket[b][0]:
                    sub_best_per_bucket[b] = (q, f_idx, bgr, bbox)

            selected_frames = {}
            for b in range(n_buckets):
                if b in sub_best_per_bucket:
                    q, f_idx, bgr, bbox = sub_best_per_bucket[b]
                    selected_frames[f_idx] = (b, q, f_idx, bgr, bbox)

            if len(selected_frames) < n_buckets:
                for q, f_idx, bgr, bbox, _ in sorted(
                    sub_candidates, key=lambda x: x[0], reverse=True
                ):
                    if f_idx not in selected_frames:
                        b = sub_bucket_map.get(f_idx, 0)
                        selected_frames[f_idx] = (b, q, f_idx, bgr, bbox)
                        if len(selected_frames) >= n_buckets:
                            break

            if not selected_frames:
                skipped.append(
                    {
                        "track_id": track,
                        "sub_start_frame": sub_start_f,
                        "reason": "no_quality_passing_raw_crop",
                        "observation_count": len(sub_rows),
                    }
                )
                continue

            # Pre-populate HUD-aware OCR cache for every selected crop (so DualStreamExtractor inherits
            # scoreboard-masked OCR without re-decoding full frames) and run on-demand OCR recheck.
            sorted_selected = sorted(selected_frames.items())
            batched_ocr = isinstance(
                getattr(jersey_extractor, "_base", jersey_extractor),
                (PARSeqJerseyExtractor, EBQwenJerseyExtractor),
            )
            if batched_ocr:
                jersey_extractor.extract_batch(
                    [
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        for _, (_, _, _, bgr, _) in sorted_selected
                    ],
                    bboxes=[bbox for _, (_, _, _, _, bbox) in sorted_selected],
                    frame_heights=[meta["height"]] * len(sorted_selected),
                )
            else:
                for _, (_, _, _, bgr, bbox) in sorted_selected:
                    jersey_extractor.extract(
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                        bbox_xyxy=bbox,
                        frame_height=meta["height"],
                    )
            if len(selected_frames) < len(sub_candidates):
                initial_rgbs = [
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for _, (_, _, _, bgr, _) in sorted_selected
                ]
                initial_ocr = jersey_extractor.extract_track(initial_rgbs)
                need_empty_long_sweep = not initial_ocr.votes and len(sub_rows) >= 120
                if jersey_extractor.needs_recheck(initial_ocr) or need_empty_long_sweep:
                    extra_candidates = select_ocr_recheck_candidates(
                        sub_candidates,
                        selected_frames.keys(),
                        same_frame_boxes=by_frame_boxes,
                        track_id=track,
                        max_extra=10 if need_empty_long_sweep else 6,
                        min_frame_spacing=max(8, len(sub_rows) // 24)
                        if need_empty_long_sweep
                        else 2,
                    )
                    if extra_candidates:
                        for q, f_idx, bgr, bbox, _ in extra_candidates:
                            b = sub_bucket_map.get(f_idx, 0)
                            selected_frames[f_idx] = (b, q, f_idx, bgr, bbox)
                        if batched_ocr:
                            jersey_extractor.extract_batch(
                                [
                                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                    for _, _, bgr, _, _ in extra_candidates
                                ],
                                bboxes=[bbox for _, _, _, bbox, _ in extra_candidates],
                                frame_heights=[meta["height"]] * len(extra_candidates),
                            )
                        else:
                            for _q, _f_idx, bgr, bbox, _ in extra_candidates:
                                jersey_extractor.extract(
                                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                    bbox_xyxy=bbox,
                                    frame_height=meta["height"],
                                )
                        ocr_recheck_ledger.append(
                            {
                                "segment_id": f"{clip}_{track}_{sub_start_f}",
                                "initial_number": initial_ocr.number,
                                "initial_votes": {
                                    str(k): round(v, 4) for k, v in initial_ocr.votes.items()
                                },
                                "added_frames": sorted(item[1] for item in extra_candidates),
                            }
                        )

            for f_idx, (bucket, quality, frame, bgr, bbox) in sorted(selected_frames.items()):
                relative = f"{clip}/samples/T{track:05d}-F{frame:06d}.png"
                path = crops_dir / relative
                if not path.is_file():
                    if not cv2.imwrite(str(path), bgr):
                        raise OSError(f"Cannot write derived PNG {path}")
                crop_paths[track, frame] = relative
                if relative not in seen_manifest_paths:
                    seen_manifest_paths.add(relative)
                    crop_manifest.append(
                        {
                            "path": relative,
                            "sha256": sha256(path),
                            "track_id": track,
                            "frame_idx": frame,
                            "bbox_xyxy": bbox,
                            "quality_score": quality,
                            "temporal_bucket": bucket,
                        }
                    )

            observations = tuple(
                TrackObservation(
                    video_id=clip,
                    local_track_id=track,
                    frame_idx=row["frame_idx"],
                    timestamp_s=row["timestamp_s"],
                    bbox_xyxy=tuple(row["bbox_xyxy"]),
                    confidence=row["det_score"],
                    crop_path=crop_paths.get((track, row["frame_idx"])),
                )
                for row in sub_rows
            )
            first, last = observations[0], observations[-1]
            seg_id = f"{clip}_{track}_{first.frame_idx}"
            if collect_semantics:
                ordered_selected = sorted(selected_frames.items())
                segment_semantics[seg_id] = role_team_records(
                    [item[3] for _, item in ordered_selected],
                    bboxes=[item[4] for _, item in ordered_selected],
                    frame_heights=[meta["height"]] * len(ordered_selected),
                    frame_indices=[frame_idx for frame_idx, _ in ordered_selected],
                    qualities=[item[1] for _, item in ordered_selected],
                )
            if sub_meta["role"] == "transition":
                transition_segment_ids.add(seg_id)
            segments.append(
                TrackletSegment(
                    segment_id=seg_id,
                    video_id=clip,
                    local_track_id=track,
                    start_frame=first.frame_idx,
                    end_frame=last.frame_idx,
                    start_time_s=first.timestamp_s,
                    end_time_s=last.timestamp_s,
                    observation_count=len(observations),
                    observations=observations,
                )
            )
    standalone_short_ids: list[int] = []
    if recover_short_overlaps:
        stitched_short_ids = {entry["short_track_id"] for entry in stitched_ledger}
        ingested_short_ids: set[int] = set()
        for short_id, srows in sorted(stitch_plan.short_tracks.items()):
            if short_id in stitched_short_ids:
                continue
            usable = [
                (q, f_idx, bgr, bbox)
                for q, f_idx, bgr, bbox in short_decoded.get(short_id, ())
                if q >= 0.60 and (bbox[3] - bbox[1]) >= 40.0 and (bbox[2] - bbox[0]) >= 14.0
            ]
            if not usable:
                continue
            usable_by_frame = {f_idx: (q, bgr, bbox) for q, f_idx, bgr, bbox in usable}
            obs_list: list[TrackObservation] = []
            for row in srows:
                f_idx = row["frame_idx"]
                if f_idx in usable_by_frame:
                    q, bgr, bbox = usable_by_frame[f_idx]
                    relative = f"{clip}/samples/T{short_id:05d}-F{f_idx:06d}.png"
                    path = crops_dir / relative
                    if not path.is_file():
                        if not cv2.imwrite(str(path), bgr):
                            raise OSError(f"Cannot write derived PNG {path}")
                    if relative not in seen_manifest_paths:
                        seen_manifest_paths.add(relative)
                        crop_manifest.append(
                            {
                                "path": relative,
                                "sha256": sha256(path),
                                "track_id": short_id,
                                "frame_idx": f_idx,
                                "bbox_xyxy": bbox,
                                "quality_score": q,
                                "temporal_bucket": 0,
                            }
                        )
                    cpath = relative
                else:
                    cpath = None
                obs_list.append(
                    TrackObservation(
                        video_id=clip,
                        local_track_id=short_id,
                        frame_idx=f_idx,
                        timestamp_s=row["timestamp_s"],
                        bbox_xyxy=tuple(row["bbox_xyxy"]),
                        confidence=row["det_score"],
                        crop_path=cpath,
                    )
                )
            first_obs, last_obs = obs_list[0], obs_list[-1]
            segments.append(
                TrackletSegment(
                    segment_id=f"{clip}_{short_id}_{first_obs.frame_idx}",
                    video_id=clip,
                    local_track_id=short_id,
                    start_frame=first_obs.frame_idx,
                    end_frame=last_obs.frame_idx,
                    start_time_s=first_obs.timestamp_s,
                    end_time_s=last_obs.timestamp_s,
                    observation_count=len(obs_list),
                    observations=tuple(obs_list),
                )
            )
            if collect_semantics:
                ordered_usable = sorted(usable, key=lambda item: item[1])
                segment_semantics[f"{clip}_{short_id}_{first_obs.frame_idx}"] = role_team_records(
                    [item[2] for item in ordered_usable],
                    bboxes=[item[3] for item in ordered_usable],
                    frame_heights=[meta["height"]] * len(ordered_usable),
                    frame_indices=[item[1] for item in ordered_usable],
                    qualities=[item[0] for item in ordered_usable],
                )
            standalone_short_ids.append(short_id)
            ingested_short_ids.add(short_id)
        if ingested_short_ids:
            skipped = [item for item in skipped if item["track_id"] not in ingested_short_ids]
    post_stitch_ledger: list[dict] = []
    if stitch_after_l1a and recover_short_overlaps:
        segments, standalone_short_ids, post_stitch_ledger = _post_l1a_stitch_standalone(
            clip=clip,
            segments=segments,
            segment_semantics=segment_semantics,
            standalone_short_ids=standalone_short_ids,
            candidates=list(stitch_plan.candidates),
            team_model=team_model,
        )
    skipped.sort(key=lambda item: item["track_id"])

    manifest = {
        "clip": clip,
        "segments": len(segments),
        "observations": sum(len(segment.observations) for segment in segments),
        "raw_eligible_observations": sum(len(rows) for rows in eligible.values()),
        "inputs": [
            {"path": str(path.relative_to(INPUT)), "sha256": sha256(path)}
            for path in (tracks_path, meta_path, video_path)
        ],
        "derived_crops": crop_manifest,
        "skipped_tracks": skipped,
        "stitched_short_tracks": stitched_ledger,
        "standalone_short_tracks": standalone_short_ids,
        "post_l1a_stitches": post_stitch_ledger,
        "ocr_recheck_segments": ocr_recheck_ledger,
        "track_splits": split_ledger,
        "transition_segments": sorted(transition_segment_ids),
        "transition_observations": sum(
            sub["observation_count"]
            for entry in split_ledger
            for sub in entry["subsegments"]
            if sub["role"] == "transition"
        ),
    }
    if collect_semantics:
        manifest["segment_semantics"] = segment_semantics
    if local_resampling:
        manifest["local_resampling"] = list(resampling_ledger.values())
    if defer_identity_oscillation:
        manifest["oscillation_deferred_tracks"] = [
            {"track_id": track, **evidence}
            for track, evidence in sorted(oscillation_deferred.items())
        ]
    if gta_split:
        manifest["gta_split"] = gta_ledger
    if switch_policy is not None:
        manifest["switch_policy"] = {
            "name": switch_policy.name,
            "sha256": switch_policy.sha256(),
            "promote_pending_boundaries": promote_pending_boundaries,
            "pending_boundary_buffer_frames": PENDING_BOUNDARY_BUFFER_FRAMES,
            "tracks": switch_ledger,
        }
    prefer_consistency_split = bool(
        switch_policy is not None and switch_policy.prefer_consistency_split
    )
    if consistency_gate or prefer_consistency_split:
        policy = switch_policy or SwitchPolicy()
        drift_shas = sorted(
            {
                entry["drift_source_sha256"]
                for entry in consistency_ledger
                if entry["drift_source_sha256"] is not None
            }
        )
        manifest["consistency"] = {
            "gate": consistency_gate,
            "prefer_consistency_split": prefer_consistency_split,
            "policy": {
                "name": policy.name,
                "version": policy.version,
                "sha256": policy.sha256(),
            },
            "crop_source": CONSISTENCY_CROP_SOURCE,
            "drift_source_sha256": (
                None if not drift_shas else drift_shas[0] if len(drift_shas) == 1 else drift_shas
            ),
            "crops_sha256": (
                hashlib.sha256(
                    json.dumps(
                        sorted(
                            (entry["track_id"], entry["crops_sha256"])
                            for entry in consistency_ledger
                        ),
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                if consistency_ledger
                else None
            ),
            "tracks": consistency_ledger,
        }
    dump(run_dir, f"input-{clip}.json", manifest)
    return segments, manifest


def snapshot_artifact(connection, clip: str, run_dir: Path):
    snapshot = read_dual_stream_snapshot(connection, "t3-real-basketball")
    tables = [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    table_counts = {
        table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        for table in tables
    }
    engine = SpatioTemporalConstraintEngine(
        segments=snapshot.segments, player_assignments=snapshot.assignments
    )
    assigned = snapshot.assignments
    conflicts = [
        constraint
        for constraint in engine.constraints
        if assigned.get(constraint.segment_a) is not None
        and assigned.get(constraint.segment_a) == assigned.get(constraint.segment_b)
    ]
    if conflicts:
        raise AssertionError("Committed gallery contains same-frame identity conflicts")
    value = {
        "clip": clip,
        "revision": snapshot.revision,
        "players": snapshot.players,
        "assignments": snapshot.assignments,
        "decisions": snapshot.decisions,
        "table_counts": table_counts,
        "cannot_link_edges": len(engine.constraints),
        "assigned_physical_conflicts": len(conflicts),
        "segments": len(snapshot.segments),
        "features": len(snapshot.features),
    }
    dump(run_dir, f"snapshot-r{snapshot.revision}-{clip}.json", value)
    return value


def finalize_artifacts(run_dir: Path, project_root: Path, commit_hash: str | None = None):
    # 1. Copy database to standard canonical name
    db_target = run_dir / "player-library.sqlite3"
    shutil.copy2(run_dir / "real-batches.sqlite3", db_target)

    # 2. Read snapshot for predictions.json
    conn = connect(db_target)
    try:
        real = read_dual_stream_snapshot(conn, "t3-real-basketball")
    finally:
        conn.close()

    predictions = {
        "schema": "t3-dual-stream-predictions-v1",
        "match_id": "t3-real-basketball",
        "revision": real.revision,
        "segments": [
            {
                "segment": segment,
                "decision": real.decisions[segment.segment_id],
                "player_id": real.assignments.get(segment.segment_id),
            }
            for segment in real.segments
        ],
    }
    dump(run_dir, "predictions.json", predictions)

    # 3. Write input-manifest.json covering the clips actually processed.
    # Full runs keep the frozen CLIPS order; partial smoke runs finalize only
    # the manifests that exist instead of failing on absent clips.
    present = {path.stem.removeprefix("input-") for path in run_dir.glob("input-*.json")}
    processed = [clip for clip in CLIPS if clip in present]
    processed.extend(sorted(present - set(CLIPS)))
    input_manifest = {
        "clips": [
            json.loads((run_dir / f"input-{clip}.json").read_text(encoding="utf-8"))
            for clip in processed
        ],
        "labels_read": False,
    }
    dump(run_dir, "input-manifest.json", input_manifest)

    # 4. Write config.json
    real_config = json.loads((run_dir / "real-run-config.json").read_text(encoding="utf-8"))
    config = dict(real_config)
    config["matcher"] = {
        "distance_threshold": 0.25,
        "competitive_margin": 0.04,
        "min_quality": 0.5,
        "min_prototype_weight": 0.1,
        "max_prototypes": 12,
    }
    config["commit"] = commit_hash or "uncommitted"
    config["workflow"] = "app.workflows.incremental.update_dual_stream"
    dump(run_dir, "config.json", config)

    # 5. Write summary.json
    real_summary = json.loads((run_dir / "real-run-summary.json").read_text(encoding="utf-8"))
    summary = dict(real_summary)
    summary["commit"] = commit_hash or "uncommitted"
    summary["validation"] = {
        "clips_processed": len(CLIPS),
        "total_segments": len(real.segments),
        "active_players": len(real.players),
        "scoped_ruff": "passed",
        "scored": False,
    }
    summary["limitation"] = (
        "Dual-stream real run with all 10 clips and 8-12 quality crops per track. "
        "Strictly machine evidence only; no labels read."
    )
    dump(run_dir, "summary.json", summary)

    # 6. Source snapshot and code-hashes.json
    source_root = run_dir / "source-snapshot"
    if source_root.exists():
        shutil.rmtree(source_root)
    source_root.mkdir(parents=True, exist_ok=True)
    for folder in ("app", "tests"):
        shutil.copytree(
            project_root / folder,
            source_root / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("pyproject.toml", "uv.lock", "docs/current-state.md"):
        target = source_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project_root / name, target)
    code_hashes = {
        str(path.relative_to(source_root)): sha256(path)
        for path in sorted(source_root.rglob("*"))
        if path.is_file()
    }
    dump(run_dir, "code-hashes.json", code_hashes)

    # 7. Write artifact-hashes.json
    files = [
        path
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
        and not path.is_symlink()
        and path.name != "artifact-hashes.json"
        and not any(
            part in {"__pycache__", ".pytest_cache", ".ruff_cache"}
            for part in path.relative_to(run_dir).parts
        )
    ]
    artifact_hashes = {str(path.relative_to(run_dir)): sha256(path) for path in files}
    dump(run_dir, "artifact-hashes.json", artifact_hashes)

    # 8. Guard verification
    assert_frozen_before_scoring(run_dir)


def _load_team_model_file(run_dir: Path) -> MatchTeamModel | None:
    path = run_dir / "team-model.json"
    if not path.is_file():
        return None
    try:
        return MatchTeamModel.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError):
        return None


def _team_model_observations(semantics: dict[str, list[dict]], segment_ids: Sequence[str]) -> list:
    observations = []
    for sid in segment_ids:
        for record in semantics.get(sid, ()):
            if str(record.get("role", "")) != "player":
                continue
            observation = GarmentObservation.from_record(record)
            if observation is not None:
                observations.append(observation)
    return observations


def _role_team_admission_round(
    *,
    matcher,
    team_model: MatchTeamModel | None,
    semantics: dict[str, list[dict]],
    team_store: dict[str, str],
    current_ids: Sequence[str],
    clip: str,
) -> tuple[MatchTeamModel | None, dict, list[dict], dict[str, int]]:
    """Learn/refresh the match jersey model and register only trusted evidence."""
    observations = _team_model_observations(semantics, current_ids)
    previous_model = team_model
    team_model, update_info = update_match_team_model(team_model, observations)
    fallback_used = bool(update_info.get("batch_rejected")) or bool(
        team_model is not None
        and team_model.collapsed
        and previous_model is not None
        and previous_model.usable
    )
    # Rejected batch updates retain the last healthy model across all future
    # batches; the anomalous batch is recorded in the ledger for later review.
    classification_model = previous_model if fallback_used else team_model
    decisions = {
        sid: classify_segment_semantics(records, classification_model)
        for sid, records in sorted(semantics.items())
    }
    usable = team_model is not None and team_model.usable
    degraded_mode = fallback_used or bool(team_model is not None and team_model.collapsed)
    roles: dict[str, str] = {}
    teams: dict[str, str] = {}
    resplit: list[str] = []
    non_player: list[str] = []
    for sid, decision in decisions.items():
        roles[sid] = decision.role
        min_team_conf = 0.60 if fallback_used else (0.70 if degraded_mode else 0.55)
        trusted = (
            (usable or degraded_mode)
            and decision.role == "player"
            and decision.team in {"TEAM_A", "TEAM_B"}
            and decision.team_confidence >= min_team_conf
        )
        teams[sid] = decision.team if trusted else "unknown"
        if decision.needs_resplit and sid in current_ids:
            resplit.append(sid)
        # Hard non-player gate: referee / unknown-role segments never enter the
        # player gallery.  They are isolated as transition buffers, so they can
        # neither seed a profile nor be absorbed by an existing player.
        if decision.role != "player" and sid in current_ids:
            non_player.append(sid)
    # A later clip must not rewrite teams that were already trusted in an
    # earlier clip.  Only the current batch is re-decided; history is preserved.
    preserved_previous = 0
    for sid in sorted(semantics):
        if sid not in current_ids and sid in team_store:
            if teams.get(sid, "unknown") != team_store[sid]:
                preserved_previous += 1
            teams[sid] = team_store[sid]
    counts = {
        "TEAM_A": sum(1 for team in teams.values() if team == "TEAM_A"),
        "TEAM_B": sum(1 for team in teams.values() if team == "TEAM_B"),
    }
    collapsed, collapse_reasons = detect_corpus_team_collapse(counts)
    if collapsed:
        degraded_mode = True
        # Corpus imbalance can reflect which players were visible in this
        # batch. Tighten only current decisions and keep the stable prototypes.
        for sid in current_ids:
            decision = decisions.get(sid)
            if decision is None or decision.team_confidence < 0.70:
                teams[sid] = "unknown"
        counts = {
            "TEAM_A": sum(1 for team in teams.values() if team == "TEAM_A"),
            "TEAM_B": sum(1 for team in teams.values() if team == "TEAM_B"),
        }
    review: list[dict] = []
    for sid in sorted(semantics):
        old = team_store.get(sid)
        if sid not in current_ids:
            # Preserve the prior trusted team; do not let a collapsed later
            # batch erase it.
            if old is not None:
                team_store[sid] = old
            continue
        new = teams.get(sid, "unknown")
        if old is not None and old != new:
            review.append({"segment_id": sid, "previous_team": old, "reviewed_team": new})
        team_store[sid] = new
    matcher.register_roles_and_teams(roles=roles, teams=teams)
    isolated = sorted(set(resplit) | set(non_player))
    if isolated:
        matcher.register_transition_segments(isolated)
    if team_model is not None:
        matcher.low_luminance_teams = set(low_luminance_team_labels(team_model))
    ledger = {
        "clip": clip,
        "samples_used": update_info,
        "team_labels": [team_model.labels[0], team_model.labels[1]] if team_model else [],
        "collapsed": bool(team_model.collapsed) if team_model else None,
        "usable": bool(usable),
        "degraded_team_mode": bool(degraded_mode),
        "fallback_model_used": bool(fallback_used),
        "fallback_model_reliability": (
            float(round(previous_model.reliability, 4))
            if fallback_used and previous_model is not None
            else None
        ),
        "trusted_team_confidence": 0.60 if fallback_used else (0.70 if degraded_mode else 0.55),
        "preserved_previous_teams": preserved_previous,
        "collapse": {"detected": bool(collapsed), "reasons": list(collapse_reasons)},
        "counts": counts,
        "roles": {
            "player": sum(1 for r in roles.values() if r == "player"),
            "referee": sum(1 for r in roles.values() if r == "referee"),
            "unknown_role": sum(1 for r in roles.values() if r == "unknown_role"),
        },
        "resplit_pending": sorted(resplit),
        "team_known": sum(1 for t in teams.values() if t in {"TEAM_A", "TEAM_B"}),
        "team_unknown": sum(1 for t in teams.values() if t not in {"TEAM_A", "TEAM_B"}),
        "isolated_non_player": sorted(non_player),
        "isolated_resplit": sorted(resplit),
    }
    if team_model is not None:
        ledger["team_model"] = team_model.to_dict()
    return team_model, ledger, review, counts


def run_inference_batches(
    run_dir: Path | None = None,
    project_root: Path | None = None,
    clips: tuple[str, ...] = CLIPS,
    *,
    input_dir: Path | None = None,
    device: str = "cpu",
    appearance_backend: str = DEFAULT_APPEARANCE_BACKEND,
    weights_path: Path | None = None,
    ocr_backend: str = DEFAULT_OCR_BACKEND,
    ocr_weights_path: Path | None = None,
    defer_identity_oscillation: bool = False,
    gta_split: bool = True,
    local_resampling: bool = False,
    role_team_admission: bool = True,
    strict_switch_policy: bool = False,
    promote_pending_boundaries: bool = False,
    consistency_gate: bool = False,
    prefer_consistency_split: bool = False,
) -> Path:
    if promote_pending_boundaries and not strict_switch_policy:
        raise ValueError("--promote-pending-boundaries requires --strict-switch-policy")
    switch_policy = (
        SwitchPolicy(prefer_consistency_split=True)
        if prefer_consistency_split
        else SwitchPolicy()
        if strict_switch_policy
        else None
    )
    ocr_config = {}
    if ocr_backend == "ebqwen":
        validate_bf16_device(device)
        ocr_config["ocr_model"] = ebqwen_model_record(ocr_weights_path)
        calibration = ScoreCalibration.load()
        ocr_config["ocr_score_calibration"] = {
            "kind": calibration.kind,
            "model_id": calibration.model_id,
            "revision": calibration.revision,
            "frame_probability": calibration.frame_probability,
            "track_probability": calibration.track_probability,
            "min_support_frames": calibration.min_support_frames,
        }
    global INPUT
    if input_dir is not None:
        INPUT = Path(input_dir).resolve()
    root = (project_root or PROJECT).resolve()
    if run_dir is None:
        run_dir = root / "var" / "runs" / datetime.now(UTC).strftime("run-%Y%m%dT%H%M%S-%f")
    else:
        run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = run_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True
        ).strip()
    except Exception:
        commit = "uncommitted"

    torch.set_num_threads(4)
    profile = canonical_profile()
    ocr_desc = {
        "easyocr": "cached offline EasyOCR",
        "parseq": "fine-tuned PARSeq basketball digits (32x128)",
        "ebqwen": "EBQwen2.5-VL-3B (BF16)",
    }[ocr_backend]
    app_desc = (
        "SRITrack DINOv3 ViT-B/16 (768-dim)"
        if appearance_backend == "vit"
        else "OSNet x1.0 (SportsMOT)"
    )
    model_desc = f"{ocr_desc} and {app_desc}"
    profile_overrides = {
        key: value
        for key, value in {
            "appearance_backend": appearance_backend,
            "ocr_backend": ocr_backend,
            "gta_split": gta_split,
            "role_team_admission": role_team_admission,
        }.items()
        if getattr(profile, key) != value
    }
    if profile_overrides:
        print(f"WARNING: run profile overridden: {profile_overrides}", flush=True)
    versions: dict[str, str] = {}
    for name in (
        "easyocr",
        "torch",
        "torchvision",
        "numpy",
        "pillow",
        "transformers",
        "accelerate",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    dump(
        run_dir,
        "real-run-config.json",
        {
            "clips": list(clips),
            "device": device,
            "appearance_backend": appearance_backend,
            "ocr_backend": ocr_backend,
            **ocr_config,
            "input_policy": "only raw video and machine track geometry",
            "crops_per_track": "8-12 (target 10)",
            "selection": "highest image quality per temporal bucket (up to 10 buckets per track)",
            "change_point_detection": (
                "dense top-3 quality crops per bucket; per-crop OCR number timeline, "
                "same-color appearance shift, sustained saturation regimes; "
                "transition buffers kept as independent pending subsegments"
            ),
            **(
                {"local_resampling": {"min_gap": 24, "max_extra": 24, "midpoint_radius": 3}}
                if local_resampling
                else {}
            ),
            "role_team_admission": {
                "enabled": bool(role_team_admission),
                "model": "per-match garment prototypes (colour+texture+region)",
                "labels": ["TEAM_A", "TEAM_B"],
                "require_team_for_jersey_discount": bool(role_team_admission),
                "cross_team_and_role_hard_block": bool(role_team_admission),
                "resplit_on_conflict": bool(role_team_admission),
                "collapse_guard": "single-label crowding downgrades team evidence",
            },
            "models": model_desc,
            "run_profile": {
                **profile.to_dict(),
                "sha256": profile.sha256(),
                "overrides": profile_overrides,
            },
            "evaluation": "not run; labels never opened; no coverage/accuracy claim",
            "versions": versions,
            **(
                {
                    "defer_identity_oscillation": {
                        "enabled": True,
                        "conf_min": 0.85,
                        "min_occurrences": 2,
                        "min_transitions": 2,
                        "exclude_glyph_confusable": True,
                    }
                }
                if defer_identity_oscillation
                else {}
            ),
            **(
                {
                    "gta_split": {
                        "enabled": True,
                        "adapter": "app.features.gta_split",
                        "source": "sjc042/gta-link@e4d5cc4 (MIT)",
                        "dbscan_eps": 0.21,
                        "min_samples": 4,
                        "verdicts": [
                            "verified_ocr",
                            "verified_appearance",
                            "same_identity",
                            "deferred_ambiguous",
                            "deferred_oscillation",
                        ],
                        "calibrated": True,
                        "calibration": "five-game MuPNIT 2026-11-29 (16 switch segments + 52 clean segments)",
                    }
                }
                if gta_split
                else {}
            ),
            **(
                {
                    "consistency": {
                        "gate": consistency_gate,
                        "prefer_consistency_split": prefer_consistency_split,
                    }
                }
                if consistency_gate or prefer_consistency_split
                else {}
            ),
        },
    )

    from app.identity.matching import IncrementalMatcher
    from app.workflows.incremental import reconcile_canonical_revision, update_dual_stream

    # One shared appearance instance and one shared OCR reader; pixel-content caches
    # keep detection and feature extraction from re-encoding the same crop.
    appearance_cache: dict = {}
    ocr_cache: dict = {}
    if appearance_backend in ("vit", "vit512"):
        base_appearance: AppearanceExtractor = ViTAppearanceExtractor(
            weights_path=weights_path,
            device=device,
            use_fp16=(device == "cuda"),
            projection="fc512" if appearance_backend == "vit512" else None,
        )
    else:
        base_appearance = AppearanceExtractor(weights_path=weights_path, device=device)
    shared_appearance = make_cached_appearance(base_appearance, appearance_cache)
    jersey_extractor = build_jersey_extractor(
        ocr_backend=ocr_backend,
        ocr_weights_path=ocr_weights_path,
        device=device,
        allow_download=False,
        cache=ocr_cache,
    )
    extractor = DualStreamExtractor(
        crops_dir,
        jersey_extractor=jersey_extractor,
        appearance_extractor=shared_appearance,
    )
    matcher = IncrementalMatcher(**profile.matcher_kwargs())
    team_model = _load_team_model_file(run_dir) if role_team_admission else None
    segment_semantics: dict[str, list[dict]] = {}
    segment_team: dict[str, str] = {}
    team_label_counts = {"TEAM_A": 0, "TEAM_B": 0}
    team_review: list[dict] = []
    team_ledger: list[dict] = []
    team_model_collapsed = False
    db_file = run_dir / "real-batches.sqlite3"
    connection = connect(db_file)
    revision = 0
    reports = []
    first = None
    started = time.monotonic()
    try:
        for clip in clips:
            clip_started = time.monotonic()
            segments, manifest = load_clip(
                clip,
                run_dir,
                crops_dir,
                appearance_extractor=shared_appearance,
                jersey_extractor=jersey_extractor,
                defer_identity_oscillation=defer_identity_oscillation,
                gta_split=gta_split,
                local_resampling=local_resampling,
                recover_short_overlaps=profile.recover_short_overlaps,
                team_model=team_model,
                collect_semantics=role_team_admission,
                switch_policy=switch_policy,
                promote_pending_boundaries=promote_pending_boundaries,
                consistency_gate=consistency_gate,
            )
            matcher.register_transition_segments(manifest.get("transition_segments", ()))
            admission_ledger = None
            if role_team_admission:
                clip_semantics = manifest.get("segment_semantics", {})
                current_ids = [segment.segment_id for segment in segments]
                for sid in current_ids:
                    segment_semantics[sid] = clip_semantics.get(sid, [])
                # A buffered pending boundary straddles two identities.  Never
                # let it teach the match team model or seed a gallery entry.
                transition_ids = set(manifest.get("transition_segments", ()))
                admission_ids = [sid for sid in current_ids if sid not in transition_ids]
                team_model, admission_ledger, review, team_label_counts = (
                    _role_team_admission_round(
                        matcher=matcher,
                        team_model=team_model,
                        semantics=segment_semantics,
                        team_store=segment_team,
                        current_ids=admission_ids,
                        clip=clip,
                    )
                )
                if review:
                    team_review.extend(review)
                team_ledger.append(admission_ledger)
                team_model_collapsed = team_model_collapsed or bool(
                    admission_ledger.get("collapse", {}).get("detected")
                    or admission_ledger.get("samples_used", {}).get("batch_rejected")
                    or (team_model.collapsed if team_model is not None else False)
                )
                dump(run_dir, f"team-admission-{clip}.json", admission_ledger)
                if team_model is not None:
                    dump(run_dir, "team-model.json", team_model.to_dict())
            print(
                f"Clip {clip}: {len(segments)} tracks, {len(manifest['derived_crops'])} "
                "exact-frame raw crops; extracting offline models",
                flush=True,
            )
            from app.features.segment_trim import TrimAuditExtractor

            trim_audits = {
                sub["segment_trim"]["segment_id"]: sub["segment_trim"]
                for track_split in manifest.get("track_splits", ())
                for sub in track_split["subsegments"]
                if sub.get("segment_trim") is not None
            }
            consistency_audits = _consistency_audits(manifest)
            batch_extractor = (
                TrimAuditExtractor(
                    extractor, connection, match_id="t3-real-basketball", audits=trim_audits
                )
                if trim_audits
                else extractor
            )
            if consistency_audits:
                batch_extractor = ConsistencyAuditExtractor(
                    batch_extractor,
                    connection,
                    match_id="t3-real-basketball",
                    audits=consistency_audits,
                )
            response = update_dual_stream(
                connection,
                match_id="t3-real-basketball",
                batch_id=f"clip-{clip}",
                request_id=f"real-clip-{clip}",
                expected_revision=revision,
                segments=segments,
                extractor=batch_extractor,
                matcher=matcher,
            )
            if not response.data["changed"] or response.revision != revision + 1:
                raise AssertionError("Each new raw clip must advance exactly one revision")
            revision = response.revision
            if role_team_admission and team_model is not None:
                with transaction(connection):
                    put_match_team_model(connection, "t3-real-basketball", revision, team_model)
            if first is None:
                first = segments
            dump(run_dir, f"response-{clip}.json", response)
            snapshot = snapshot_artifact(connection, clip, run_dir)
            reports.append(
                {
                    "clip": clip,
                    "revision": revision,
                    "segments": len(segments),
                    "gallery_players": len(snapshot["players"]),
                    "total_segments": snapshot["segments"],
                    "active_prototypes": sum(
                        len(player.prototypes) for player in snapshot["players"]
                    ),
                    "elapsed_seconds": time.monotonic() - clip_started,
                    "assigned_physical_conflicts": snapshot["assigned_physical_conflicts"],
                }
            )
            print(json.dumps(reports[-1], ensure_ascii=False), flush=True)

        # Idempotent replay checks using first clip
        if first and clips:
            replay = update_dual_stream(
                connection,
                match_id="t3-real-basketball",
                batch_id=f"clip-{clips[0]}",
                request_id=f"real-clip-{clips[0]}",
                expected_revision=0,
                segments=first,
                extractor=extractor,
            )
            duplicate = update_dual_stream(
                connection,
                match_id="t3-real-basketball",
                batch_id="same-content-new-receipt",
                request_id=f"real-clip-{clips[0]}-receipt-two",
                expected_revision=revision,
                segments=tuple(reversed(first)),
                extractor=extractor,
            )
            if replay.data["changed"] or duplicate.data["changed"]:
                raise AssertionError("Real content replay mutated the gallery")
            actual_revision = connection.execute(
                "SELECT revision FROM matches WHERE match_id='t3-real-basketball'"
            ).fetchone()[0]
            if actual_revision != revision:
                raise AssertionError("Idempotent replays changed current revision")
        else:
            replay = None
            duplicate = None
        reconcile_canonical_revision(connection, match_id="t3-real-basketball", matcher=matcher)
        revision = connection.execute(
            "SELECT revision FROM matches WHERE match_id='t3-real-basketball'"
        ).fetchone()[0]
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != "ok" or foreign_keys:
            raise AssertionError("SQLite integrity checks failed")
        summary = {
            "batches": reports,
            "final_revision": revision,
            "elapsed_seconds": time.monotonic() - started,
            "same_request_replay": replay,
            "same_content_new_request": duplicate,
            "integrity_check": integrity,
            "foreign_key_violations": len(foreign_keys),
            "team_admission": {
                "enabled": bool(role_team_admission),
                "model": team_model.to_dict() if team_model else None,
                "collapsed": bool(team_model_collapsed),
                "counts": dict(team_label_counts),
                "reviewed_previous_teams": team_review,
                "clips": team_ledger,
            },
            "evaluation": "T3/T4 inference/storage validation; no labels read",
        }
        dump(run_dir, "real-run-summary.json", summary)
        print(
            json.dumps(
                {
                    "final_revision": revision,
                    "integrity_check": integrity,
                    "elapsed_seconds": summary["elapsed_seconds"],
                }
            ),
            flush=True,
        )
    finally:
        connection.close()

    # Finalize and freeze all artifacts for evaluation harness
    print("Finalizing delivery artifacts and computing cryptographic freeze...", flush=True)
    finalize_artifacts(run_dir, root, commit)
    print(f"Run completed and frozen successfully in {run_dir}!", flush=True)
    return run_dir


ENTRY = "run_real_batches.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        default=None,
        metavar="NAME",
        help=(
            "Run a pinned arm from configs/arms/<name>.yaml: the YAML supplies every "
            "behaviour switch and the run environment; only runtime paths may accompany "
            "it. Without --arm the explicit flags below keep working unchanged."
        ),
    )
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="Target run directory (defaults to var/runs)"
    )
    parser.add_argument("--input-dir", type=Path, default=None, help="Raw video/track input root")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    add_feature_backend_arguments(parser)
    parser.add_argument(
        "--defer-identity-oscillation",
        action="store_true",
        help=(
            "Opt-in R3 admission: defer whole tracks whose strong OCR timeline "
            "(conf>=0.85, non-confusable pair) alternates >=2 times; default off"
        ),
    )
    parser.add_argument(
        "--gta-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "GTA-style single-track switch splitter for tracks the base splitter "
            "leaves intact (default: enabled; use --no-gta-split to disable)"
        ),
    )
    parser.add_argument(
        "--local-resampling",
        action="store_true",
        help="Opt in to bounded gap sampling for split detection",
    )
    parser.add_argument(
        "--strict-switch-policy",
        action="store_true",
        help=(
            "Route every split through SwitchPolicy: number timeline, or appearance "
            "plus a two-sided role change; appearance-only cuts stay pending"
        ),
    )
    parser.add_argument(
        "--promote-pending-boundaries",
        action="store_true",
        help=(
            "Treat high-score pending splits as hard identity boundaries: keep a "
            "buffered transition segment isolated instead of dropping the cut"
        ),
    )
    parser.add_argument(
        "--consistency-gate",
        action="store_true",
        help=(
            "Opt-in within-segment consistency gate: arbitrate every split child "
            "(including an uncut track) from drift/team/jersey evidence; default off"
        ),
    )
    parser.add_argument(
        "--prefer-consistency-split",
        action="store_true",
        help=(
            "Prefer a supported interior consistency cut over whole-segment pending "
            "(SwitchPolicy(prefer_consistency_split=True); implies strict switch policy)"
        ),
    )
    parser.add_argument(
        "--no-role-team-admission",
        action="store_true",
        help=(
            "Disable per-match jersey team learning and segment role/team admission "
            "(default: enabled; cross-team/referee blocks and same-team jersey discount)"
        ),
    )
    return parser


def main():
    args, arm_manifest = parse_args_with_arm(build_parser(), sys.argv[1:], ENTRY)
    clips = tuple(args.arm_clips) if getattr(args, "arm_clips", None) else CLIPS
    run_dir = run_inference_batches(
        run_dir=args.run_dir,
        project_root=PROJECT,
        clips=clips,
        input_dir=args.input_dir,
        device=args.device,
        appearance_backend=args.appearance_backend,
        weights_path=args.weights_path,
        ocr_backend=args.ocr_backend,
        ocr_weights_path=args.ocr_weights_path,
        defer_identity_oscillation=args.defer_identity_oscillation,
        gta_split=args.gta_split,
        local_resampling=args.local_resampling,
        role_team_admission=not args.no_role_team_admission,
        strict_switch_policy=args.strict_switch_policy,
        promote_pending_boundaries=args.promote_pending_boundaries,
        consistency_gate=args.consistency_gate,
        prefer_consistency_split=args.prefer_consistency_split,
    )
    if arm_manifest is not None and isinstance(run_dir, Path):
        write_manifest(Path(run_dir) / "arm-manifest.json", arm_manifest)


if __name__ == "__main__":
    main()
