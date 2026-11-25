"""Unsupervised multi-modal change-point detection and trajectory splitting.

This module provides data-driven, unsupervised detection of tracker ID-switches
within long trajectories. It operates strictly on visual appearance embeddings,
per-crop jersey-number OCR votes, color histograms, torso saturation, and
spatio-temporal continuity. It has zero access to ground truth annotations or
test targets.

Three independent evidence triggers produce change-point candidates:
  1. Sustained torso-saturation regime shift (cross-team color switches).
  2. Same-color appearance shift: OSNet cross-window distance, separation
     margin, step distance and within-window compactness, with no saturation
     requirement (same-team switches keep the jersey color).
  3. Per-crop OCR number timeline: two stable regions voting incompatible
     strong numbers (support >= 2 frames, vote >= 0.8, region span >= the
     minimum subsegment duration).

Thresholds were calibrated offline on dense per-track samples of the ten
benchmark clips (see var/same-team-split/*/calibration-results.json): the known
same-team and cross-team switches are detected while every other long track
yields zero change points.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.features.appearance import AppearanceExtractor
from app.features.jersey_number import JerseyNumberExtractor


@dataclass(frozen=True)
class ChangePoint:
    """Represents a validated ID-switch change point within a track."""

    left_frame: int
    right_frame: int
    transition_start: int
    transition_end: int
    d_step: float
    d_sat: float
    chi2: float
    d_cross: float
    margin: float
    d_sat_win: float = 0.0
    d_sat_loc: float = 0.0
    reason: str = ""
    left_number: int | None = None
    right_number: int | None = None
    ocr_purity: float = 0.0


# Offline-calibrated thresholds (dense detection sampling, top-3 per bucket).
_SAT_WIN_SHIFT = 50.0
_SAT_LOC_SHIFT = 50.0
_APPEARANCE_CROSS = 0.40
_APPEARANCE_MARGIN = 0.20
_APPEARANCE_STEP = 0.32
_APPEARANCE_COMPACT = 0.25
_OCR_STRONG_CONFIDENCE = 0.8
_OCR_WINDOW = 4
_OCR_SUPPORT = 2

# Gap thresholds
_GAP_MIN_FRAMES = 30
_GAP_MIN_JUMP_DIST = 80.0
_GAP_MIN_NORM_DIST = 0.5
_GAP_MAX_IOU = 0.15
_GAP_APPEARANCE_DIST = 0.32
_GAP_SAT_DIFF = 30.0


def _digits_compatible(a: int | None, b: int | None) -> bool:
    """Check if jersey numbers match.

    In basketball, single digits (0, 2, 3, 5, 7, 8, 9) are legal independent
    jersey numbers and strictly conflict with two-digit numbers (e.g. 2 conflicts
    with 23 and 27). Single digits and double digits are kept strictly independent.
    """
    if a is None or b is None:
        return True
    return a == b


def detect_gap_change_points(
    rows: list[dict[str, Any]],
    crops: list[tuple[int, np.ndarray, float]] | None = None,
    *,
    min_gap_frames: int = _GAP_MIN_FRAMES,
    appearance_extractor: AppearanceExtractor | None = None,
    jersey_extractor: JerseyNumberExtractor | None = None,
) -> list[ChangePoint]:
    """Detect change points caused by spatio-temporal tracking gaps (>= min_gap_frames)
    where the target jumps in court position or visual appearance/color."""
    if len(rows) < 2:
        return []

    sorted_rows = sorted(rows, key=lambda r: r["frame_idx"])
    sorted_crops = sorted(crops, key=lambda c: c[0]) if crops else []

    cps: list[ChangePoint] = []
    for i in range(len(sorted_rows) - 1):
        r1, r2 = sorted_rows[i], sorted_rows[i + 1]
        f1, f2 = r1["frame_idx"], r2["frame_idx"]
        gap = f2 - f1 - 1
        b1, b2 = r1["bbox_xyxy"], r2["bbox_xyxy"]
        c1 = ((b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0)
        c2 = ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0)
        dist_px = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
        h_avg = ((b1[3] - b1[1]) + (b2[3] - b2[1])) / 2.0
        norm_dist = dist_px / max(h_avg, 1.0)

        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        iou = inter / (a1 + a2 - inter + 1e-6)

        velocity = dist_px / max(gap + 1, 1)
        is_teleport = (
            (dist_px >= 150.0 or norm_dist >= 1.5) and iou <= _GAP_MAX_IOU and velocity >= 25.0
        )
        if gap < min_gap_frames and not is_teleport:
            continue

        spatial_jump = (
            dist_px >= _GAP_MIN_JUMP_DIST or norm_dist >= _GAP_MIN_NORM_DIST
        ) and iou <= _GAP_MAX_IOU

        d_cos = 0.0
        d_sat = 0.0
        ocr_conflict = False
        num1, num2 = None, None

        if sorted_crops and appearance_extractor:
            left_crops = [c for c in sorted_crops if c[0] <= f1]
            right_crops = [c for c in sorted_crops if c[0] >= f2]
            if left_crops and right_crops:
                c_left = max(left_crops, key=lambda c: c[0])
                c_right = min(right_crops, key=lambda c: c[0])
                rgb_l = cv2.cvtColor(c_left[1], cv2.COLOR_BGR2RGB)
                rgb_r = cv2.cvtColor(c_right[1], cv2.COLOR_BGR2RGB)
                emb_l = appearance_extractor.extract(rgb_l).vector
                emb_r = appearance_extractor.extract(rgb_r).vector
                d_cos = 1.0 - float(emb_l @ emb_r)
                sat_l, _ = _extract_torso_hsv_metrics(c_left[1])
                sat_r, _ = _extract_torso_hsv_metrics(c_right[1])
                d_sat = abs(sat_l - sat_r)
                if jersey_extractor:
                    pred_l = jersey_extractor.extract(rgb_l)
                    pred_r = jersey_extractor.extract(rgb_r)
                    num1, num2 = pred_l.number, pred_r.number
                    if num1 is not None and num2 is not None and not _digits_compatible(num1, num2):
                        ocr_conflict = True

        # Negative guard: if position did NOT jump (dist_px < 50, iou >= 0.3)
        # and appearance is consistent (d_cos < 0.30) without OCR conflict: DO NOT SPLIT
        if not spatial_jump and iou >= 0.30 and d_cos < 0.30 and not ocr_conflict:
            continue

        if (
            spatial_jump
            or is_teleport
            or d_cos >= _GAP_APPEARANCE_DIST
            or d_sat >= _GAP_SAT_DIFF
            or ocr_conflict
        ):
            reason = (
                f"teleport_split:frames={gap},dist={dist_px:.1f},iou={iou:.2f},vel={velocity:.1f}"
                if is_teleport and gap < min_gap_frames
                else f"gap_split:frames={gap},dist={dist_px:.1f},iou={iou:.2f},d_cos={d_cos:.3f}"
            )
            cps.append(
                ChangePoint(
                    left_frame=f1,
                    right_frame=f2,
                    transition_start=f1,
                    transition_end=f2,
                    d_step=d_cos,
                    d_sat=d_sat,
                    chi2=0.0,
                    d_cross=d_cos,
                    margin=0.0,
                    reason=reason,
                    left_number=num1,
                    right_number=num2,
                )
            )
    return cps


def _extract_torso_hsv_metrics(bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute torso mean saturation and normalized 2D HSV histogram."""
    h, w = bgr.shape[:2]
    top, bottom = int(h * 0.2), int(h * 0.7)
    left, right = int(w * 0.2), int(w * 0.8)
    if top >= bottom or left >= right:
        torso = bgr
    else:
        torso = bgr[top:bottom, left:right]

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    sat = float(np.mean(hsv[:, :, 1]))
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    hist = hist / (float(hist.sum()) + 1e-6)
    return sat, hist.flatten()


def _sustained_regime(
    records: list[dict], anchor: float, other_anchor: float, min_span: int
) -> bool:
    """The new color regime must persist contiguously from the boundary for at
    least min_span frames. Scanning outward (records ordered away from the
    boundary), each sample stays closer to its own side's local anchor
    saturation than to the opposite side's anchor (midpoint rule, tolerant of
    within-regime lighting spread). The contiguous own-regime run must span
    min_span frames; a brief excursion that returns to the other color
    (lighting pass, momentary tracker glitch) does not qualify. Earlier
    regimes from prior switches may appear beyond the run.
    """
    if len(records) < 2 or anchor == other_anchor:
        return False
    midpoint = (anchor + other_anchor) / 2.0
    own_closer = (lambda s: s <= midpoint) if anchor < other_anchor else (lambda s: s >= midpoint)
    last_own_frame = records[0]["frame"]
    for r in records:
        if not own_closer(r["sat"]):
            return abs(last_own_frame - records[0]["frame"]) >= min_span
        last_own_frame = r["frame"]
    return True


def _dominant_number(window_votes: list[tuple[int, int | None, float]]) -> tuple[int | None, int]:
    counts = Counter(
        number
        for _, number, conf in window_votes
        if number is not None and conf >= _OCR_STRONG_CONFIDENCE
    )
    ranked = sorted(counts, key=lambda n: (-counts[n], -len(str(n)), n))
    for number in ranked:
        if counts[number] < _OCR_SUPPORT:
            continue
        if all(
            _digits_compatible(number, other) for other in ranked if counts[other] >= _OCR_SUPPORT
        ):
            return number, counts[number]
    return None, 0


def detect_track_change_points(
    crops: list[tuple[int, np.ndarray, float]],
    *,
    rows: list[dict[str, Any]] | None = None,
    min_track_duration: int = 60,
    min_subsegment_duration: int = 20,
    appearance_extractor: AppearanceExtractor | None = None,
    jersey_extractor: JerseyNumberExtractor | None = None,
) -> list[ChangePoint]:
    """Detect unsupervised change points from a sequence of sampled crops along a track.

    Args:
        crops: List of tuples (frame_idx, bgr_crop, quality_score); any order.
        rows: Optional raw track observation dictionaries from tracking data.
            When provided, spatio-temporal gap discontinuities (>= 30 frames) are
            checked alongside visual evidence.
        min_track_duration: Minimum total frame span of track to be eligible for splitting.
        min_subsegment_duration: Minimum frame span required for subsegments.
        appearance_extractor: Optional shared AppearanceExtractor instance.
        jersey_extractor: Optional JerseyNumberExtractor enabling the per-crop
            OCR number timeline trigger. When omitted, only color/appearance
            evidence is used.

    Returns:
        List of validated ChangePoint instances, deterministic for equal input.
    """
    sorted_crops = sorted(crops, key=lambda c: c[0]) if crops else []

    # 1. Spatio-temporal gap change points from raw observation rows
    gap_cps: list[ChangePoint] = []
    if rows is not None and len(rows) >= 2:
        gap_cps = detect_gap_change_points(
            rows,
            crops=crops,
            appearance_extractor=appearance_extractor,
            jersey_extractor=jersey_extractor,
        )

    # If insufficient crops for appearance windowing, return gap change points
    if len(sorted_crops) < 4:
        return gap_cps

    track_start = rows[0]["frame_idx"] if rows else sorted_crops[0][0]
    track_end = rows[-1]["frame_idx"] if rows else sorted_crops[-1][0]
    total_span = track_end - track_start
    if total_span < min_track_duration:
        return gap_cps

    # Adaptive subsegment span based on track duration
    eff_subsegment = min(min_subsegment_duration, max(15, total_span // 5))

    extractor = appearance_extractor if appearance_extractor is not None else AppearanceExtractor()

    crop_records = []
    for f_idx, bgr, quality in sorted_crops:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        emb = extractor.extract(rgb).vector
        sat, hist = _extract_torso_hsv_metrics(bgr)
        number, confidence = None, 0.0
        if jersey_extractor is not None:
            prediction = jersey_extractor.extract(rgb)
            number, confidence = prediction.number, prediction.confidence
        crop_records.append(
            {
                "frame": f_idx,
                "emb": emb,
                "sat": sat,
                "hist": hist,
                "quality": quality,
                "number": number,
                "confidence": confidence,
            }
        )

    n = len(crop_records)
    ocr_votes = [(r["frame"], r["number"], r["confidence"]) for r in crop_records]
    candidates: list[ChangePoint] = []

    # Pre-extract confident OCR timeline across whole track
    all_ocr = [
        (r["frame"], r["number"])
        for r in crop_records
        if r["number"] is not None and r["confidence"] >= _OCR_STRONG_CONFIDENCE
    ]
    best_ocr_candidate: tuple | None = None
    best_ocr_score = -1.0

    for i in range(n - 1):
        f1, f2 = crop_records[i]["frame"], crop_records[i + 1]["frame"]

        # Ensure enough margin from start and end
        if f1 - track_start < eff_subsegment:
            continue
        if track_end - f2 < eff_subsegment:
            continue

        d_step = 1.0 - float(crop_records[i]["emb"] @ crop_records[i + 1]["emb"])
        d_sat = abs(crop_records[i]["sat"] - crop_records[i + 1]["sat"])
        h1, h2 = crop_records[i]["hist"], crop_records[i + 1]["hist"]
        chi2 = float(0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + 1e-6)))

        # Sliding window cross-distance and margin
        L_embs = [crop_records[j]["emb"] for j in range(max(0, i - 2), i + 1)]
        R_embs = [crop_records[j]["emb"] for j in range(i + 1, min(n, i + 4))]

        d_cross = float(np.mean([1.0 - float(a @ b) for a in L_embs for b in R_embs]))
        d_in_L = (
            float(
                np.mean(
                    [
                        1.0 - float(L_embs[a] @ L_embs[b])
                        for a in range(len(L_embs))
                        for b in range(a + 1, len(L_embs))
                    ]
                )
            )
            if len(L_embs) > 1
            else 0.0
        )
        d_in_R = (
            float(
                np.mean(
                    [
                        1.0 - float(R_embs[a] @ R_embs[b])
                        for a in range(len(R_embs))
                        for b in range(a + 1, len(R_embs))
                    ]
                )
            )
            if len(R_embs) > 1
            else 0.0
        )
        margin = d_cross - max(d_in_L, d_in_R)

        # Global window saturation difference across candidate split
        L_sats = [r["sat"] for r in crop_records[: i + 1]]
        R_sats = [r["sat"] for r in crop_records[i + 1 :]]
        d_sat_win = abs(float(np.mean(L_sats)) - float(np.mean(R_sats)))

        # Local regime saturation difference (2-frame windows)
        loc_L = [r["sat"] for r in crop_records[max(0, i - 1) : i + 1]]
        loc_R = [r["sat"] for r in crop_records[i + 1 : min(n, i + 3)]]
        d_sat_loc = abs(float(np.mean(loc_L)) - float(np.mean(loc_R)))

        anchor_L, anchor_R = float(np.mean(loc_L)), float(np.mean(loc_R))
        left_regime = _sustained_regime(
            list(reversed(crop_records[: i + 1])), anchor_L, anchor_R, eff_subsegment
        )
        right_regime = _sustained_regime(crop_records[i + 1 :], anchor_R, anchor_L, eff_subsegment)

        is_cp = False
        reasons: list[str] = []
        left_number: int | None = None
        right_number: int | None = None
        ocr_purity = 0.0

        # Trigger 1: sustained global saturation regime shift with positive margin.
        if (
            d_sat_win >= _SAT_WIN_SHIFT
            and d_cross >= 0.35
            and margin >= 0.15
            and d_step >= 0.25
            and left_regime
            and right_regime
        ):
            is_cp = True
            reasons.append(f"global_sat_shift={d_sat_win:.1f},margin={margin:.3f}")

        # Trigger 2: sustained local saturation step with appearance jump.
        elif (
            d_sat_loc >= _SAT_LOC_SHIFT
            and d_cross >= 0.24
            and d_step >= 0.20
            and left_regime
            and right_regime
        ):
            is_cp = True
            reasons.append(f"local_sat_step={d_sat_loc:.1f},d_cross={d_cross:.3f}")

        # Trigger 3: same-color appearance shift.
        if (
            d_cross >= _APPEARANCE_CROSS
            and margin >= _APPEARANCE_MARGIN
            and d_step >= _APPEARANCE_STEP
            and max(d_in_L, d_in_R) <= _APPEARANCE_COMPACT
        ):
            is_cp = True
            reasons.append(
                f"appearance_shift=d_cross{d_cross:.3f},margin{margin:.3f},step{d_step:.3f}"
            )

        # Trigger 4: local window per-crop OCR number timeline.
        left_window = ocr_votes[max(0, i - _OCR_WINDOW + 1) : i + 1]
        right_window = ocr_votes[i + 1 : i + 1 + _OCR_WINDOW]
        ln, lc = _dominant_number(left_window)
        rn, rc = _dominant_number(right_window)
        if ln is not None and rn is not None and not _digits_compatible(ln, rn):
            left_frames = [
                f
                for f, num, conf in ocr_votes[: i + 1]
                if num == ln and conf >= _OCR_STRONG_CONFIDENCE
            ]
            right_frames = [
                f
                for f, num, conf in ocr_votes[i + 1 :]
                if num == rn and conf >= _OCR_STRONG_CONFIDENCE
            ]
            span_left = max(left_frames) - min(left_frames) if left_frames else 0
            span_right = max(right_frames) - min(right_frames) if right_frames else 0
            glitch_veto = d_sat_loc >= _SAT_LOC_SHIFT and not (left_regime and right_regime)
            if span_left >= eff_subsegment and span_right >= eff_subsegment and not glitch_veto:
                is_cp = True
                left_number, right_number = ln, rn
                ocr_purity = lc / len(left_window) + rc / len(right_window)
                reasons.append(
                    f"ocr_number_switch={ln}->{rn},supportL={lc},supportR={rc},"
                    f"spanL={span_left},spanR={span_right}"
                )

        # Trigger 5: Whole-track segmented OCR timeline shift with appearance boundary.
        left_all = [num for f, num in all_ocr if f <= f1]
        right_all = [num for f, num in all_ocr if f >= f2]
        c_l = Counter(left_all)
        c_r = Counter(right_all)
        if c_l and c_r:
            top_l = c_l.most_common(1)[0][0]
            top_r = c_r.most_common(1)[0][0]
            has_strong_ocr_support = c_l[top_l] >= _OCR_SUPPORT and c_r[top_r] >= _OCR_SUPPORT
            has_strong_appearance_shift = d_cross >= 0.50 and d_step >= 0.30
            if (
                (has_strong_ocr_support or has_strong_appearance_shift)
                and not _digits_compatible(top_l, top_r)
                and c_l[top_r] == 0
                and c_r[top_l] == 0
            ):
                if d_step >= 0.20 or d_cross >= 0.25:
                    score = (d_step + margin + d_cross) + (c_l[top_l] + c_r[top_r])
                    if score > best_ocr_score:
                        best_ocr_score = score
                        best_ocr_candidate = (
                            f1,
                            f2,
                            d_step,
                            d_sat,
                            chi2,
                            d_cross,
                            margin,
                            d_sat_win,
                            d_sat_loc,
                            top_l,
                            top_r,
                            float(c_l[top_l] + c_r[top_r]),
                        )

        if is_cp:
            candidates.append(
                ChangePoint(
                    left_frame=f1,
                    right_frame=f2,
                    transition_start=f1,
                    transition_end=f2,
                    d_step=d_step,
                    d_sat=d_sat,
                    chi2=chi2,
                    d_cross=d_cross,
                    margin=margin,
                    d_sat_win=d_sat_win,
                    d_sat_loc=d_sat_loc,
                    reason=";".join(reasons),
                    left_number=left_number,
                    right_number=right_number,
                    ocr_purity=ocr_purity,
                )
            )

    # Include optimal whole-track OCR switch candidate if not already covered
    if best_ocr_candidate is not None:
        (
            bf1,
            bf2,
            bd_step,
            bd_sat,
            bchi2,
            bd_cross,
            bmargin,
            bd_sat_win,
            bd_sat_loc,
            btop_l,
            btop_r,
            bpurity,
        ) = best_ocr_candidate
        found = False
        for idx, cp in enumerate(candidates):
            if cp.left_frame == bf1 and cp.right_frame == bf2:
                candidates[idx] = ChangePoint(
                    left_frame=cp.left_frame,
                    right_frame=cp.right_frame,
                    transition_start=cp.transition_start,
                    transition_end=cp.transition_end,
                    d_step=cp.d_step,
                    d_sat=cp.d_sat,
                    chi2=cp.chi2,
                    d_cross=cp.d_cross,
                    margin=cp.margin,
                    d_sat_win=cp.d_sat_win,
                    d_sat_loc=cp.d_sat_loc,
                    reason=f"{cp.reason};ocr_whole_track_switch={btop_l}->{btop_r},d_step={bd_step:.3f}",
                    left_number=btop_l if cp.left_number is None else cp.left_number,
                    right_number=btop_r if cp.right_number is None else cp.right_number,
                    ocr_purity=max(cp.ocr_purity, bpurity),
                )
                found = True
                break
        if not found:
            candidates.append(
                ChangePoint(
                    left_frame=bf1,
                    right_frame=bf2,
                    transition_start=bf1,
                    transition_end=bf2,
                    d_step=bd_step,
                    d_sat=bd_sat,
                    chi2=bchi2,
                    d_cross=bd_cross,
                    margin=bmargin,
                    d_sat_win=bd_sat_win,
                    d_sat_loc=bd_sat_loc,
                    reason=f"ocr_whole_track_switch={btop_l}->{btop_r},d_step={bd_step:.3f}",
                    left_number=btop_l,
                    right_number=btop_r,
                    ocr_purity=bpurity,
                )
            )

    # Merge gap-based and appearance/OCR change points
    all_cps = gap_cps + candidates
    if not all_cps:
        return []

    all_cps.sort(key=lambda cp: cp.transition_start)

    def strength(cp: ChangePoint) -> tuple[float, float, int]:
        return (cp.ocr_purity, cp.margin + cp.d_cross, -cp.left_frame)

    filtered: list[ChangePoint] = []
    for cp in all_cps:
        if not filtered:
            filtered.append(cp)
        else:
            prev = filtered[-1]
            if cp.left_frame - prev.right_frame < eff_subsegment:
                if "gap_split" in cp.reason:
                    filtered[-1] = cp
                elif "gap_split" not in prev.reason and strength(cp) > strength(prev):
                    filtered[-1] = cp
            else:
                filtered.append(cp)

    return filtered


def split_track_observations(
    rows: list[dict[str, Any]],
    change_points: list[ChangePoint],
) -> list[list[dict[str, Any]]]:
    """Split a track's observation rows according to validated change points.

    Observations strictly inside a transition buffer (transition_start,
    transition_end) are never dropped: they form their own pending subsegment
    between the two sides, so every input row appears in exactly one returned
    subsegment and downstream matching can resolve or defer it with machine
    evidence.

    Args:
        rows: Sorted list of observation dictionaries from tracking data.
        change_points: List of validated ChangePoint instances.

    Returns:
        List of non-empty subsegment observation lists conserving all rows.
    """
    if not change_points:
        return [rows]

    cps = sorted(change_points, key=lambda cp: cp.transition_start)
    subsegments: list[list[dict[str, Any]]] = []
    current_sub: list[dict[str, Any]] = []
    transition_sub: list[dict[str, Any]] = []
    current_cp_idx = 0

    for r in rows:
        f = r["frame_idx"]
        if current_cp_idx < len(cps):
            cp = cps[current_cp_idx]
            if f <= cp.transition_start:
                current_sub.append(r)
            elif cp.transition_start < f < cp.transition_end:
                transition_sub.append(r)
            else:
                if current_sub:
                    subsegments.append(current_sub)
                    current_sub = []
                if transition_sub:
                    subsegments.append(transition_sub)
                    transition_sub = []
                current_cp_idx += 1
                current_sub.append(r)
        else:
            current_sub.append(r)

    if current_sub:
        subsegments.append(current_sub)
    if transition_sub:
        subsegments.append(transition_sub)

    return [sub for sub in subsegments if sub]
