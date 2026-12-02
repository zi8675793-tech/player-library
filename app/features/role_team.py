"""Multi-modal semantic feature extraction: Referee vs Player and Team Color Clustering.

This module extracts segment-level and crop-level role features (referee vs player)
and team jersey color features (e.g. Lakers gold/purple vs Timberwolves navy/white/black).
Tracks with severe occlusion, lighting anomalies, or low confidence are conservatively
classified as 'unknown_role' or 'unknown' to prevent false exclusions while avoiding
proactive absorption.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.dual_stream import TrackletSegment

__all__ = [
    "PersonRolePrediction",
    "SemanticTrackletPrediction",
    "TeamColorPrediction",
    "TeamPaletteModel",
    "TorsoPaletteDescriptor",
    "calibrate_team_palettes",
    "classify_corpus_roles_and_teams",
    "classify_role_and_team_from_crops",
    "classify_role_from_crop",
    "classify_team_from_crop",
    "detect_scoreboard_top_row",
    "extract_segment_role_and_team",
    "extract_torso_descriptor",
    "strip_scoreboard_overlay",
]


def detect_scoreboard_top_row(
    img: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> int | None:
    """Detect the top pixel row of a bottom broadcast scoreboard banner inside a crop."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return None
    h, w = img.shape[:2]
    if h < 60 or w < 30:
        return None
    if bbox_xyxy is not None and frame_height is not None and frame_height > 0:
        if float(bbox_xyxy[3]) <= 0.72 * float(frame_height):
            return None
        y_start = max(10, int(h * 0.25), int(0.71 * float(frame_height) - float(bbox_xyxy[1])))
    else:
        y_start = max(10, int(h * 0.26))
    y_end = min(h - 14, int(h * 0.86))
    if y_start >= y_end:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    in_hud_band = bbox_xyxy is not None and frame_height is not None and frame_height > 0
    for y in range(y_start, y_end):
        row = gray[y].astype(np.float32)
        above = gray[y - 2 : y].astype(np.float32)
        below = gray[y + 3 : min(h, y + 26)].astype(np.float32)
        if below.shape[0] < 12:
            continue
        bright_cols = float(np.mean(row >= 145))
        step_up = float(np.mean((row - above.mean(axis=0)) >= 25))
        if bright_cols >= 0.72 and step_up >= 0.50:
            dark_below = float(np.mean(below < 50))
            very_dark_cols = float(np.mean(np.mean(below < 65, axis=0) >= 0.50))
            if dark_below >= 0.35 and very_dark_cols >= 0.45:
                return y
        if y + 22 <= h:
            step_dn = float(
                np.mean(
                    (gray[max(0, y - 3) : y].mean(axis=0) - gray[y + 1 : y + 4].mean(axis=0)) >= 35
                )
            )
            flat_dark = float(np.mean(np.mean(gray[y + 2 : y + 16] < 38, axis=0) >= 0.75))
            card_bright_text = float(np.mean(gray[y + 2 : min(h, y + 42)] >= 160))
            if step_dn >= 0.70 and flat_dark >= 0.70 and (in_hud_band or card_bright_text >= 0.025):
                return y
        # Partial left/right scoreboard corner (e.g. 52_14_585) when bbox reaches HUD zone,
        # or sharp bottom white-rule scoreboard edge (e.g. 24_44_671) even without bbox_xyxy.
        if (in_hud_band and bright_cols >= 0.38 and step_up >= 0.30) or (
            not in_hud_band and y >= int(h * 0.45) and bright_cols >= 0.55 and step_up >= 0.42
        ):
            dark_cols = float(np.mean(np.mean(below < 50, axis=0) >= 0.65))
            if dark_cols >= 0.35:
                return y
    return None


def strip_scoreboard_overlay(
    img: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> tuple[np.ndarray, float]:
    """Crop above any broadcast scoreboard overlay; returns (cropped_img, visible_fraction)."""
    cut_y = detect_scoreboard_top_row(img, bbox_xyxy=bbox_xyxy, frame_height=frame_height)
    if cut_y is None or cut_y < 18:
        return img, 1.0
    h = img.shape[0]
    return img[:cut_y], float(cut_y / max(h, 1))


def _green_accent_ratio(bgr: np.ndarray) -> float:
    h = bgr.shape[0]
    roi = bgr[int(h * 0.14) : int(h * 0.72), :]
    if roi.size == 0:
        return 0.0
    rhsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    B = roi[:, :, 0].astype(np.int16)
    G = roi[:, :, 1].astype(np.int16)
    R = roi[:, :, 2].astype(np.int16)
    return float(np.mean((G - R >= 10) & (G - B >= 10) & (rhsv[:, :, 2] >= 60)))


def _is_blue_court_floor(
    torso_bgr: np.ndarray,
    t_hsv: np.ndarray,
    *,
    gx_mean: float,
    stripe_ratio: float,
    dark_pants_ratio: float,
    green_ratio: float,
) -> bool:
    if torso_bgr.size == 0 or green_ratio >= 0.005 or dark_pants_ratio >= 0.05:
        return False
    H, S, V = t_hsv[:, :, 0], t_hsv[:, :, 1], t_hsv[:, :, 2]
    B = torso_bgr[:, :, 0].astype(np.int16)
    R = torso_bgr[:, :, 2].astype(np.int16)
    flr_blue = float(np.mean((B - R >= 15) & (S <= 160) & (V >= 85) & (V <= 190)))
    t_dark = float(np.mean(V < 85))
    t_gold = float(np.mean((H >= 13) & (H <= 42) & (S >= 90) & (V >= 80)))
    return (
        flr_blue >= 0.35
        and t_dark < 0.10
        and t_gold < 0.08
        and (stripe_ratio < 0.85 or gx_mean < 35.0)
    )


def _is_seated_top_bench_crop(bgr: np.ndarray) -> bool:
    h, w = bgr.shape[:2]
    if h < 40 or w < 16:
        return False
    shorts = bgr[int(h * 0.46) : int(h * 0.74), int(w * 0.20) : int(w * 0.80)]
    legs = bgr[int(h * 0.52) : int(h * 0.85), int(w * 0.20) : int(w * 0.80)]
    if shorts.size == 0 or legs.size == 0:
        return False
    shsv = cv2.cvtColor(shorts, cv2.COLOR_BGR2HSV)
    lhsv = cv2.cvtColor(legs, cv2.COLOR_BGR2HSV)
    s_gold = float(
        np.mean(
            (shsv[:, :, 0] >= 13)
            & (shsv[:, :, 0] <= 42)
            & (shsv[:, :, 1] >= 95)
            & (shsv[:, :, 2] >= 80)
        )
    )
    lB = legs[:, :, 0].astype(np.int16)
    lG = legs[:, :, 1].astype(np.int16)
    lR = legs[:, :, 2].astype(np.int16)
    l_purp = float(
        np.mean(
            (lhsv[:, :, 0] >= 125)
            & (lhsv[:, :, 0] <= 165)
            & (lhsv[:, :, 1] >= 45)
            & (lR > lG + 6)
            & (lB > lG + 6)
        )
    )
    l_dark = float(np.mean(lhsv[:, :, 2] < 65))
    grn = _green_accent_ratio(bgr)
    if s_gold > 0.36:
        return False
    return (l_purp >= 0.09 and l_dark >= 0.23) or (l_dark >= 0.52 and grn < 0.005)


@dataclass(frozen=True)
class PersonRolePrediction:
    """Predicted role for a person crop or trajectory."""

    role: str  # "player", "referee", "unknown_role"
    confidence: float
    details: dict[str, Any]


@dataclass(frozen=True)
class TeamColorPrediction:
    """Predicted team assignment based on torso color clustering."""

    team: str  # "LAL", "MIN", "unknown"
    confidence: float
    details: dict[str, Any]


@dataclass(frozen=True)
class SemanticTrackletPrediction:
    """Unified semantic prediction (role + team) for a tracklet segment."""

    role: str  # "player", "referee", "unknown_role"
    team: str  # "LAL", "MIN", "unknown"
    role_confidence: float
    team_confidence: float
    details: dict[str, Any]


def classify_role_from_crop(
    img: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> PersonRolePrediction:
    """Classify a single body crop as referee, player, or unknown_role."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "invalid_image"})

    orig_h, _orig_w = img.shape[:2]
    work, visible_frac = strip_scoreboard_overlay(
        img, bbox_xyxy=bbox_xyxy, frame_height=frame_height
    )
    if visible_frac < 0.42:
        return PersonRolePrediction(
            "unknown_role", 0.0, {"reason": "scoreboard_occluded", "visible_frac": visible_frac}
        )

    h, w = work.shape[:2]
    if h < 15 or w < 8:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "image_too_small"})

    # Preserve anatomical torso alignment against original height when bottom HUD is stripped.
    if visible_frac < 0.72 and orig_h > h:
        y_t1 = min(h - 1, int(orig_h * 0.16))
        y_t2 = min(h, int(orig_h * 0.52))
        if y_t2 - y_t1 >= 8:
            torso = work[y_t1:y_t2, int(w * 0.20) : int(w * 0.80)]
            t_hsv_hud = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
            t_s_hud = float(np.mean(t_hsv_hud[:, :, 1]))
            t_v_hud = float(np.mean(t_hsv_hud[:, :, 2]))
            t_gold_hud = float(
                np.mean(
                    (t_hsv_hud[:, :, 0] >= 13)
                    & (t_hsv_hud[:, :, 0] <= 42)
                    & (t_hsv_hud[:, :, 1] >= 95)
                    & (t_hsv_hud[:, :, 2] >= 80)
                )
            )
            t_gray_hud = float(
                np.mean(
                    (t_hsv_hud[:, :, 1] <= 55)
                    & (t_hsv_hud[:, :, 2] >= 75)
                    & (t_hsv_hud[:, :, 2] <= 205)
                )
            )
            grn_hud = _green_accent_ratio(torso)
            veto_hud = grn_hud >= 0.007 or t_gold_hud >= 0.22
            if veto_hud:
                return PersonRolePrediction(
                    "player",
                    float(np.clip(0.60 + 0.40 * (t_s_hud / 255.0), 0.0, 1.0)),
                    {"reason": "hud_clipped_uniform", "visible_frac": visible_frac},
                )
            if t_gray_hud >= 0.30 and t_s_hud < 90 and t_v_hud >= 60:
                return PersonRolePrediction(
                    "referee",
                    0.75,
                    {"reason": "hud_clipped_referee_polo", "visible_frac": visible_frac},
                )
        return PersonRolePrediction(
            "unknown_role", 0.0, {"reason": "hud_lower_occluded", "visible_frac": visible_frac}
        )

    # Extract torso: [15%..50% height, 20%..80% width]
    # Extract lower body: [55%..95% height, 20%..80% width]
    torso = work[int(h * 0.15) : int(h * 0.50), int(w * 0.20) : int(w * 0.80)]
    lower = work[int(h * 0.55) : int(h * 0.95), int(w * 0.20) : int(w * 0.80)]

    if torso.size == 0 or lower.size == 0:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "empty_region"})

    # Degenerate low contrast / flat crop rejection guard
    gray_full = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray_full)) < 4.0 or (int(gray_full.max()) - int(gray_full.min())) < 12:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "degenerate_low_contrast"})

    t_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    l_hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)

    t_s = float(np.mean(t_hsv[:, :, 1]))
    t_v = float(np.mean(t_hsv[:, :, 2]))
    l_s = float(np.mean(l_hsv[:, :, 1]))
    l_v = float(np.mean(l_hsv[:, :, 2]))

    # Lighting anomaly guard
    if t_v < 15 or t_v > 250:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "lighting_anomaly", "t_v": t_v})

    # Vertical stripe analysis on torso
    gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_mean = float(np.mean(np.abs(gx)))
    gy_mean = float(np.mean(np.abs(gy)))
    stripe_ratio = float(gx_mean / (gy_mean + 1e-6))
    col_std = float(np.std(np.mean(gray, axis=0)))

    # Dark trousers detection in lower body (V < 75, S < 90)
    dark_pants_ratio = float(np.mean((l_hsv[:, :, 2] < 75) & (l_hsv[:, :, 1] < 90)))

    details = {
        "torso_s": t_s,
        "torso_v": t_v,
        "lower_s": l_s,
        "lower_v": l_v,
        "dark_pants_ratio": dark_pants_ratio,
        "stripe_ratio": stripe_ratio,
        "col_std": col_std,
        "gx_mean": gx_mean,
    }

    # Referee signatures:
    # 1. Low torso color saturation (black & white stripes)
    # 2. Dark pants (solid black trousers)
    # 3. High horizontal gradient / vertical stripe frequency
    green_ratio = _green_accent_ratio(work)
    if _is_blue_court_floor(
        torso,
        t_hsv,
        gx_mean=gx_mean,
        stripe_ratio=stripe_ratio,
        dark_pants_ratio=dark_pants_ratio,
        green_ratio=green_ratio,
    ):
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "empty_court_floor"})

    t_gold = float(
        np.mean(
            (t_hsv[:, :, 0] >= 13)
            & (t_hsv[:, :, 0] <= 42)
            & (t_hsv[:, :, 1] >= 95)
            & (t_hsv[:, :, 2] >= 80)
        )
    )
    t_gray_polo = float(
        np.mean((t_hsv[:, :, 1] <= 55) & (t_hsv[:, :, 2] >= 75) & (t_hsv[:, :, 2] <= 205))
    )
    thigh_patch = work[int(h * 0.52) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]
    shin_patch = work[int(h * 0.75) : int(h * 0.93), int(w * 0.25) : int(w * 0.75)]
    thigh_hsv = cv2.cvtColor(thigh_patch, cv2.COLOR_BGR2HSV) if thigh_patch.size > 0 else l_hsv
    shin_hsv = cv2.cvtColor(shin_patch, cv2.COLOR_BGR2HSV) if shin_patch.size > 0 else l_hsv
    thigh_dark = float(np.mean((thigh_hsv[:, :, 2] < 85) & (thigh_hsv[:, :, 1] < 95)))
    shin_dark = float(np.mean((shin_hsv[:, :, 2] < 85) & (shin_hsv[:, :, 1] < 95)))
    dark_pants_95 = float(np.mean((l_hsv[:, :, 2] < 95) & (l_hsv[:, :, 1] < 95)))
    player_uniform_veto = green_ratio >= 0.007 or t_gold >= 0.22

    is_referee = False
    if not player_uniform_veto:
        if dark_pants_ratio >= 0.25 or (l_v < 85 and dark_pants_ratio >= 0.14):
            if t_s < 95 and (stripe_ratio >= 0.95 or col_std >= 12.0 or gx_mean >= 35.0):
                is_referee = True
            elif dark_pants_ratio >= 0.28 and stripe_ratio >= 1.15 and t_s < 110:
                is_referee = True
        elif (
            dark_pants_ratio >= 0.15
            and shin_dark >= 0.08
            and stripe_ratio >= 1.10
            and col_std >= 22.0
            and t_s < 85
        ):
            is_referee = True
        elif (
            t_gray_polo >= 0.38
            and thigh_dark >= 0.14
            and shin_dark >= 0.03
            and t_s < 72
            and col_std < 28.0
            and stripe_ratio >= 0.95
        ):
            is_referee = True
        elif (
            t_gray_polo >= 0.32
            and t_s < 70
            and col_std < 22.0
            and stripe_ratio >= 1.02
            and shin_dark >= 0.02
        ):
            is_referee = True
        elif dark_pants_ratio >= 0.11 and shin_dark >= 0.14 and t_gray_polo >= 0.14 and t_s < 72:
            is_referee = True
        elif t_gray_polo >= 0.14 and shin_dark >= 0.12 and dark_pants_95 >= 0.16 and t_s < 85:
            is_referee = True
        elif (
            t_gray_polo >= 0.14
            and dark_pants_95 >= 0.16
            and thigh_dark >= 0.20
            and shin_dark >= 0.06
            and t_s < 85
        ):
            is_referee = True
        elif (
            dark_pants_95 >= 0.25
            and shin_dark >= 0.08
            and t_s < 85
            and (stripe_ratio >= 1.10 or col_std >= 20.0)
        ):
            is_referee = True
        elif (
            dark_pants_ratio >= 0.35
            and t_gray_polo >= 0.12
            and t_s < 115
            and (stripe_ratio >= 0.92 or col_std >= 14.0)
        ):
            is_referee = True

    if is_referee:
        conf = float(
            np.clip(0.60 + 0.25 * dark_pants_ratio + 0.15 * min(1.0, stripe_ratio / 1.5), 0.0, 1.0)
        )
        return PersonRolePrediction("referee", conf, details)

    # Player signatures:
    # Explicit uniform color match, colored jersey (t_s >= 80), or shorts with bare legs / lower dark_pants_ratio
    if player_uniform_veto or t_s >= 80 or dark_pants_ratio < 0.25 or l_v > 130:
        conf = float(np.clip(0.60 + 0.40 * (t_s / 255.0), 0.0, 1.0))
        return PersonRolePrediction("player", conf, details)

    # Moderate/ambiguous regions
    return PersonRolePrediction("unknown_role", 0.0, details)


def classify_team_from_crop(
    img: np.ndarray,
    *,
    is_referee: bool = False,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> TeamColorPrediction:
    """Classify torso jersey color into Lakers (LAL), Timberwolves (MIN), or unknown."""
    if is_referee:
        return TeamColorPrediction("unknown", 0.0, {"reason": "referee_no_team"})

    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return TeamColorPrediction("unknown", 0.0, {"reason": "invalid_image"})

    work, visible_frac = strip_scoreboard_overlay(
        img, bbox_xyxy=bbox_xyxy, frame_height=frame_height
    )
    if visible_frac < 0.42:
        return TeamColorPrediction(
            "unknown", 0.0, {"reason": "scoreboard_occluded", "visible_frac": visible_frac}
        )

    h, w = work.shape[:2]
    if h < 15 or w < 8:
        return TeamColorPrediction("unknown", 0.0, {"reason": "image_too_small"})

    # Degenerate low contrast / flat crop rejection guard
    gray_full = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray_full)) < 4.0 or (int(gray_full.max()) - int(gray_full.min())) < 12:
        return TeamColorPrediction("unknown", 0.0, {"reason": "degenerate_low_contrast"})

    # Sample central torso regions:
    # Mid-torso: [0.18*h : 0.60*h, 0.20*w : 0.80*w]
    # Lower-torso: [0.40*h : 0.78*h, 0.20*w : 0.80*w]
    t_mid = work[int(h * 0.18) : int(h * 0.60), int(w * 0.20) : int(w * 0.80)]
    t_low = work[int(h * 0.40) : int(h * 0.78), int(w * 0.20) : int(w * 0.80)]
    if t_mid.size == 0:
        return TeamColorPrediction("unknown", 0.0, {"reason": "empty_torso"})

    # Guard empty painted court floor crops (e.g. ankles over blue paint, zero jersey/dark shorts)
    torso_chk = work[int(h * 0.15) : int(h * 0.50), int(w * 0.20) : int(w * 0.80)]
    low_chk = work[int(h * 0.55) : int(h * 0.95), int(w * 0.20) : int(w * 0.80)]
    if torso_chk.size > 0 and low_chk.size > 0:
        thsv_chk = cv2.cvtColor(torso_chk, cv2.COLOR_BGR2HSV)
        lhsv_chk = cv2.cvtColor(low_chk, cv2.COLOR_BGR2HSV)
        tgray_chk = cv2.cvtColor(torso_chk, cv2.COLOR_BGR2GRAY)
        gx_c = float(np.mean(np.abs(cv2.Sobel(tgray_chk, cv2.CV_32F, 1, 0, ksize=3))))
        gy_c = float(np.mean(np.abs(cv2.Sobel(tgray_chk, cv2.CV_32F, 0, 1, ksize=3))))
        dp_c = float(np.mean((lhsv_chk[:, :, 2] < 75) & (lhsv_chk[:, :, 1] < 90)))
        if _is_blue_court_floor(
            torso_chk,
            thsv_chk,
            gx_mean=gx_c,
            stripe_ratio=float(gx_c / (gy_c + 1e-6)),
            dark_pants_ratio=dp_c,
            green_ratio=_green_accent_ratio(work),
        ):
            return TeamColorPrediction("unknown", 0.0, {"reason": "empty_court_floor"})

    def calc_fractions(patch: np.ndarray) -> tuple[float, float, float, float, float, bool]:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        r_i = patch[:, :, 2].astype(np.int16)
        g_i = patch[:, :, 1].astype(np.int16)
        b_i = patch[:, :, 0].astype(np.int16)
        rb_diff = r_i - b_i
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        patch_gray_std = float(np.std(patch_gray))
        patch_col_dx = (
            float(np.mean(np.abs(np.diff(patch_gray.astype(np.int16), axis=1))))
            if patch_gray.shape[1] > 1
            else 0.0
        )

        # Lakers palette:
        # Gold/Yellow: H in [13, 42] with bright S>=110 or shadowed gold S>=85 & R-B>=20
        # Vivid Purple: H in [136, 162], separated from navy blue (H <= 135)
        gold = (
            (H >= 13)
            & (H <= 42)
            & (((S >= 110) & (V >= 85)) | ((S >= 85) & (V >= 60) & (V <= 115) & (rb_diff >= 20)))
        )
        purple = (
            (H >= 136) & (H <= 162) & (S >= 85) & (V >= 65) & (r_i > g_i + 15) & (b_i > g_i + 15)
        )
        lal = gold | purple

        # Timberwolves palette:
        # Navy/Dark Blue: H in [80, 135], S >= 15, V in [15, 130]
        # Cool/neutral dark jersey: V in [15, 75], S <= 120, excluding warm floor/skin tones
        # Textured dark slate/charcoal jersey (observed MIN: H=10..63, S=42..65, V=59..92, R-B=+3..+28):
        # requires real texture (patch_gray_std >= 8.0 and patch_col_dx >= 2.0) so flat/banded crops stay unknown.
        # White: S <= 35, V >= 140, cool/neutral
        is_warm_tone = (rb_diff > 3) & (H < 65)
        navy_blue = (H >= 80) & (H <= 135) & (S >= 15) & (V <= 130) & (V >= 15)
        dark_jersey = (V >= 15) & (V <= 75) & (S <= 120) & ~is_warm_tone
        is_textured = patch_gray_std >= 8.0 and patch_col_dx >= 2.0
        textured_charcoal = (
            (V >= 18) & (V <= 96) & (S <= 78) & (rb_diff <= 28) & ~lal
            if is_textured
            else np.zeros_like(lal, dtype=bool)
        )
        white = (S <= 35) & (V >= 140) & ~is_warm_tone
        dark_timber = navy_blue | dark_jersey | textured_charcoal
        timber = dark_timber | white
        used_charcoal = bool(
            is_textured
            and float(np.mean(textured_charcoal & ~(navy_blue | dark_jersey | white))) > 0.05
        )
        return (
            float(np.mean(lal)),
            float(np.mean(timber)),
            float(np.mean(dark_timber)),
            float(np.mean(S)),
            float(np.mean(V)),
            used_charcoal,
        )

    lal_m, min_m, dark_min_m, s_m, v_m, min_m_charcoal = calc_fractions(t_mid)
    lal_l, min_l, dark_min_l, s_l, v_l, min_l_charcoal = calc_fractions(t_low)

    details = {
        "torso_s": s_m,
        "torso_v": v_m,
        "lal_fraction": lal_m,
        "min_fraction": min_m,
        "lal_fraction_low": lal_l,
        "min_fraction_low": min_l,
        "dark_min_low": dark_min_l,
    }

    # Lighting anomaly guard
    if v_m < 20 or v_m > 250:
        return TeamColorPrediction(
            "unknown", 0.0, {**details, "reason": "lighting_anomaly", "t_v": v_m}
        )

    # Bright-gold LAL players wearing white leg tights have high `white` in t_low but low `dark_min_l`.
    # Preserve multi-subject upper-gold/lower-navy occlusion detection (Clip 12 T7 F614) using dark_min_l.
    if lal_m >= 0.20 and dark_min_l >= 0.20 and dark_min_l > lal_l:
        if not (lal_m >= 0.35 and s_m >= 140 and v_m >= 140 and dark_min_l < 0.45) and not (
            lal_m >= 0.30 and s_m >= 150 and v_m >= 150 and s_l >= 125
        ):
            conf = float(np.clip(dark_min_l * 1.5, 0.5, 1.0))
            return TeamColorPrediction("MIN", conf, details)
    if min_m >= 0.20 and lal_l >= 0.20 and lal_l > min_l:
        conf = float(np.clip(lal_l * 1.5, 0.5, 1.0))
        return TeamColorPrediction("LAL", conf, details)

    # Contested patch guard: ignore white highlights/background when torso is predominantly bright LAL gold.
    if lal_m >= 0.20 and min_m >= 0.20:
        if lal_m >= 0.35 and s_m >= 140 and v_m >= 140 and lal_m > dark_min_m + 0.08:
            conf = float(np.clip(lal_m, 0.5, 1.0))
            return TeamColorPrediction("LAL", conf, details)
        if lal_m > min_m + 0.15:
            conf = float(np.clip(lal_m, 0.5, 1.0))
            return TeamColorPrediction("LAL", conf, details)
        elif min_m > lal_m + 0.15:
            conf = float(np.clip(min_m, 0.5, 1.0))
            return TeamColorPrediction("MIN", conf, details)
        return TeamColorPrediction("unknown", 0.0, {**details, "reason": "contested_colors"})

    # Standard dominance criteria
    if lal_m >= 0.24 and lal_m > min_m + 0.08 and s_m >= 78:
        conf = float(np.clip(lal_m * 1.5, 0.5, 1.0))
        return TeamColorPrediction("LAL", conf, details)

    lal_cap_m = 0.08 if min_m_charcoal else 0.15
    if min_m >= 0.18 and min_m > lal_m + 0.08 and lal_m < lal_cap_m:
        conf = float(np.clip(min_m * 1.5, 0.5, 1.0))
        return TeamColorPrediction("MIN", conf, details)

    lal_cap_l = 0.08 if min_l_charcoal else 0.15
    if min_l >= 0.25 and min_l > lal_l + 0.10 and lal_m < lal_cap_l and lal_l < lal_cap_l:
        conf = float(np.clip(min_l * 1.5, 0.5, 1.0))
        return TeamColorPrediction("MIN", conf, details)

    return TeamColorPrediction("unknown", 0.0, details)


def classify_role_and_team_from_crops(
    crops: Sequence[np.ndarray | tuple[int, np.ndarray, float]],
    *,
    crop_bboxes: Sequence[Sequence[float] | None] | None = None,
    frame_height: int | None = None,
) -> SemanticTrackletPrediction:
    """Aggregate multi-frame crop observations to predict segment role and team."""
    raw_images: list[np.ndarray] = []
    bboxes: list[Sequence[float] | None] = []
    for idx, item in enumerate(crops):
        bbox = crop_bboxes[idx] if crop_bboxes is not None and idx < len(crop_bboxes) else None
        if isinstance(item, np.ndarray):
            raw_images.append(item)
            bboxes.append(bbox)
        elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], np.ndarray):
            raw_images.append(item[1])
            bboxes.append(bbox)

    if not raw_images:
        return SemanticTrackletPrediction(
            "unknown_role", "unknown", 0.0, 0.0, {"reason": "no_crops"}
        )

    fh = frame_height
    if fh is None and crop_bboxes is not None:
        fh = 1080
    if crop_bboxes is not None and fh is not None and fh > 0:
        valid_bboxes = [b for b in bboxes if b is not None and len(b) >= 4]
        if valid_bboxes:
            med_y1 = float(np.median([float(b[1]) for b in valid_bboxes]))
            med_y2 = float(np.median([float(b[3]) for b in valid_bboxes]))
            if med_y1 / fh <= 0.245 and med_y2 / fh <= 0.415:
                bench_votes = sum(1 for img in raw_images if _is_seated_top_bench_crop(img))
                if bench_votes >= max(1, int(math.ceil(len(raw_images) * 0.50))):
                    return SemanticTrackletPrediction(
                        "unknown_role",
                        "unknown",
                        0.0,
                        0.0,
                        {"reason": "top_sideline_bench", "bench_votes": bench_votes},
                    )

    role_preds = [
        classify_role_from_crop(img, bbox_xyxy=bb, frame_height=fh)
        for img, bb in zip(raw_images, bboxes, strict=True)
    ]
    ref_votes = sum(1 for p in role_preds if p.role == "referee")
    player_votes = sum(1 for p in role_preds if p.role == "player")
    total = len(role_preds)

    if ref_votes >= max(1, int(math.ceil(total * 0.45))):
        role = "referee"
        role_conf = float(ref_votes / total)
    elif player_votes >= max(1, int(math.ceil(total * 0.55))):
        role = "player"
        role_conf = float(player_votes / total)
    else:
        role = "unknown_role"
        role_conf = 0.0

    if role == "referee":
        return SemanticTrackletPrediction(
            "referee",
            "unknown",
            role_conf,
            0.0,
            {"ref_votes": ref_votes, "player_votes": player_votes, "total": total},
        )

    team_preds = [
        classify_team_from_crop(img, is_referee=False, bbox_xyxy=bb, frame_height=fh)
        for img, bb in zip(raw_images, bboxes, strict=True)
    ]
    lal_votes = sum(1 for p in team_preds if p.team == "LAL")
    min_votes = sum(1 for p in team_preds if p.team == "MIN")
    decided_votes = lal_votes + min_votes

    def _is_dominant_team(winner: int, loser: int) -> bool:
        if winner <= 0 or decided_votes <= 0:
            return False
        if total <= 1:
            return winner > loser
        req_margin = 2 if loser == 0 else max(2, int(math.ceil(0.15 * total)))
        return (
            winner >= loser + req_margin
            and winner / total >= 0.48
            and winner / decided_votes >= 0.70
        )

    if _is_dominant_team(lal_votes, min_votes):
        team = "LAL"
        team_conf = float(lal_votes / total)
    elif _is_dominant_team(min_votes, lal_votes):
        team = "MIN"
        team_conf = float(min_votes / total)
    else:
        team = "unknown"
        team_conf = 0.0

    # Mixed occlusion where multiple frames cleanly match referee stripes/trousers and no team dominates,
    # or strong minority referee votes without competing LAL detections.
    if (team == "unknown" and ref_votes >= 2 and ref_votes >= math.ceil(total * 0.33)) or (
        lal_votes == 0 and ref_votes >= 3 and ref_votes >= math.ceil(total * 0.35)
    ):
        return SemanticTrackletPrediction(
            "referee",
            "unknown",
            float(ref_votes / total),
            0.0,
            {"ref_votes": ref_votes, "player_votes": player_votes, "total": total},
        )

    return SemanticTrackletPrediction(
        role,
        team,
        role_conf,
        team_conf,
        {
            "role_votes": {"referee": ref_votes, "player": player_votes},
            "team_votes": {"LAL": lal_votes, "MIN": min_votes},
            "total_crops": total,
        },
    )


def extract_segment_role_and_team(
    segment: TrackletSegment, track_root: str | Path | None = None
) -> SemanticTrackletPrediction:
    """Extract role and team predictions for a TrackletSegment from on-disk crop samples."""
    if track_root is None:
        track_root = Path("test/track")
    else:
        track_root = Path(track_root)

    crops: list[np.ndarray] = []
    bboxes: list[Sequence[float]] = []
    for obs in segment.observations:
        if obs.crop_path:
            p = track_root / obs.crop_path
            if p.is_file():
                img = cv2.imread(str(p))
                if img is not None:
                    crops.append(img)
                    bboxes.append(obs.bbox_xyxy)

    return classify_role_and_team_from_crops(crops, crop_bboxes=bboxes)


@dataclass(frozen=True, slots=True)
class TorsoPaletteDescriptor:
    """Color-space torso and trouser summary used for cross-game palette calibration."""

    lab: tuple[float, float, float]
    chroma: float
    saturation: float
    value: float
    thigh_dark: float
    shin_dark: float
    stripe_score: float
    upper_l_p75: float = 0.0
    upper_white_frac: float = 0.0
    fg_lab: tuple[float, float, float] | None = None
    shin_bare_frac: float = 0.0
    stripe_ratio: float = 0.0


@dataclass(frozen=True, slots=True)
class TeamPaletteModel:
    """Unsupervised 2-team Lab centers and separation margin learned from a match corpus."""

    labels: tuple[str, str]
    centers_lab: tuple[tuple[float, float, float], tuple[float, float, float]]
    inter_team_distance: float


def _is_referee_descriptor_like(
    *,
    chroma: float,
    saturation: float,
    stripe_score: float,
    stripe_ratio: float,
    thigh_dark: float,
    shin_dark: float,
    shin_bare_frac: float,
    l_val: float,
    upper_white_frac: float,
) -> bool:
    """Identify neutral-grey or black/white-striped referee torso paired with dark trousers."""
    trouser_ok = (thigh_dark >= 0.38 and shin_dark >= 0.30) or (
        thigh_dark >= 0.28 and shin_dark >= 0.55 and (thigh_dark + shin_dark) >= 0.90
    )
    if not trouser_ok:
        return False

    # Bright white jerseys (e.g. home white uniforms over black leg tights) must not
    # be mistaken for grey referee polos or striped shirts unless full trouser + zebra stripes hold.
    if l_val >= 132.0 or upper_white_frac >= 0.38:
        return (
            thigh_dark >= 0.75
            and shin_dark >= 0.75
            and (
                (chroma <= 4.0 and saturation <= 20.0 and l_val < 168.0)
                or (
                    stripe_score >= 22.0
                    and stripe_ratio >= 1.15
                    and chroma <= 10.0
                    and saturation <= 82.0
                )
            )
        )

    # Players wearing shorts show exposed calves or white socks unless trousers cover
    # the shin.  This guard must run before the neutral-polo branch: a dark green
    # player jersey can otherwise pass as a grey referee polo when its torso is
    # shadowed.
    if shin_bare_frac >= 0.28 and shin_dark < 0.65:
        return False

    neutral_grey_polo = (
        chroma <= 8.0
        and saturation <= 78.0
        and l_val <= 125.0
        and (
            (thigh_dark >= 0.48 and shin_dark >= 0.30) or (thigh_dark >= 0.28 and shin_dark >= 0.55)
        )
        and (thigh_dark + shin_dark) >= 0.78
    )
    if neutral_grey_polo:
        return True

    # Players wearing shorts show exposed calves or white socks unless trousers cover the shin.
    if shin_dark < 0.48 and shin_bare_frac >= 0.45:
        return False
    neutral_polo = saturation <= 80.0 and chroma <= 10.5
    striped_shirt = (
        stripe_score >= 16.0
        and (stripe_ratio >= 1.05 or stripe_ratio == 0.0)
        and saturation <= 82.0
        and chroma <= 10.5
    )
    return neutral_polo or striped_shirt


def extract_torso_descriptor(
    bgr: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> TorsoPaletteDescriptor | None:
    """Extract HUD-stripped, anatomically aligned Lab torso & trouser descriptor from a crop."""
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return None
    bgr, visible_frac = strip_scoreboard_overlay(
        bgr, bbox_xyxy=bbox_xyxy, frame_height=frame_height
    )
    if bgr.size == 0 or bgr.shape[0] < 16 or bgr.shape[1] < 8:
        return None

    h, w = bgr.shape[:2]
    if visible_frac < 0.72:
        t_y1 = int(h * (0.20 / max(0.32, visible_frac)))
        t_y2 = int(h * min(0.88, 0.56 / max(0.32, visible_frac)))
    else:
        t_y1, t_y2 = int(h * 0.20), int(h * 0.56)
    if t_y2 <= t_y1 + 2:
        t_y1, t_y2 = int(h * 0.16), max(int(h * 0.16) + 3, int(h * 0.60))

    torso = bgr[t_y1:t_y2, int(w * 0.22) : int(w * 0.78)]
    if torso.size == 0 or torso.shape[0] < 3 or torso.shape[1] < 3:
        return None

    lab_patch = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_patch = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).astype(np.float32)
    med_l, med_a, med_b = (float(x) for x in np.median(lab_patch, axis=(0, 1)))
    chroma = float(math.hypot(med_a - 128.0, med_b - 128.0))
    med_s = float(np.median(hsv_patch[:, :, 1]))
    med_v = float(np.median(hsv_patch[:, :, 2]))

    # Upper-chest foreground distribution (resists partial dark-opponent occlusion & lower shadow).
    u_y2 = min(t_y2, t_y1 + max(3, int((t_y2 - t_y1) * 0.75)))
    upper_chest = bgr[t_y1:u_y2, int(w * 0.25) : int(w * 0.75)]
    if upper_chest.size > 0 and upper_chest.shape[0] >= 2 and upper_chest.shape[1] >= 2:
        u_lab = cv2.cvtColor(upper_chest, cv2.COLOR_BGR2LAB).astype(np.float32)
        u_l = u_lab[:, :, 0]
        u_chr = np.hypot(u_lab[:, :, 1] - 128.0, u_lab[:, :, 2] - 128.0)
        upper_l_p75 = float(np.percentile(u_l, 75))
        upper_white_frac = float(np.mean((u_l >= 145.0) & (u_chr <= 22.0)))
        p60_l = float(np.percentile(u_l, 60))
        fg_mask = u_l >= p60_l
        fg_lab_arr = (
            np.median(u_lab[fg_mask], axis=0)
            if np.any(fg_mask)
            else np.array([med_l, med_a, med_b])
        )
        fg_lab = (float(fg_lab_arr[0]), float(fg_lab_arr[1]), float(fg_lab_arr[2]))
    else:
        upper_l_p75 = med_l
        upper_white_frac = 1.0 if (med_l >= 145.0 and chroma <= 22.0) else 0.0
        fg_lab = (med_l, med_a, med_b)

    grey = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY).astype(np.float32)
    col_means = grey.mean(axis=0)
    stripe_score = float(np.std(col_means)) if col_means.size >= 4 else 0.0
    gx_mean = float(np.mean(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3))))
    gy_mean = float(np.mean(np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))))
    stripe_ratio = float(gx_mean / (gy_mean + 1e-6))

    thigh = bgr[int(h * 0.58) : int(h * 0.78), int(w * 0.22) : int(w * 0.78)]
    shin = bgr[int(h * 0.78) : int(h * 0.95), int(w * 0.22) : int(w * 0.78)]
    shin_center = bgr[int(h * 0.76) : int(h * 0.92), int(w * 0.34) : int(w * 0.66)]
    thigh_dark = 0.0
    shin_dark = 0.0
    shin_bare_frac = 0.0
    if thigh.size > 0:
        th_v = cv2.cvtColor(thigh, cv2.COLOR_BGR2HSV)[:, :, 2]
        thigh_dark = float(np.mean(th_v < 75))
    if shin.size > 0:
        sh_v = cv2.cvtColor(shin, cv2.COLOR_BGR2HSV)[:, :, 2]
        shin_dark = float(np.mean(sh_v < 85))
    if shin_center.size > 0:
        sc_hsv = cv2.cvtColor(shin_center, cv2.COLOR_BGR2HSV)
        sc_b = shin_center[:, :, 0].astype(np.int16)
        sc_r = shin_center[:, :, 2].astype(np.int16)
        skin_mask = (sc_r - sc_b >= 14) & (sc_hsv[:, :, 1] >= 28) & (sc_hsv[:, :, 2] >= 90)
        sock_mask = (sc_hsv[:, :, 1] <= 40) & (sc_hsv[:, :, 2] >= 155)
        shin_bare_frac = float(np.mean(skin_mask | sock_mask))

    return TorsoPaletteDescriptor(
        lab=(med_l, med_a, med_b),
        chroma=chroma,
        saturation=med_s,
        value=med_v,
        thigh_dark=thigh_dark,
        shin_dark=shin_dark,
        stripe_score=stripe_score,
        upper_l_p75=upper_l_p75,
        upper_white_frac=upper_white_frac,
        fg_lab=fg_lab,
        shin_bare_frac=shin_bare_frac,
        stripe_ratio=stripe_ratio,
    )


def calibrate_team_palettes(
    descriptors: Sequence[TorsoPaletteDescriptor],
    *,
    team_labels: tuple[str, str] = ("TEAM_A", "TEAM_B"),
) -> TeamPaletteModel | None:
    """Discover the two dominant team torso Lab centers unsupervised from any game corpus."""
    non_ref = [
        d
        for d in descriptors
        if not _is_referee_descriptor_like(
            chroma=d.chroma,
            saturation=d.saturation,
            stripe_score=d.stripe_score,
            stripe_ratio=d.stripe_ratio,
            thigh_dark=d.thigh_dark,
            shin_dark=d.shin_dark,
            shin_bare_frac=d.shin_bare_frac,
            l_val=d.lab[0],
            upper_white_frac=d.upper_white_frac,
        )
    ]
    clean_labs = [
        d.lab
        for d in non_ref
        if not (d.upper_l_p75 >= 145.0 and d.upper_white_frac >= 0.25 and d.lab[0] < 125.0)
    ]
    player_labs = clean_labs if len(clean_labs) >= 12 else [d.lab for d in non_ref]
    if len(player_labs) < 2:
        return None
    pts = np.asarray(player_labs, dtype=np.float32)
    # Deterministic farthest-pair initialization invariant to input ordering.
    unique_pts = np.unique(np.round(pts, 2), axis=0)
    if len(unique_pts) < 2:
        return None
    seed_a = min(
        unique_pts.tolist(), key=lambda p: (round(p[0], 3), round(p[1], 3), round(p[2], 3))
    )
    va = np.asarray(seed_a, dtype=np.float32)
    dists_a = np.sum((unique_pts - va) ** 2, axis=1)
    idx_b = int(np.argmax(dists_a))
    vb = unique_pts[idx_b]
    c0, c1 = va.copy(), vb.copy()
    for _ in range(12):
        d0 = np.sum((pts - c0) ** 2, axis=1)
        d1 = np.sum((pts - c1) ** 2, axis=1)
        m0 = d0 <= d1
        m1 = ~m0
        if not np.any(m0) or not np.any(m1):
            break
        nc0 = pts[m0].mean(axis=0)
        nc1 = pts[m1].mean(axis=0)
        if float(np.linalg.norm(nc0 - c0)) < 1e-3 and float(np.linalg.norm(nc1 - c1)) < 1e-3:
            c0, c1 = nc0, nc1
            break
        c0, c1 = nc0, nc1

    if tuple(c0.tolist()) > tuple(c1.tolist()):
        c0, c1 = c1, c0
    inter = float(np.linalg.norm(c0 - c1))
    if inter < 18.0:
        return None
    return TeamPaletteModel(
        labels=team_labels,
        centers_lab=(
            (float(c0[0]), float(c0[1]), float(c0[2])),
            (float(c1[0]), float(c1[1]), float(c1[2])),
        ),
        inter_team_distance=inter,
    )


def classify_corpus_roles_and_teams_from_descriptors(
    descriptors_by_segment: dict[str, list[TorsoPaletteDescriptor]],
    *,
    team_labels: tuple[str, str] = ("TEAM_A", "TEAM_B"),
) -> dict[str, SemanticTrackletPrediction]:
    """Classify match-level roles and teams from pre-extracted torso palette descriptors."""
    all_descs: list[TorsoPaletteDescriptor] = [
        d for sid in sorted(descriptors_by_segment) for d in descriptors_by_segment[sid]
    ]
    palette = calibrate_team_palettes(all_descs, team_labels=team_labels)
    if palette is not None:
        ca = np.asarray(palette.centers_lab[0], dtype=np.float32)
        cb = np.asarray(palette.centers_lab[1], dtype=np.float32)
        has_luma_split = abs(float(ca[0]) - float(cb[0])) >= 35.0
        bright_idx = 0 if ca[0] > cb[0] else 1
    else:
        ca = cb = None
        has_luma_split = False
        bright_idx = 0

    out: dict[str, SemanticTrackletPrediction] = {}
    for sid in sorted(descriptors_by_segment):
        descs = descriptors_by_segment[sid]
        if not descs or palette is None or ca is None or cb is None:
            out[sid] = SemanticTrackletPrediction(
                "unknown_role", "unknown", 0.0, 0.0, {"reason": "no_valid_torso_or_palette"}
            )
            continue

        med_lab = np.median(np.asarray([d.lab for d in descs], dtype=np.float32), axis=0)
        med_chroma = float(np.median([d.chroma for d in descs]))
        med_sat = float(np.median([d.saturation for d in descs]))
        med_thigh_dark = float(np.median([d.thigh_dark for d in descs]))
        med_shin_dark = float(np.median([d.shin_dark for d in descs]))
        med_shin_bare = float(np.median([d.shin_bare_frac for d in descs]))
        med_stripe = float(np.median([d.stripe_score for d in descs]))
        med_stripe_ratio = float(np.median([d.stripe_ratio for d in descs]))
        med_upper_p75_l = float(np.median([d.upper_l_p75 for d in descs]))
        med_upper_white = float(np.median([d.upper_white_frac for d in descs]))

        da = float(np.linalg.norm(med_lab - ca))
        db = float(np.linalg.norm(med_lab - cb))
        nearest_dist = min(da, db)
        margin = abs(da - db)

        if _is_referee_descriptor_like(
            chroma=med_chroma,
            saturation=med_sat,
            stripe_score=med_stripe,
            stripe_ratio=med_stripe_ratio,
            thigh_dark=med_thigh_dark,
            shin_dark=med_shin_dark,
            shin_bare_frac=med_shin_bare,
            l_val=float(med_lab[0]),
            upper_white_frac=med_upper_white,
        ):
            out[sid] = SemanticTrackletPrediction(
                "referee",
                "unknown",
                0.85,
                0.0,
                {
                    "adaptive_palette": True,
                    "nearest_team_dist": round(nearest_dist, 2),
                    "med_chroma": round(med_chroma, 2),
                    "med_sat": round(med_sat, 2),
                },
            )
            continue

        # Anti-shadow/occlusion guard for bright/white jerseys pulled dark by shadow or opponent overlap.
        raw_winner_idx = 0 if da < db else 1
        if (
            has_luma_split
            and raw_winner_idx != bright_idx
            and med_upper_p75_l >= 145.0
            and med_upper_white >= 0.25
        ):
            fg_labs = [d.fg_lab for d in descs if d.fg_lab is not None]
            if fg_labs:
                fg_med = np.median(np.asarray(fg_labs, dtype=np.float32), axis=0)
                fg_da = float(np.linalg.norm(fg_med - ca))
                fg_db = float(np.linalg.norm(fg_med - cb))
                fg_bright_d = fg_da if bright_idx == 0 else fg_db
                fg_dark_d = fg_db if bright_idx == 0 else fg_da
                if fg_bright_d + 6.0 < fg_dark_d:
                    if med_upper_white >= 0.35 and fg_bright_d <= 34.0:
                        fg_margin = fg_dark_d - fg_bright_d
                        out[sid] = SemanticTrackletPrediction(
                            "player",
                            palette.labels[bright_idx],
                            0.85,
                            min(0.85, 0.55 + fg_margin / 80.0),
                            {
                                "adaptive_palette": True,
                                "shadow_recovered": True,
                                "fg_bright_d": round(fg_bright_d, 2),
                                "fg_dark_d": round(fg_dark_d, 2),
                            },
                        )
                    else:
                        out[sid] = SemanticTrackletPrediction(
                            "player",
                            "unknown",
                            0.85,
                            0.0,
                            {
                                "adaptive_palette": True,
                                "reason": "shadowed_or_occluded_bright_torso",
                                "da": round(da, 2),
                                "db": round(db, 2),
                            },
                        )
                    continue

        team = "unknown"
        tconf = 0.0
        if nearest_dist <= 38.0 and margin >= 6.0:
            team = palette.labels[raw_winner_idx]
            tconf = min(0.99, 0.55 + margin / 60.0)
        out[sid] = SemanticTrackletPrediction(
            "player",
            team,
            0.85,
            tconf,
            {
                "adaptive_palette": True,
                "da": round(da, 2),
                "db": round(db, 2),
                "margin": round(margin, 2),
            },
        )
    return out


def classify_corpus_roles_and_teams(
    crops_by_segment: dict[str, list[np.ndarray]],
    *,
    bboxes_by_segment: dict[str, list[Sequence[float]]] | None = None,
    frame_heights_by_segment: dict[str, list[int]] | None = None,
    team_labels: tuple[str, str] = ("TEAM_A", "TEAM_B"),
) -> dict[str, SemanticTrackletPrediction]:
    """Unsupervised match-level role and team classifier adaptable to arbitrary jersey colors."""
    seg_descs: dict[str, list[TorsoPaletteDescriptor]] = {}
    for sid in sorted(crops_by_segment):
        crops = crops_by_segment[sid]
        bbs = bboxes_by_segment.get(sid) if bboxes_by_segment else None
        fhs = frame_heights_by_segment.get(sid) if frame_heights_by_segment else None
        descs: list[TorsoPaletteDescriptor] = []
        for idx, crop in enumerate(crops):
            bb = bbs[idx] if (bbs is not None and idx < len(bbs)) else None
            fh = fhs[idx] if (fhs is not None and idx < len(fhs)) else None
            d = extract_torso_descriptor(crop, bbox_xyxy=bb, frame_height=fh)
            if d is not None:
                descs.append(d)
        seg_descs[sid] = descs
    return classify_corpus_roles_and_teams_from_descriptors(seg_descs, team_labels=team_labels)
