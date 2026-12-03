"""Multi-modal semantic feature extraction: Referee vs Player and team palettes.

This module extracts segment-level and crop-level role features (referee vs
player) and learns team colours unsupervised from the match corpus itself
(``calibrate_team_palettes``); it carries no club-specific palette. Tracks with
severe occlusion, lighting anomalies, or low confidence are conservatively
classified as 'unknown_role' or 'unknown' to prevent false exclusions while
avoiding proactive absorption.

The historical club-fixed crop classifier (``classify_team_from_crop`` and its
segment aggregator) now lives in ``scripts/legacy_lal_min_role_team.py`` and is
kept only for historical evaluators; production never imports it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

__all__ = [
    "PersonRolePrediction",
    "SemanticTrackletPrediction",
    "TeamPaletteModel",
    "TorsoPaletteDescriptor",
    "calibrate_team_palettes",
    "classify_corpus_roles_and_teams",
    "classify_role_from_crop",
    "detect_scoreboard_top_row",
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


@dataclass(frozen=True)
class PersonRolePrediction:
    """Predicted role for a person crop or trajectory."""

    role: str  # "player", "referee", "unknown_role"
    confidence: float
    details: dict[str, Any]


@dataclass(frozen=True)
class SemanticTrackletPrediction:
    """Unified semantic prediction (role + team) for a tracklet segment."""

    role: str  # "player", "referee", "unknown_role"
    team: str  # "TEAM_A", "TEAM_B", "unknown"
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
