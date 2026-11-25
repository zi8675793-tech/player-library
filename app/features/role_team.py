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
    "classify_role_and_team_from_crops",
    "classify_role_from_crop",
    "classify_team_from_crop",
    "extract_segment_role_and_team",
]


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


def classify_role_from_crop(img: np.ndarray) -> PersonRolePrediction:
    """Classify a single body crop as referee, player, or unknown_role."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "invalid_image"})

    h, w = img.shape[:2]
    if h < 15 or w < 8:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "image_too_small"})

    # Extract torso: [15%..50% height, 20%..80% width]
    # Extract lower body: [55%..95% height, 20%..80% width]
    torso = img[int(h * 0.15) : int(h * 0.50), int(w * 0.20) : int(w * 0.80)]
    lower = img[int(h * 0.55) : int(h * 0.95), int(w * 0.20) : int(w * 0.80)]

    if torso.size == 0 or lower.size == 0:
        return PersonRolePrediction("unknown_role", 0.0, {"reason": "empty_region"})

    # Degenerate low contrast / flat crop rejection guard
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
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
    is_referee = False
    if dark_pants_ratio >= 0.25 or l_v < 85:
        if t_s < 88 and (stripe_ratio >= 0.95 or col_std >= 12.0 or gx_mean >= 35.0):
            is_referee = True
        elif stripe_ratio >= 1.05 and col_std >= 14.0 and t_s < 95:
            is_referee = True

    if is_referee:
        conf = float(
            np.clip(0.60 + 0.25 * dark_pants_ratio + 0.15 * min(1.0, stripe_ratio / 1.5), 0.0, 1.0)
        )
        return PersonRolePrediction("referee", conf, details)

    # Player signatures:
    # Colored jersey (t_s >= 80) or shorts with bare legs / lower dark_pants_ratio
    if t_s >= 80 or dark_pants_ratio < 0.25 or l_v > 130:
        conf = float(np.clip(0.60 + 0.40 * (t_s / 255.0), 0.0, 1.0))
        return PersonRolePrediction("player", conf, details)

    # Moderate/ambiguous regions
    return PersonRolePrediction("unknown_role", 0.0, details)


def classify_team_from_crop(img: np.ndarray, *, is_referee: bool = False) -> TeamColorPrediction:
    """Classify torso jersey color into Lakers (LAL), Timberwolves (MIN), or unknown."""
    if is_referee:
        return TeamColorPrediction("unknown", 0.0, {"reason": "referee_no_team"})

    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return TeamColorPrediction("unknown", 0.0, {"reason": "invalid_image"})

    h, w = img.shape[:2]
    if h < 15 or w < 8:
        return TeamColorPrediction("unknown", 0.0, {"reason": "image_too_small"})

    # Degenerate low contrast / flat crop rejection guard
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray_full)) < 4.0 or (int(gray_full.max()) - int(gray_full.min())) < 12:
        return TeamColorPrediction("unknown", 0.0, {"reason": "degenerate_low_contrast"})

    # Sample central torso regions:
    # Mid-torso: [0.18*h : 0.60*h, 0.20*w : 0.80*w]
    # Lower-torso: [0.40*h : 0.78*h, 0.20*w : 0.80*w]
    t_mid = img[int(h * 0.18) : int(h * 0.60), int(w * 0.20) : int(w * 0.80)]
    t_low = img[int(h * 0.40) : int(h * 0.78), int(w * 0.20) : int(w * 0.80)]
    if t_mid.size == 0:
        return TeamColorPrediction("unknown", 0.0, {"reason": "empty_torso"})

    def calc_fractions(patch: np.ndarray) -> tuple[float, float, float, float]:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # Lakers palette:
        # Gold/Yellow: H in [18, 48], S >= 115 (distinguishes from wood court S in [50..95]), V >= 90
        # Purple: H in [125, 165], S >= 45, V >= 45
        gold = (H >= 18) & (H <= 48) & (S >= 115) & (V >= 90)
        purple = (H >= 125) & (H <= 165) & (S >= 45) & (V >= 45)
        lal = gold | purple

        # Timberwolves palette:
        # Navy/Dark Blue: H in [80, 145], S >= 15, V in [15, 130]
        # Deep dark jersey in low saturation / shadow: V in [15, 75], S <= 120, excluding warm floor/skin tones (R > B + 3, H < 65)
        # White: S <= 55, V >= 125
        b_c, r_c = patch[:, :, 0], patch[:, :, 2]
        is_warm_tone = (r_c > b_c + 3) & (H < 65)
        navy_blue = (H >= 80) & (H <= 145) & (S >= 15) & (V <= 130) & (V >= 15)
        dark_jersey = (V >= 15) & (V <= 75) & (S <= 120) & ~is_warm_tone
        white = (S <= 35) & (V >= 140) & ~is_warm_tone
        timber = navy_blue | dark_jersey | white
        return float(np.mean(lal)), float(np.mean(timber)), float(np.mean(S)), float(np.mean(V))

    lal_m, min_m, s_m, v_m = calc_fractions(t_mid)
    lal_l, min_l, s_l, v_l = calc_fractions(t_low)

    details = {
        "torso_s": s_m,
        "torso_v": v_m,
        "lal_fraction": lal_m,
        "min_fraction": min_m,
        "lal_fraction_low": lal_l,
        "min_fraction_low": min_l,
    }

    # Lighting anomaly guard
    if v_m < 20 or v_m > 250:
        return TeamColorPrediction(
            "unknown", 0.0, {**details, "reason": "lighting_anomaly", "t_v": v_m}
        )

    # Multi-subject / upper occlusion guard (e.g. Clip 12 T7 F614: yellow top contamination, navy bottom subject)
    if lal_m >= 0.20 and min_l >= 0.20 and min_l > lal_l:
        conf = float(np.clip(min_l * 1.5, 0.5, 1.0))
        return TeamColorPrediction("MIN", conf, details)
    if min_m >= 0.20 and lal_l >= 0.20 and lal_l > min_l:
        conf = float(np.clip(lal_l * 1.5, 0.5, 1.0))
        return TeamColorPrediction("LAL", conf, details)

    # Contested patch guard: both high in the same patch
    if lal_m >= 0.20 and min_m >= 0.20:
        if lal_m > min_m + 0.15:
            conf = float(np.clip(lal_m, 0.5, 1.0))
            return TeamColorPrediction("LAL", conf, details)
        elif min_m > lal_m + 0.15:
            conf = float(np.clip(min_m, 0.5, 1.0))
            return TeamColorPrediction("MIN", conf, details)
        return TeamColorPrediction("unknown", 0.0, {**details, "reason": "contested_colors"})

    # Standard dominance criteria
    if lal_m >= 0.24 and lal_m > min_m + 0.08 and s_m >= 80:
        conf = float(np.clip(lal_m * 1.5, 0.5, 1.0))
        return TeamColorPrediction("LAL", conf, details)

    if min_m >= 0.18 and min_m > lal_m + 0.08 and lal_m < 0.15:
        conf = float(np.clip(min_m * 1.5, 0.5, 1.0))
        return TeamColorPrediction("MIN", conf, details)

    if min_l >= 0.25 and min_l > lal_l + 0.10 and lal_m < 0.15:
        conf = float(np.clip(min_l * 1.5, 0.5, 1.0))
        return TeamColorPrediction("MIN", conf, details)

    return TeamColorPrediction("unknown", 0.0, details)


def classify_role_and_team_from_crops(
    crops: Sequence[np.ndarray | tuple[int, np.ndarray, float]],
) -> SemanticTrackletPrediction:
    """Aggregate multi-frame crop observations to predict segment role and team."""
    raw_images: list[np.ndarray] = []
    for item in crops:
        if isinstance(item, np.ndarray):
            raw_images.append(item)
        elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], np.ndarray):
            raw_images.append(item[1])

    if not raw_images:
        return SemanticTrackletPrediction(
            "unknown_role", "unknown", 0.0, 0.0, {"reason": "no_crops"}
        )

    role_preds = [classify_role_from_crop(img) for img in raw_images]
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

    team_preds = [classify_team_from_crop(img, is_referee=False) for img in raw_images]
    lal_votes = sum(1 for p in team_preds if p.team == "LAL")
    min_votes = sum(1 for p in team_preds if p.team == "MIN")

    if lal_votes >= min_votes + 1 and lal_votes / total >= 0.45:
        team = "LAL"
        team_conf = float(lal_votes / total)
    elif min_votes >= lal_votes + 1 and min_votes / total >= 0.45:
        team = "MIN"
        team_conf = float(min_votes / total)
    else:
        team = "unknown"
        team_conf = 0.0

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
    for obs in segment.observations:
        if obs.crop_path:
            p = track_root / obs.crop_path
            if p.is_file():
                img = cv2.imread(str(p))
                if img is not None:
                    crops.append(img)

    return classify_role_and_team_from_crops(crops)
