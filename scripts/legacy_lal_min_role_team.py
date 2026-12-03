"""Legacy club-specific team classifier kept for historical evaluators.

``classify_team_from_crop`` fixes two NBA club palettes (gold/purple versus
navy/white/charcoal) and returns club abbreviations. It is **not** used by the
production pipeline: match admission learns relative ``TEAM_A`` / ``TEAM_B``
prototypes per game in :mod:`app.features.jersey_team` and never assumes a club
palette. Only historical scripts and their regression tests may import this
module; ``tests/test_no_club_literals.py`` keeps these literals out of ``app/``.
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
from app.features.role_team import (
    SemanticTrackletPrediction,
    _green_accent_ratio,
    _is_blue_court_floor,
    classify_role_from_crop,
    strip_scoreboard_overlay,
)

__all__ = [
    "TeamColorPrediction",
    "classify_role_and_team_from_crops",
    "classify_team_from_crop",
    "extract_segment_role_and_team",
]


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
class TeamColorPrediction:
    """Predicted team assignment based on torso color clustering."""

    team: str  # "LAL", "MIN", "unknown"
    confidence: float
    details: dict[str, Any]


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
