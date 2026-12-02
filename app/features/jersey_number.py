"""Image-only jersey OCR and conservative confidence-weighted track voting.

EasyOCR is optional and loaded on the first usable image, never on import.
Install real backends with ``uv pip install easyocr torch torchvision``.
Models must already be cached unless ``allow_download=True`` is explicit.
Tests may inject an EasyOCR-compatible reader without installing model packages.

The frozen prediction below reproduces docs/data-contracts.md exactly; that
new contract does not yet have a definition under app/contracts/.
"""

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from app.features.models.parseq import (
    BASKETBALL_DIGIT_CHARSET,
    DigitTokenizer,
    PARSeq,
    build_parseq,
)
from app.features.stitch import bbox_iou

_PARSEQ_DEFAULT_MODEL_FILENAME = "parseq_basketball_digits.pt"
_PARSEQ_INPUT_SIZE = (32, 128)


@dataclass(frozen=True)
class JerseyNumberPrediction:
    number: int | None
    confidence: float
    legible: bool
    votes: dict[int, float]
    raw_text: str | None = None


@dataclass(frozen=True)
class JerseyDigitEvidence:
    """Optional raw OCR sidecar; never changes the frozen prediction contract.

    Digit confidences must come from individually decoded digit tokens. An empty
    tuple means the backend cannot expose them, not that all digits are certain.
    ``raw_score`` includes EOS and is intentionally separate from P(correct).
    """

    raw_text: str
    raw_score: float
    digit_confidences: tuple[float, ...] = ()


def digit_confidences_from_tokens(
    tokens: Sequence[str], probabilities: Sequence[float], text: str
) -> tuple[float, ...]:
    """Keep genuine per-digit probabilities; do not split a multi-digit token."""
    if len(tokens) != len(probabilities):
        return ()
    parts = [
        (token.strip(), float(p))
        for token, p in zip(tokens, probabilities, strict=True)
        if token.strip()
    ]
    if "".join(token for token, _ in parts) != text or any(
        len(token) != 1 or token not in "0123456789" or not math.isfinite(p) or not 0 <= p <= 1
        for token, p in parts
    ):
        return ()
    return tuple(p for _, p in parts)


class OCRReader(Protocol):
    def readtext(self, image: np.ndarray, **kwargs: object) -> list: ...


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Accept RGB pixel values only; never silently reinterpret BGR or floats 0..1."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) == 0:
        raise ValueError("Expected a nonempty H x W x 3 RGB image")
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    if array.dtype.kind not in "uif" or not np.isfinite(array).all():
        raise ValueError("RGB image must contain finite numeric pixels")
    if array.min() < 0 or array.max() > 255:
        raise ValueError("RGB pixels must be in [0, 255]")
    if array.dtype.kind == "f" and array.max() <= 1:
        raise ValueError("Use RGB pixels in [0, 255], not a normalized tensor")
    return np.ascontiguousarray(array, dtype=np.uint8)


def _torso(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    # Exclude the head, shorts and crop edges, which often contain other people.
    return image[int(height * 0.16) : int(height * 0.62), int(width * 0.15) : int(width * 0.85)]


def assess_image_quality(image: np.ndarray) -> float:
    """A torso sharpness/exposure gate, not a learned pose/occlusion classifier.

    A zero score rejects severe blur, under/overexposure and undersized crops.
    Passing this gate does not establish that a jersey number is visible.
    """
    rgb = validate_rgb_image(image)
    if rgb.shape[0] < 24 or rgb.shape[1] < 16:
        return 0.0
    roi = _torso(rgb).astype(np.float32)
    gray = roi @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if min(gray.shape) < 8:
        return 0.0
    brightness = float(gray.mean())
    clipped = float(np.mean((gray < 15) | (gray > 245)))
    if not 35 <= brightness <= 235 or clipped > 0.65:
        return 0.0
    laplacian = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    )
    sharpness = float(laplacian.var())
    if sharpness < 30:
        return 0.0
    exposure = min(1.0, brightness / 85, (255 - brightness) / 50) * (1 - clipped)
    return float(np.clip(sharpness / (sharpness + 100) * exposure, 0, 1))


def needs_ocr_recheck(
    prediction: JerseyNumberPrediction,
    *,
    min_support_frames: int = 2,
    min_track_confidence: float = 0.85,
    min_vote_margin: float = 0.15,
) -> bool:
    """Return True when a track OCR summary warrants extra unsampled frame checks.

    Triggers on isolated single-digit votes (e.g. '0' alone, which often stems from
    occluding the leading digit of '10'/'20'/'30') or borderline track votes near
    confirmation thresholds when more frames may uncover a complete read.
    """
    if not prediction.votes:
        return False

    single_digits = [n for n in prediction.votes if 0 <= n <= 9]
    two_digits = [n for n in prediction.votes if n >= 10]
    if single_digits and (
        not two_digits or prediction.number is None or (0 <= prediction.number <= 9)
    ):
        return True

    if prediction.number is None:
        return True

    best = prediction.number
    if prediction.confidence < min(1.0, min_track_confidence + 0.05):
        return True
    if prediction.votes.get(best, 0.0) < min_support_frames + 0.5:
        return True

    for num, vote_sum in prediction.votes.items():
        if (
            num != best
            and vote_sum >= 0.8
            and prediction.confidence - vote_sum < min_vote_margin + 0.10
        ):
            return True
    return False


def select_ocr_recheck_candidates(
    candidates: Sequence[tuple[float, int, np.ndarray, Sequence[float], int]],
    selected_frame_indices: Iterable[int],
    *,
    same_frame_boxes: Mapping[int, Sequence[tuple[int, Sequence[float]]]] | None = None,
    track_id: int | None = None,
    max_extra: int = 6,
    min_frame_spacing: int = 2,
    max_overlap_iou: float = 0.20,
) -> list[tuple[float, int, np.ndarray, Sequence[float], int]]:
    """Pick high-quality, non-overlapping, temporally spaced unsampled frames for OCR."""
    if max_extra <= 0:
        return []
    chosen_frames = set(selected_frame_indices)
    pool: list[tuple[float, int, np.ndarray, Sequence[float], int]] = []
    for item in candidates:
        quality, f_idx, _bgr, bbox, _bucket = item
        if f_idx in chosen_frames or quality <= 0:
            continue
        if same_frame_boxes is not None and track_id is not None:
            overlaps = any(
                oid != track_id and bbox_iou(bbox, obbox) > max_overlap_iou
                for oid, obbox in same_frame_boxes.get(f_idx, ())
            )
            if overlaps:
                continue
        pool.append(item)

    pool.sort(key=lambda item: (-item[0], item[1]))
    picked: list[tuple[float, int, np.ndarray, Sequence[float], int]] = []
    for item in pool:
        f_idx = item[1]
        if any(abs(f_idx - existing) < min_frame_spacing for existing in chosen_frames):
            continue
        picked.append(item)
        chosen_frames.add(f_idx)
        if len(picked) >= max_extra:
            break
    return picked


class JerseyNumberExtractor:
    """Recognize only complete 1–2 digit tokens inside a person crop's torso.

    Each crop supplies at most one vote. Track confidence is the average detection
    confidence across supporting keyframes of the winning number (divided by its
    support frame count, avoiding artificial dilution across back-view or unnumbered
    frames). Temporal confirmation enforces multi-frame support (>= min_support_frames),
    high average confidence (>= min_track_confidence), and a safety margin over the
    runner candidate (confidence - runner >= min_vote_margin).
    Callers must supply distinct frames of one track in temporal order; the
    DualStreamExtractor enforces frame and file uniqueness at its input boundary.
    """

    def __init__(
        self,
        reader: OCRReader | None = None,
        *,
        min_ocr_confidence: float = 0.6,
        min_track_confidence: float = 0.85,
        min_support_frames: int = 2,
        min_vote_margin: float = 0.15,
        vote_mass_dominance: bool = False,
        allow_download: bool = False,
    ) -> None:
        for name, value in (
            ("min_ocr_confidence", min_ocr_confidence),
            ("min_track_confidence", min_track_confidence),
            ("min_vote_margin", min_vote_margin),
        ):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1]")
        if type(min_support_frames) is not int or min_support_frames < 2:
            raise ValueError("min_support_frames must be an integer >= 2")
        self.reader = reader
        self.min_ocr_confidence = min_ocr_confidence
        self.min_track_confidence = min_track_confidence
        self.min_support_frames = min_support_frames
        self.min_vote_margin = min_vote_margin
        self.vote_mass_dominance = bool(vote_mass_dominance)
        self.allow_download = allow_download

    def _get_reader(self) -> OCRReader:
        if self.reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError(
                    "EasyOCR is required: uv pip install easyocr torch torchvision; "
                    "or inject an OCR reader"
                ) from exc
            try:
                self.reader = easyocr.Reader(
                    ["en"], gpu=False, download_enabled=self.allow_download, verbose=False
                )
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(
                    "Cannot initialize EasyOCR: cache its weights first, or explicitly "
                    "set allow_download=True on the first run"
                ) from exc
        return self.reader

    def extract(
        self,
        image: np.ndarray,
        *,
        bbox_xyxy: Sequence[float] | None = None,
        frame_height: int | None = None,
    ) -> JerseyNumberPrediction:
        """Return a frame prediction; temporal confirmation happens in extract_track."""
        rgb = validate_rgb_image(image)
        if assess_image_quality(rgb) == 0:
            return JerseyNumberPrediction(None, 0.0, False, {})
        from app.features.role_team import detect_scoreboard_top_row

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hud_top = detect_scoreboard_top_row(bgr, bbox_xyxy=bbox_xyxy, frame_height=frame_height)
        if hud_top is not None and (
            hud_top < int(rgb.shape[0] * 0.48) or hud_top <= int(rgb.shape[0] * 0.16) + 8
        ):
            return JerseyNumberPrediction(None, 0.0, False, {})
        roi_base = _torso(rgb)
        if hud_top is not None:
            y_t1 = int(rgb.shape[0] * 0.16)
            cut_rel = hud_top - y_t1
            if 0 < cut_rel < roi_base.shape[0]:
                roi_base = roi_base.copy()
                fill = np.median(roi_base[:cut_rel], axis=(0, 1)).astype(np.uint8)
                roi_base[cut_rel:, :] = fill
        scale = max(1, min(4, math.ceil(160 / roi_base.shape[0])))
        roi = roi_base
        if scale > 1:
            roi = np.asarray(
                Image.fromarray(roi).resize(
                    (roi.shape[1] * scale, roi.shape[0] * scale), Image.Resampling.BICUBIC
                )
            )
        try:
            results = self._get_reader().readtext(
                roi, detail=1, allowlist="0123456789", paragraph=False
            )
        except (cv2.error, OverflowError, ZeroDivisionError, ValueError):
            results = []
        candidates: dict[int, tuple[float, str]] = {}
        for result in results:
            if not isinstance(result, (tuple, list)) or len(result) != 3:
                continue
            box, text, score = result
            if not isinstance(text, str) or re.fullmatch(r"[0-9]{1,2}", text.strip()) is None:
                continue
            try:
                confidence = float(score)
                polygon = np.asarray(box, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(confidence)
                or not self.min_ocr_confidence <= confidence <= 1
                or polygon.shape != (4, 2)
                or not np.isfinite(polygon).all()
            ):
                continue
            x1, y1 = polygon.min(axis=0)
            x2, y2 = polygon.max(axis=0)
            roi_h, roi_w = roi.shape[:2]
            if not (0 <= x1 < x2 <= roi_w and 0 <= y1 < y2 <= roi_h):
                continue
            token = text.strip()
            # Suppress border-clipped 1-digit tokens or top-collar artifacts (e.g. '15'->'5', '27'->'2').
            if len(token) == 1 and (x1 <= 0.03 * roi_w or x2 >= 0.97 * roi_w or y2 <= 0.22 * roi_h):
                continue
            number = int(token)
            if number not in candidates or confidence > candidates[number][0]:
                candidates[number] = confidence, text
        if not candidates and hud_top is None:
            # Color-agnostic perceptual Lab outline/hollow-stroke fallback for jerseys whose inner stroke
            # or double-border differs from the surrounding torso uniform (green-on-navy, red-on-black, etc.).
            rh, rw = roi_base.shape[:2]
            cp = roi_base[int(rh * 0.18) : int(rh * 0.85), int(rw * 0.20) : int(rw * 0.80)]
            if cp.size > 0 and cp.shape[0] >= 10 and cp.shape[1] >= 8:
                lab = cv2.cvtColor(cp, cv2.COLOR_RGB2LAB).astype(np.float32)
                med_lab = np.median(lab, axis=(0, 1))
                delta_lab = np.sqrt(np.sum((lab - med_lab) ** 2, axis=2))
                fg_frac = float(np.mean(delta_lab >= 18.0))
                if 0.025 <= fg_frac <= 0.38:
                    hi = max(float(np.percentile(delta_lab, 99.0)), 22.0)
                    stroke = np.clip(delta_lab / hi * 255.0, 0, 255).astype(np.uint8)
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    closed = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE, kernel)
                    inv = 255 - closed
                    g_scale = max(3, scale)
                    invs = cv2.resize(
                        inv,
                        (cp.shape[1] * g_scale, cp.shape[0] * g_scale),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    invp = cv2.copyMakeBorder(invs, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                    try:
                        g_res = self._get_reader().readtext(
                            np.stack([invp] * 3, -1),
                            detail=1,
                            allowlist="0123456789",
                            paragraph=False,
                            text_threshold=0.24,
                            low_text=0.12,
                            contrast_ths=0.05,
                        )
                    except (cv2.error, OverflowError, ZeroDivisionError, ValueError):
                        g_res = []
                    invp_h, invp_w = invp.shape[:2]
                    for item in g_res:
                        if not isinstance(item, (tuple, list)) or len(item) != 3:
                            continue
                        gbox, gtext, gscore = item
                        if (
                            not isinstance(gtext, str)
                            or re.fullmatch(r"[0-9]{1,2}", gtext.strip()) is None
                        ):
                            continue
                        try:
                            gconf = float(gscore)
                            gpoly = np.asarray(gbox, dtype=np.float64)
                        except (TypeError, ValueError):
                            continue
                        if (
                            not math.isfinite(gconf)
                            or gpoly.shape != (4, 2)
                            or not np.isfinite(gpoly).all()
                        ):
                            continue
                        gx1, gy1 = gpoly.min(axis=0)
                        gx2, gy2 = gpoly.max(axis=0)
                        if not (0 <= gx1 < gx2 <= invp_w and 0 <= gy1 < gy2 <= invp_h):
                            continue
                        gtoken = gtext.strip()
                        gnum = int(gtoken)
                        min_req_conf = 0.65 if gnum == 0 else 0.78
                        centered_ok = gnum == 0 or (
                            gx1 >= 0.08 * invp_w
                            and gx2 <= 0.92 * invp_w
                            and (gy2 - gy1) >= 0.22 * invp_h
                        )
                        if centered_ok and min_req_conf <= gconf <= 1.0:
                            if gnum not in candidates or gconf > candidates[gnum][0]:
                                candidates[gnum] = gconf, gtext
        if not candidates:
            return JerseyNumberPrediction(None, 0.0, False, {})
        ranked = sorted(candidates, key=lambda number: (-candidates[number][0], number))
        best = ranked[0]
        confidence, text = candidates[best]
        if len(ranked) > 1 and confidence - candidates[ranked[1]][0] < self.min_vote_margin:
            return JerseyNumberPrediction(None, 0.0, True, {}, text)
        return JerseyNumberPrediction(best, confidence, True, {best: confidence}, text)

    def needs_recheck(self, prediction: JerseyNumberPrediction) -> bool:
        """Whether initial sampled OCR votes warrant checking unsampled frames."""
        return needs_ocr_recheck(
            prediction,
            min_support_frames=self.min_support_frames,
            min_track_confidence=self.min_track_confidence,
            min_vote_margin=self.min_vote_margin,
        )

    def extract_track(self, images: Iterable[np.ndarray]) -> JerseyNumberPrediction:
        frame_predictions: list[JerseyNumberPrediction] = []
        for image in images:
            rgb = validate_rgb_image(image)
            if assess_image_quality(rgb) == 0:
                continue
            frame_predictions.append(self.extract(rgb))
        return _aggregate_track_predictions(
            frame_predictions,
            min_support_frames=self.min_support_frames,
            min_track_confidence=self.min_track_confidence,
            min_vote_margin=self.min_vote_margin,
            vote_mass_dominance=self.vote_mass_dominance,
        )


def _aggregate_track_predictions(
    frame_predictions: Sequence[JerseyNumberPrediction],
    *,
    min_support_frames: int,
    min_track_confidence: float,
    min_vote_margin: float,
    vote_mass_dominance: bool = False,
) -> JerseyNumberPrediction:
    votes: dict[int, float] = {}
    supports: dict[int, int] = {}
    raw: dict[int, tuple[float, str | None]] = {}
    legible = False
    for prediction in frame_predictions:
        legible |= prediction.legible
        if prediction.number is None:
            continue
        number = prediction.number
        votes[number] = votes.get(number, 0.0) + prediction.confidence
        supports[number] = supports.get(number, 0) + 1
        if number not in raw or prediction.confidence > raw[number][0]:
            raw[number] = prediction.confidence, prediction.raw_text
    if not votes:
        return JerseyNumberPrediction(None, 0.0, legible, {})
    ranked = sorted(votes, key=lambda number: (-votes[number], number))
    best = ranked[0]
    if 0 <= best <= 9:
        min_super_sup = 2 if best == 0 else max(3, min_support_frames)
        min_super_conf = 0.68 if best == 0 else min_track_confidence
        min_super_frac = 0.45 if best == 0 else 0.55
        two_digit_sups = [
            num
            for num in ranked[1:]
            if num >= 10
            and str(best) in str(num)
            and supports[num] >= min_super_sup
            and (votes[num] / supports[num]) >= min_super_conf
            and votes[num] >= min_super_frac * votes[best]
        ]
        if two_digit_sups:
            best = two_digit_sups[0]
    confidence = votes[best] / supports[best]
    competing = [
        num
        for num in ranked
        if num != best
        and supports[num] >= min_support_frames
        and not (
            best >= 10
            and 0 <= num <= 9
            and str(num) in str(best)
            and (
                (supports[best] >= supports[num] + 1 and votes[best] >= 1.5 * votes[num])
                or (
                    supports[best] >= max(3, min_support_frames)
                    and votes[best] >= 0.55 * votes[num]
                    and confidence >= min_track_confidence
                )
            )
        )
    ]
    has_single_frame_conflict = (
        supports[best] == min_support_frames
        and votes[best] < 1.85
        and any(
            num != best
            and not (best >= 10 and 0 <= num <= 9 and str(num) in str(best))
            and votes[num] >= 0.85
            and votes[num] > 0.50 * votes[best]
            for num in ranked
        )
    )
    runner = votes[competing[0]] / supports[competing[0]] if competing else 0.0
    # Opt-in: a track reading the same number on >= 3 frames with >= 2x the vote
    # mass of any competitor is decisive despite a small mean-confidence margin
    # (e.g. 27x6 vs 21x2). Frozen-evidence trials showed it also merges
    # contaminated tracks, so it stays off by default.
    dominant_vote_mass = (
        vote_mass_dominance
        and supports[best] >= max(3, min_support_frames)
        and confidence >= min_track_confidence
        and (not competing or votes[best] >= 2.0 * votes[competing[0]])
    )
    confirmed = (
        (
            supports[best] >= min_support_frames
            and confidence >= min_track_confidence
            and confidence - runner >= min_vote_margin
        )
        or dominant_vote_mass
    ) and not has_single_frame_conflict
    return JerseyNumberPrediction(
        best if confirmed else None, float(confidence), legible, votes, raw[best][1]
    )


def prepare_jersey_torso_roi(
    image: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    frame_height: int | None = None,
) -> np.ndarray | None:
    """Validate image, run quality + HUD gates, and return the masked torso RGB ROI."""
    rgb = validate_rgb_image(image)
    if assess_image_quality(rgb) == 0:
        return None
    from app.features.role_team import detect_scoreboard_top_row

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hud_top = detect_scoreboard_top_row(bgr, bbox_xyxy=bbox_xyxy, frame_height=frame_height)
    if hud_top is not None and (
        hud_top < int(rgb.shape[0] * 0.48) or hud_top <= int(rgb.shape[0] * 0.16) + 8
    ):
        return None
    roi_base = _torso(rgb)
    if hud_top is not None:
        y_t1 = int(rgb.shape[0] * 0.16)
        cut_rel = hud_top - y_t1
        if 0 < cut_rel < roi_base.shape[0]:
            roi_base = roi_base.copy()
            fill = np.median(roi_base[:cut_rel], axis=(0, 1)).astype(np.uint8)
            roi_base[cut_rel:, :] = fill
    return np.ascontiguousarray(roi_base, dtype=np.uint8)


def _is_border_truncated_single_digit(roi_base: np.ndarray, token: str, confidence: float) -> bool:
    """Suppress low/borderline 1-digit reads when strong foreground is clipped at left/right edge."""
    if len(token) != 1 or roi_base.shape[1] < 12:
        return False
    gray = cv2.cvtColor(roi_base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    band = gray[int(h * 0.15) : int(h * 0.85), :]
    if band.size == 0:
        return False
    center_med = float(np.median(band))
    edge_w = max(1, int(round(w * 0.04)))
    left_delta = float(np.mean(np.abs(band[:, :edge_w] - center_med)))
    right_delta = float(np.mean(np.abs(band[:, -edge_w:] - center_med)))
    inner_delta = float(np.mean(np.abs(band[:, edge_w:-edge_w] - center_med))) + 1e-3
    edge_clipped = max(left_delta, right_delta) > max(28.0, 2.2 * inner_delta)
    return edge_clipped and confidence < 0.90


class PARSeqJerseyExtractor(JerseyNumberExtractor):
    """Fine-tuned PARSeq jersey OCR backend with CUDA FP16 batch inference.

    Uses the specialized digit-only tokenizer (``0-9`` + ``[E]`` empty rejection),
    retains the torso quality gate, scoreboard HUD masking, edge-truncation
    suppression, and multi-frame track voting protocol.
    """

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        batch_size: int = 32,
        min_ocr_confidence: float = 0.70,
        min_track_confidence: float = 0.78,
        min_support_frames: int = 2,
        min_vote_margin: float = 0.15,
        vote_mass_dominance: bool = False,
        charset: str = BASKETBALL_DIGIT_CHARSET,
        decode_max_length: int = 4,
        batch_predictor: Callable[[Sequence[np.ndarray]], Sequence[tuple[str, float]]]
        | None = None,
    ) -> None:
        super().__init__(
            reader=None,
            min_ocr_confidence=min_ocr_confidence,
            min_track_confidence=min_track_confidence,
            min_support_frames=min_support_frames,
            min_vote_margin=min_vote_margin,
            vote_mass_dominance=vote_mass_dominance,
            allow_download=False,
        )
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(decode_max_length) is not int or decode_max_length < 2:
            raise ValueError("decode_max_length must be an integer >= 2")
        self._weights_path = Path(weights_path) if weights_path is not None else None
        self._requested_device = device
        self._device = device or "auto"
        self._use_fp16 = bool(use_fp16)
        self._batch_size = batch_size
        self._charset = charset
        self._decode_max_length = decode_max_length
        self._batch_predictor = batch_predictor
        self._model: PARSeq | None = None
        self._tokenizer: DigitTokenizer | None = None

    def _resolve_weights_path(self) -> Path:
        if self._weights_path is not None:
            if not self._weights_path.is_file():
                raise FileNotFoundError(f"PARSeq weights not found: {self._weights_path}")
            return self._weights_path
        candidates = (
            Path(__file__).resolve().parents[2] / "models" / _PARSEQ_DEFAULT_MODEL_FILENAME,
            Path("models") / _PARSEQ_DEFAULT_MODEL_FILENAME,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"PARSeq weights not found at {candidates[0]}")

    def _load_batch_predictor(
        self,
    ) -> Callable[[Sequence[np.ndarray]], Sequence[tuple[str, float]]]:
        if self._batch_predictor is not None:
            return self._batch_predictor

        import torch
        import torchvision.transforms as t_transforms

        if self._requested_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = self._requested_device
            if resolved_device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested for PARSeqJerseyExtractor, but unavailable"
                )
        self._device = resolved_device

        weights_path = self._resolve_weights_path()
        model, tokenizer = build_parseq(weights_path=weights_path, charset=self._charset)
        model.eval().to(resolved_device)
        self._model = model
        self._tokenizer = tokenizer

        preprocess = t_transforms.Compose(
            [
                t_transforms.Resize(_PARSEQ_INPUT_SIZE, t_transforms.InterpolationMode.BICUBIC),
                t_transforms.ToTensor(),
                t_transforms.Normalize(0.5, 0.5),
            ]
        )
        use_autocast = self._use_fp16 and resolved_device.startswith("cuda")

        def predict_batch(rois: Sequence[np.ndarray]) -> list[tuple[str, float]]:
            if not rois:
                return []
            tensors = torch.stack([preprocess(Image.fromarray(roi)) for roi in rois], dim=0).to(
                resolved_device, non_blocking=resolved_device.startswith("cuda")
            )
            autocast_ctx = torch.cuda.amp.autocast(enabled=True) if use_autocast else nullcontext()
            with torch.inference_mode():
                with autocast_ctx:
                    logits = model(
                        tokenizer, tensors, max_length=self._decode_max_length, early_stop=True
                    )
                probs = logits.float().softmax(-1)
                preds, token_probs = tokenizer.decode(probs)
                eos_step0 = probs[:, 0, tokenizer.eos_id].detach().cpu().tolist()
            out: list[tuple[str, float]] = []
            for pred, t_probs, p_eos0 in zip(preds, token_probs, eos_step0, strict=True):
                if not pred or float(p_eos0) >= 0.5:
                    out.append(("", 0.0))
                else:
                    seq_conf = float(t_probs.prod().item())
                    out.append((pred, seq_conf))
            return out

        self._batch_predictor = predict_batch
        return predict_batch

    def _prediction_from_decoded(
        self, roi_base: np.ndarray, raw_text: str, raw_conf: float
    ) -> JerseyNumberPrediction:
        token = raw_text.strip()
        if not token or re.fullmatch(r"[0-9]{1,2}", token) is None:
            return JerseyNumberPrediction(None, 0.0, False, {}, token or None)
        try:
            confidence = float(raw_conf)
        except (TypeError, ValueError):
            return JerseyNumberPrediction(None, 0.0, False, {}, token)
        if not math.isfinite(confidence) or not self.min_ocr_confidence <= confidence <= 1.0:
            return JerseyNumberPrediction(None, 0.0, False, {}, token)
        if _is_border_truncated_single_digit(roi_base, token, confidence):
            return JerseyNumberPrediction(None, 0.0, False, {}, token)
        number = int(token)
        return JerseyNumberPrediction(number, confidence, True, {number: confidence}, token)

    def extract_batch(
        self,
        images: Iterable[np.ndarray],
        *,
        batch_size: int | None = None,
        bboxes: Sequence[Sequence[float] | None] | None = None,
        frame_heights: Sequence[int | None] | None = None,
    ) -> list[JerseyNumberPrediction]:
        eff_batch = self._batch_size if batch_size is None else batch_size
        if type(eff_batch) is not int or eff_batch < 1:
            raise ValueError("batch_size must be a positive integer")
        img_list = list(images)
        if not img_list:
            return []
        if bboxes is not None and len(bboxes) != len(img_list):
            raise ValueError("bboxes length must match images length")
        if frame_heights is not None and len(frame_heights) != len(img_list):
            raise ValueError("frame_heights length must match images length")

        results: list[JerseyNumberPrediction | None] = [None] * len(img_list)
        usable: list[tuple[int, np.ndarray]] = []
        for idx, image in enumerate(img_list):
            bbox = bboxes[idx] if bboxes is not None else None
            fh = frame_heights[idx] if frame_heights is not None else None
            roi = prepare_jersey_torso_roi(image, bbox_xyxy=bbox, frame_height=fh)
            if roi is None:
                results[idx] = JerseyNumberPrediction(None, 0.0, False, {})
            else:
                usable.append((idx, roi))

        if usable:
            predict_batch = self._load_batch_predictor()
            for start in range(0, len(usable), eff_batch):
                chunk = usable[start : start + eff_batch]
                decoded = predict_batch([roi for _, roi in chunk])
                if len(decoded) != len(chunk):
                    raise ValueError("PARSeq batch predictor returned unexpected length")
                for (orig_idx, roi), (raw_text, raw_conf) in zip(chunk, decoded, strict=True):
                    results[orig_idx] = self._prediction_from_decoded(roi, raw_text, raw_conf)

        return [
            item if item is not None else JerseyNumberPrediction(None, 0.0, False, {})
            for item in results
        ]

    def extract(
        self,
        image: np.ndarray,
        *,
        bbox_xyxy: Sequence[float] | None = None,
        frame_height: int | None = None,
    ) -> JerseyNumberPrediction:
        return self.extract_batch(
            [image],
            batch_size=1,
            bboxes=[bbox_xyxy] if bbox_xyxy is not None else None,
            frame_heights=[frame_height] if frame_height is not None else None,
        )[0]

    def extract_track(self, images: Iterable[np.ndarray]) -> JerseyNumberPrediction:
        img_list = list(images)
        if not img_list:
            return JerseyNumberPrediction(None, 0.0, False, {})
        frame_predictions = self.extract_batch(img_list, batch_size=self._batch_size)
        return _aggregate_track_predictions(
            frame_predictions,
            min_support_frames=self.min_support_frames,
            min_track_confidence=self.min_track_confidence,
            min_vote_margin=self.min_vote_margin,
            vote_mass_dominance=self.vote_mass_dominance,
        )
