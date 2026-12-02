"""Jersey-number timeline candidate generation, independent of spatial change points.

The existing splitter only looks for a number change when a spatial or appearance
change point already exists.  A player can be replaced during continuous
tracking without any gap or teleport, so those switches never become candidates.
This module reads a per-frame number sequence and proposes stable number-region
switches on its own.

It deliberately produces candidates, not final splits: low-confidence OCR is
admitted when it repeats across frames, and the switch arbiter still has to
accept it with support and side evidence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.features.ocr_track_calibration import TrackCalibration


@dataclass(frozen=True)
class NumberReading:
    """One frame's jersey-number read; number is None when nothing was decoded."""

    frame: int
    number: int | None
    confidence: float = 0.0
    raw_text: str | None = None
    legible: bool = True
    digit_confidences: tuple[float, ...] = ()
    raw_score: float | None = None


def number_region_legible(image: np.ndarray) -> bool:
    """Pre-OCR glyph proposal gate, not a learned legibility classifier.

    Sharpness alone admits a blank jersey or wordmark. Require one or two tall,
    central, contrasting components at plausible digit size in the torso too.
    Callers with a trained legibility detector can supply it instead. OCR NaN and
    weak digit evidence are still rejected after this deliberately cheap gate.
    """
    import cv2

    from app.features.jersey_number import prepare_jersey_torso_roi

    roi = prepare_jersey_torso_roi(image)
    if roi is None:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if min(h, w) < 8 or float(gray.std()) < 12:
        return False
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for binary in (mask, 255 - mask):
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        glyphs = []
        for x, y, width, height, area in stats[1:count]:
            if (
                0.28 * h <= height <= 0.90 * h
                and 0.04 * w <= width <= 0.45 * w
                and 0.08 <= width / height <= 0.95
                and 0.12 <= area / (width * height) <= 0.95
                and x > 0
                and x + width < w
                and y > 0
                and y + height < h
                and 0.2 * w <= x + width / 2 <= 0.8 * w
            ):
                glyphs.append((x, y, width, height))
        if 1 <= len(glyphs) <= 2:
            return True
    return False


def select_legible_keyframes(
    frames: Iterable[tuple[int, np.ndarray]],
    *,
    legibility: Callable[[np.ndarray], bool] | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Drop unreadable frames before OCR; never insert zero-confidence votes."""
    gate = legibility or number_region_legible
    return [(frame, image) for frame, image in frames if gate(image)]


def reading_is_legible(reading: NumberReading, min_digit_confidence: float = 0.5) -> bool:
    """Weak/missing leading digits and partial raw-text decodes are abstentions."""
    if not reading.legible or reading.number is None or not 1 <= reading.number <= 99:
        return False
    if not math.isfinite(reading.confidence) or not 0 <= reading.confidence <= 1:
        return False
    if reading.raw_score is not None and (
        not math.isfinite(reading.raw_score) or not 0 < reading.raw_score <= 1
    ):
        return False
    if reading.raw_text is not None and reading.raw_text.strip() != str(reading.number):
        return False
    digits = reading.digit_confidences
    return not digits or (
        len(digits) == len(str(reading.number))
        and all(math.isfinite(p) and min_digit_confidence <= p <= 1 for p in digits)
    )


@dataclass(frozen=True)
class NumberSwitch:
    """A stable number region change proposed from the timeline alone."""

    left_number: int
    right_number: int
    transition_start: int
    transition_end: int
    left_support: int
    right_support: int
    left_span: int
    right_span: int
    left_mean_confidence: float
    right_mean_confidence: float
    score: float

    @property
    def support(self) -> int:
        return min(self.left_support, self.right_support)

    @property
    def reason(self) -> str:
        return (
            f"number_timeline={self.left_number}->{self.right_number},"
            f"supportL={self.left_support},supportR={self.right_support},"
            f"spanL={self.left_span},spanR={self.right_span}"
        )


def _valid_readings(readings: Iterable[NumberReading]) -> list[NumberReading]:
    by_frame: dict[int, NumberReading] = {}
    for reading in readings:
        if not reading_is_legible(reading):
            # 0 is a common "no decode" placeholder in OCR backends, never a jersey.
            continue
        previous = by_frame.get(reading.frame)
        rank = reading.raw_score if reading.raw_score is not None else reading.confidence
        previous_rank = (
            (previous.raw_score if previous.raw_score is not None else previous.confidence)
            if previous is not None
            else -1.0
        )
        if previous is None or rank > previous_rank:
            by_frame[reading.frame] = reading
    return [by_frame[frame] for frame in sorted(by_frame)]


def _dominant(readings: Sequence[NumberReading]) -> tuple[int | None, int, int, float]:
    """Return (number, support, span, mean_confidence) for the side's top number."""
    if not readings:
        return None, 0, 0, 0.0
    counts: dict[int, int] = {}
    confidence: dict[int, float] = {}
    for reading in readings:
        if reading.number is None:
            continue
        counts[reading.number] = counts.get(reading.number, 0) + 1
        confidence[reading.number] = confidence.get(reading.number, 0.0) + reading.confidence
    if not counts:
        return None, 0, 0, 0.0
    best = max(counts, key=lambda number: (counts[number], confidence[number], -number))
    frames = [reading.frame for reading in readings if reading.number == best]
    mean_confidence = confidence[best] / counts[best]
    return best, counts[best], max(frames) - min(frames), mean_confidence


def _looks_like_truncated_digit(left: int, right: int) -> bool:
    """A one-digit prefix/suffix of the other side may be a clipped number.

    ``17 -> 7`` is far more often a truncated ``17`` than a real jersey change, and
    accepting it would split one player in two.  The guard is deliberately
    conservative; a genuine 7 -> 17 change must be corroborated elsewhere.
    """
    if left < 10 <= right:
        return str(left) in (str(right)[0], str(right)[-1])
    if right < 10 <= left:
        return str(right) in (str(left)[0], str(left)[-1])
    return False


def _stable_runs(readings: Sequence[NumberReading], min_support: int) -> list[list[NumberReading]]:
    """Collapse readings into number runs, dropping runs too short to be stable.

    A one-frame misread between two runs of the same number must not split that
    number into two regions, so short runs are removed and equal neighbours merged.
    """
    raw: list[list[NumberReading]] = []
    for reading in readings:
        if raw and raw[-1][0].number == reading.number:
            raw[-1].append(reading)
        else:
            raw.append([reading])
    kept = [run for run in raw if len(run) >= min_support]
    merged: list[list[NumberReading]] = []
    for run in kept:
        if merged and merged[-1][0].number == run[0].number:
            merged[-1].extend(run)
        else:
            merged.append(list(run))
    return merged


def detect_number_switches(
    readings: Iterable[NumberReading],
    *,
    min_support: int = 2,
    min_span_frames: int = 12,
    min_side_confidence: float = 0.15,
    max_boundary_gap_frames: int = 120,
    min_switch_separation: int = 15,
    calibration: TrackCalibration | None = None,
) -> list[NumberSwitch]:
    """Propose stable number changes without requiring any spatial change point.

    Each side of a switch must be a stable run: at least ``min_support`` reads of
    one number, spanning at least ``min_span_frames``.  Short OCR runs are treated
    as noise and cannot create a switch on their own.
    """
    if min_support < 2:
        raise ValueError("min_support must be >= 2")
    if not 0.0 <= min_side_confidence <= 1.0:
        raise ValueError("min_side_confidence must be in [0, 1]")
    ordered = _valid_readings(readings)
    runs = _stable_runs(ordered, min_support)
    if len(runs) < 2:
        return []

    candidates: list[NumberSwitch] = []
    for left, right in zip(runs, runs[1:]):
        left_number = left[0].number
        right_number = right[0].number
        if left_number is None or right_number is None or left_number == right_number:
            continue
        if _looks_like_truncated_digit(left_number, right_number):
            continue
        left_frames = [reading.frame for reading in left]
        right_frames = [reading.frame for reading in right]
        left_span = max(left_frames) - min(left_frames)
        right_span = max(right_frames) - min(right_frames)
        if left_span < min_span_frames or right_span < min_span_frames:
            continue
        boundary_gap = min(right_frames) - max(left_frames)
        if boundary_gap > max_boundary_gap_frames or boundary_gap < 0:
            continue
        if calibration is not None:
            left_track = calibration.read_track(left)
            right_track = calibration.read_track(right)
            if left_track.abstained or right_track.abstained:
                continue
            left_conf, right_conf = left_track.confidence, right_track.confidence
        else:
            left_conf = sum(reading.confidence for reading in left) / len(left)
            right_conf = sum(reading.confidence for reading in right) / len(right)
        if min(left_conf, right_conf) < min_side_confidence:
            continue
        score = (
            len(left)
            + len(right)
            + 2.0 * (left_conf + right_conf)
            + 0.01 * min(left_span, right_span)
        )
        candidates.append(
            NumberSwitch(
                left_number=left_number,
                right_number=right_number,
                transition_start=max(left_frames),
                transition_end=min(right_frames),
                left_support=len(left),
                right_support=len(right),
                left_span=left_span,
                right_span=right_span,
                left_mean_confidence=left_conf,
                right_mean_confidence=right_conf,
                score=score,
            )
        )

    candidates.sort(key=lambda item: (-item.score, item.transition_start))
    kept: list[NumberSwitch] = []
    for candidate in candidates:
        if any(
            abs(candidate.transition_start - existing.transition_start) < min_switch_separation
            for existing in kept
        ):
            continue
        kept.append(candidate)
    kept.sort(key=lambda item: item.transition_start)
    return kept
