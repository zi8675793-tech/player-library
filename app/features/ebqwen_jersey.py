"""Use EBQwen in the existing frame-level jersey and temporal vote pipeline."""

import math
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from app.features.jersey_number import (
    JerseyNumberExtractor,
    JerseyNumberPrediction,
    _aggregate_track_predictions,
    _is_border_truncated_single_digit,
    prepare_jersey_torso_roi,
)
from app.features.models.ebqwen import EBQwenBF16
from app.features.ocr_calibration import ScoreCalibration

_BATCH_LIMIT_DEFAULT = 8
_BATCH_LIMIT_OVERRIDE: int | None = None


def batch_limit() -> int:
    """Read ``EBQWEN_BATCH_LIMIT`` at call time.

    A module-level constant would be frozen by whichever module imported this
    one first, so an environment pin set later (preflight, arm configs) would
    silently have no effect.  ``_BATCH_LIMIT_OVERRIDE`` exists for the autotune
    probe only.
    """
    if _BATCH_LIMIT_OVERRIDE is not None:
        return max(1, int(_BATCH_LIMIT_OVERRIDE))
    raw = os.environ.get("EBQWEN_BATCH_LIMIT")
    return max(1, int(raw)) if raw is not None and raw.strip() else _BATCH_LIMIT_DEFAULT


class EBQwenJerseyExtractor(JerseyNumberExtractor):
    """EBQwen answers gated by calibrated P(correct), not by the raw VLM score.

    ``min_ocr_confidence`` and ``min_track_confidence`` hold calibrated
    probabilities (from the bundled Platt table); a frame is admitted when its
    answer's P(correct) clears the gate, and track confidence is the mean
    calibrated probability of the winning number's supporting frames.
    """

    def __init__(
        self,
        *,
        directory: Path,
        device: str,
        calibration: ScoreCalibration | None = None,
        calibration_path: Path | None = None,
        min_frame_probability: float | None = None,
        min_track_probability: float | None = None,
        min_support_frames: int | None = None,
    ) -> None:
        self.calibration = calibration or ScoreCalibration.load(calibration_path)
        frame_probability = (
            min_frame_probability
            if min_frame_probability is not None
            else self.calibration.frame_probability
        )
        track_probability = (
            min_track_probability
            if min_track_probability is not None
            else self.calibration.track_probability
        )
        support = (
            min_support_frames
            if min_support_frames is not None
            else self.calibration.min_support_frames
        )
        super().__init__(
            min_ocr_confidence=frame_probability,
            min_track_confidence=track_probability,
            min_support_frames=support,
        )
        self.backend = EBQwenBF16(directory, device)

    def calibration_record(self) -> dict:
        return {
            "kind": self.calibration.kind,
            "model_id": self.calibration.model_id,
            "revision": self.calibration.revision,
            "frame_probability": self.min_ocr_confidence,
            "track_probability": self.min_track_confidence,
            "min_support_frames": self.min_support_frames,
        }

    def extract_batch(
        self,
        images: Iterable[np.ndarray],
        *,
        batch_size: int | None = None,
        bboxes: Sequence[Sequence[float] | None] | None = None,
        frame_heights: Sequence[int | None] | None = None,
    ) -> list[JerseyNumberPrediction]:
        images = list(images)
        if bboxes is not None and len(bboxes) != len(images):
            raise ValueError("bboxes length must match images length")
        if frame_heights is not None and len(frame_heights) != len(images):
            raise ValueError("frame_heights length must match images length")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        limit = batch_limit()
        chunk_size = min(batch_size or limit, limit)

        results = [JerseyNumberPrediction(None, 0.0, False, {}) for _ in images]
        usable = []
        for index, image in enumerate(images):
            roi = prepare_jersey_torso_roi(
                image,
                bbox_xyxy=bboxes[index] if bboxes is not None else None,
                frame_height=frame_heights[index] if frame_heights is not None else None,
            )
            if roi is not None:
                usable.append((index, roi))
        for start in range(0, len(usable), chunk_size):
            chunk = usable[start : start + chunk_size]
            answers = self.backend.predict([Image.fromarray(roi) for _, roi in chunk])
            for (index, roi), (text, score) in zip(chunk, answers, strict=True):
                digits = (
                    len(text)
                    if re.fullmatch(r"(?:[0-9]|[1-9][0-9])", text or "") is not None
                    else 0
                )
                probability = (
                    self.calibration.probability(score, digits)
                    if digits and math.isfinite(score) and 0 < score <= 1.0
                    else 0.0
                )
                # The edge-clipping guard was tuned on the raw 0..1 score scale.
                if probability >= self.min_ocr_confidence and not _is_border_truncated_single_digit(
                    roi, text, score
                ):
                    number = int(text)
                    results[index] = JerseyNumberPrediction(
                        number, probability, True, {number: probability}, text
                    )
                else:
                    results[index] = JerseyNumberPrediction(None, 0.0, False, {}, text or None)
        return results

    def extract(
        self,
        image: np.ndarray,
        *,
        bbox_xyxy: Sequence[float] | None = None,
        frame_height: int | None = None,
    ) -> JerseyNumberPrediction:
        return self.extract_batch([image], bboxes=[bbox_xyxy], frame_heights=[frame_height])[0]

    def extract_track(self, images: Iterable[np.ndarray]) -> JerseyNumberPrediction:
        return _aggregate_track_predictions(
            self.extract_batch(images),
            min_support_frames=self.min_support_frames,
            min_track_confidence=self.min_track_confidence,
            min_vote_margin=self.min_vote_margin,
        )
