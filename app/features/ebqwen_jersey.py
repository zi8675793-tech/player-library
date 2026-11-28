"""Use EBQwen in the existing frame-level jersey and temporal vote pipeline."""

import math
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

_BATCH_LIMIT = 8


class EBQwenJerseyExtractor(JerseyNumberExtractor):
    def __init__(self, *, directory: Path, device: str) -> None:
        super().__init__(min_ocr_confidence=0.85, min_track_confidence=0.90, min_support_frames=3)
        self.backend = EBQwenBF16(directory, device)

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
        chunk_size = min(batch_size or _BATCH_LIMIT, _BATCH_LIMIT)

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
                if (
                    re.fullmatch(r"(?:[0-9]|[1-9][0-9])", text) is not None
                    and math.isfinite(score)
                    and self.min_ocr_confidence <= score <= 1.0
                    and not _is_border_truncated_single_digit(roi, text, score)
                ):
                    number = int(text)
                    results[index] = JerseyNumberPrediction(
                        number, score, True, {number: score}, text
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
