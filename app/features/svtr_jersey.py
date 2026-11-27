"""Optional OpenHoopVision basketball SVTRv2 reader with project OCR gates.

The publisher uses mean nonblank CTC confidence, not PARSeq sequence probability.
Defaults are fixed before evaluation; equal numeric thresholds are not calibration.
"""

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.features.jersey_number import (
    JerseyNumberPrediction,
    PARSeqJerseyExtractor,
    prepare_jersey_torso_roi,
    validate_rgb_image,
)
from app.features.models.svtrv2 import SVTRv2JerseyModel

INPUT_SHAPES = ((64, 64), (96, 48), (112, 40), (128, 32))


def svtr_bucket(rgb: np.ndarray) -> int:
    return min(4, max(1, round(rgb.shape[1] / rgb.shape[0]))) - 1


def preprocess_svtr(rgb: np.ndarray, bucket: int) -> torch.Tensor:
    resized = Image.fromarray(rgb).resize(INPUT_SHAPES[bucket], Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1).copy()
    return torch.from_numpy(pixels).div_(127.5).sub_(1.0)


def decode_ctc_digits(probabilities: np.ndarray) -> tuple[str, float]:
    """Collapse CTC duplicates, preserving repeated digits separated by blank."""
    indices = probabilities.argmax(axis=-1)
    scores = probabilities.max(axis=-1)
    digits, confidences = [], []
    previous = 0
    for index, score in zip(indices, scores, strict=True):
        index = int(index)
        if index != 0 and index != previous:
            if not 1 <= index <= 10:
                return "", 0.0
            digits.append(str(index - 1))
            confidences.append(float(score))
        previous = index
    if not 1 <= len(digits) <= 2:
        return "", 0.0
    return "".join(digits), float(np.mean(confidences))


class SVTRv2JerseyExtractor(PARSeqJerseyExtractor):
    """Explicit opt-in; uses the existing prediction and temporal-voting contract.

    ``torso`` is the common project crop; ``native_box`` reproduces the publisher's
    no-pose square crop (center .35H, side .24H). Both retain project quality/HUD
    gates. No pose model or roster is introduced.
    """

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        device: str = "cpu",
        use_fp16: bool = True,
        batch_size: int = 64,
        min_ocr_confidence: float = 0.80,
        min_track_confidence: float = 0.85,
        roi_mode: str = "torso",
        batch_predictor=None,
    ) -> None:
        if roi_mode not in {"torso", "native_box"}:
            raise ValueError("roi_mode must be torso or native_box")
        super().__init__(
            weights_path=weights_path,
            device=device,
            use_fp16=use_fp16,
            batch_size=batch_size,
            min_ocr_confidence=min_ocr_confidence,
            min_track_confidence=min_track_confidence,
            batch_predictor=batch_predictor,
        )
        self.roi_mode = roi_mode

    def _load_batch_predictor(self):
        if self._batch_predictor is not None:
            return self._batch_predictor
        if self._weights_path is None or not self._weights_path.is_file():
            raise FileNotFoundError("Provide the verified SVTRv2 basketball checkpoint")
        raw = torch.load(self._weights_path, map_location="cpu", weights_only=True)
        state = raw.get("state_dict", raw)
        # Publisher's inference excludes only the auxiliary training decoder.
        state = {k: v for k, v in state.items() if not k.startswith("decoder.gtc_decoder.")}
        model = SVTRv2JerseyModel()
        model.load_state_dict(state, strict=True)
        model.eval().to(self._device)
        self._model = model

        def predict(rois: Sequence[np.ndarray]) -> list[tuple[str, float]]:
            result = [("", 0.0)] * len(rois)
            buckets = {}
            for index, roi in enumerate(rois):
                bucket = svtr_bucket(roi)
                buckets.setdefault(bucket, []).append((index, preprocess_svtr(roi, bucket)))
            for entries in buckets.values():
                inputs = torch.stack([x for _, x in entries]).to(
                    self._device, non_blocking=self._device.startswith("cuda")
                )
                amp = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if self._use_fp16 and self._device.startswith("cuda")
                    else nullcontext()
                )
                with torch.inference_mode(), amp:
                    logits = model(inputs)
                probabilities = logits.float().softmax(-1).cpu().numpy()
                for (index, _), value in zip(entries, probabilities, strict=True):
                    result[index] = decode_ctc_digits(value)
            return result

        self._batch_predictor = predict
        return predict

    def extract_batch(self, images, *, batch_size=None, bboxes=None, frame_heights=None):
        if self.roi_mode == "torso":
            return super().extract_batch(
                images, batch_size=batch_size, bboxes=bboxes, frame_heights=frame_heights
            )
        images = list(images)
        if bboxes is not None and len(bboxes) != len(images):
            raise ValueError("bboxes length must match images length")
        if frame_heights is not None and len(frame_heights) != len(images):
            raise ValueError("frame_heights length must match images length")
        count = self._batch_size if batch_size is None else batch_size
        if type(count) is not int or count < 1:
            raise ValueError("batch_size must be a positive integer")
        result = [JerseyNumberPrediction(None, 0.0, False, {}) for _ in images]
        usable = []
        for i, image in enumerate(images):
            rgb = validate_rgb_image(image)
            torso = prepare_jersey_torso_roi(
                rgb,
                bbox_xyxy=bboxes[i] if bboxes else None,
                frame_height=frame_heights[i] if frame_heights else None,
            )
            if torso is None:
                continue
            height, width = rgb.shape[:2]
            side = min(height, width, max(14, round(height * 0.24)))
            x = min(max(0, round(width / 2 - side / 2)), width - side)
            y = min(max(0, round(height * 0.35 - side / 2)), height - side)
            # Map from the HUD-masked torso; native crop lies inside its bounds.
            y1, x1 = int(height * 0.16), int(width * 0.15)
            masked = rgb.copy()
            masked[y1 : int(height * 0.62), x1 : int(width * 0.85)] = torso
            usable.append((i, masked[y : y + side, x : x + side]))
        for start in range(0, len(usable), count):
            chunk = usable[start : start + count]
            decoded = self._load_batch_predictor()([roi for _, roi in chunk])
            if len(decoded) != len(chunk):
                raise ValueError("SVTR batch predictor returned unexpected length")
            for (i, roi), (text, confidence) in zip(chunk, decoded, strict=True):
                result[i] = self._prediction_from_decoded(roi, text, confidence)
        return result
