"""Map EBQwen generative scores to the probability that the answer is correct.

The VLM's joint sequence score (exp of summed token log-probabilities) is not a
calibrated probability, and it shrinks as the answer gets longer. Platt scaling
on logit(score) fitted per answer length on E-BARD crops converts it to a
monotone P(correct) so frame and track gates mean the same thing across digit
lengths and can be compared with measured precision.

The bundled table is fitted on 716 labelled E-BARD torso crops (5-fold,
sequence-grouped CV) and externally checked on synthetic renders; see
docs/ebqwen-score-calibration.md.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CALIBRATION_PATH = (
    Path(__file__).resolve().parent / "models" / "ebqwen_score_calibration.json"
)
_SCORE_EPS = 1e-4
_SUPPORTED_KINDS = ("platt_per_length",)


@dataclass(frozen=True)
class ScoreCalibration:
    model_id: str
    revision: str
    kind: str
    params: Mapping[int, tuple[float, float]]
    frame_probability: float
    track_probability: float
    min_support_frames: int

    def probability(self, score: float, digits: int) -> float:
        """P(answer correct) for a numeric answer of ``digits`` characters."""
        if digits not in self.params:
            return 0.0
        if not isinstance(score, (int, float)) or not math.isfinite(score) or score <= 0:
            return 0.0
        clipped = min(max(float(score), _SCORE_EPS), 1.0 - _SCORE_EPS)
        a, b = self.params[digits]
        z = a * math.log(clipped / (1.0 - clipped)) + b
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def from_mapping(cls, payload: Mapping) -> "ScoreCalibration":
        kind = payload.get("kind")
        if kind not in _SUPPORTED_KINDS:
            raise ValueError(f"Unsupported calibration kind: {kind!r}")
        raw_params = payload.get("params")
        if not isinstance(raw_params, Mapping) or not raw_params:
            raise ValueError("Calibration params must be a nonempty mapping")
        params: dict[int, tuple[float, float]] = {}
        for key, pair in raw_params.items():
            if str(key) not in ("1", "2"):
                raise ValueError(f"Unsupported answer length in calibration: {key!r}")
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each calibration entry must be [slope, intercept]")
            a, b = (float(pair[0]), float(pair[1]))
            if not (math.isfinite(a) and math.isfinite(b)) or a <= 0:
                raise ValueError("Calibration slope must be finite and positive")
            params[int(key)] = (a, b)
        gates = payload.get("gates")
        if not isinstance(gates, Mapping):
            raise ValueError("Calibration requires gates")
        frame_probability = float(gates["frame_probability"])
        track_probability = float(gates["track_probability"])
        min_support_frames = gates["min_support_frames"]
        if not 0 < frame_probability <= 1 or not 0 < track_probability <= 1:
            raise ValueError("Calibration gates must be in (0, 1]")
        if type(min_support_frames) is not int or min_support_frames < 2:
            raise ValueError("min_support_frames must be an integer >= 2")
        return cls(
            model_id=str(payload.get("model_id", "")),
            revision=str(payload.get("revision", "")),
            kind=kind,
            params=params,
            frame_probability=frame_probability,
            track_probability=track_probability,
            min_support_frames=min_support_frames,
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ScoreCalibration":
        source = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
        if not source.is_file():
            raise FileNotFoundError(
                f"EBQwen score calibration not found at {source}; "
                "regenerate it with scripts/fit_ebqwen_calibration.py"
            )
        return cls.from_mapping(json.loads(source.read_text()))
