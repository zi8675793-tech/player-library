"""Track-level temperature calibration and abstention for raw EBQwen scores.

Only the existing E-BARD ``validation-subset`` torso records may fit this model.
Each source track is one example; fitting and split-conformal calibration use
disjoint tracks. Synthetic records are external checks, never fitting data.
Inference loads a frozen model and never opens score fixtures or truth labels.

The conformal guarantee concerns marginal binary prediction-set coverage under
exchangeability, NOT selective risk. Risk/coverage below is empirical, and the
small calibration set and domain shift must remain visible in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from app.features.jersey_number import (
    JerseyDigitEvidence,
    JerseyNumberPrediction,
    digit_confidences_from_tokens,
    prepare_jersey_torso_roi,
)
from app.features.number_timeline import (
    NumberReading,
    detect_number_switches,
    reading_is_legible,
    select_legible_keyframes,
)

_TOKEN = re.compile(r"[1-9][0-9]?")


@dataclass(frozen=True)
class TrackNumberReading:
    number: int | None
    confidence: float
    abstention_threshold: float
    abstained: bool
    support: int
    raw_score: float
    reason: str


def _track_summary(readings: Iterable[NumberReading]) -> tuple[int | None, int, float]:
    """Count distinct legible frames, not VLM confidence-weighted votes."""
    frames: dict[int, NumberReading] = {}
    for r in readings:
        score = r.raw_score
        if (
            not reading_is_legible(r)
            or score is None
            or not math.isfinite(score)
            or not 0 < score <= 1
        ):
            continue
        if r.frame not in frames or score > (frames[r.frame].raw_score or 0):
            frames[r.frame] = r
    if not frames:
        return None, 0, 0.0
    counts = Counter(r.number for r in frames.values())
    best = max(counts, key=lambda n: (counts[n], -int(n)))
    supporting = [r for r in frames.values() if r.number == best]
    # Sequence scores include EOS; length normalization removes its length bias.
    # This is a ranking statistic, never a fabricated per-digit probability.
    score = math.exp(
        sum(math.log(r.raw_score) / (len(str(best)) + 1) for r in supporting) / len(supporting)
    )
    score *= len(supporting) / len(frames)
    return best, len(supporting), score


@dataclass(frozen=True)
class TrackCalibration:
    temperature: float
    bias: float
    abstention_threshold: float
    min_support: int = 2

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.bias) or not 0 < self.abstention_threshold <= 1:
            raise ValueError("invalid bias or abstention threshold")
        if type(self.min_support) is not int or self.min_support < 2:
            raise ValueError("min_support must be an integer >= 2")

    def probability(self, score: float) -> float:
        if not math.isfinite(score) or not 0 < score <= 1:
            return 0.0
        s = min(max(score, 1e-12), 1 - 1e-12)
        return float(
            np.clip(expit(math.log(s / (1 - s)) / self.temperature + self.bias), 1e-12, 1 - 1e-12)
        )

    def read_track(self, readings: Iterable[NumberReading]) -> TrackNumberReading:
        number, support, score = _track_summary(readings)
        confidence = self.probability(score)
        abstained = support < self.min_support or confidence < self.abstention_threshold
        return TrackNumberReading(
            None if abstained else number,
            confidence,
            self.abstention_threshold,
            abstained,
            support,
            score,
            "insufficient_support"
            if support < self.min_support
            else "conformal_abstention"
            if abstained
            else "calibrated_track",
        )

    def to_mapping(self) -> dict:
        return {"kind": "track_temperature_conformal_v1", **asdict(self)}

    @classmethod
    def load(cls, path: str | Path) -> TrackCalibration:
        payload = json.loads(Path(path).read_text())
        if payload.pop("kind", None) != "track_temperature_conformal_v1":
            raise ValueError("unsupported track calibration")
        return cls(**payload)


@dataclass(frozen=True)
class CalibrationTrack:
    track_id: str
    readings: tuple[NumberReading, ...]
    correct: bool


def load_calibration_tracks(path: str | Path) -> list[CalibrationTrack]:
    """Explicit offline fitting boundary: ignores synthetic and non-torso rows."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("dataset") != "validation-subset" or row.get("roi_mode") != "torso":
            continue
        if row.get("status") == "ok":
            groups[str(Path(row["id"]).parent)].append(row)
    tracks = []
    for key, rows in sorted(groups.items()):
        truths = {str(r.get("truth", "")).strip() for r in rows}
        if len(truths) != 1:
            raise ValueError(f"inconsistent calibration truth for {key}")
        readings = []
        for row in rows:
            match = re.search(r"(\d+)$", Path(row["id"]).stem)
            if match is None:
                raise ValueError("calibration image must have a frame index")
            text = str(row.get("text", "")).strip()
            readings.append(
                NumberReading(
                    int(match[1]),
                    int(text) if _TOKEN.fullmatch(text) else None,
                    raw_text=text,
                    raw_score=float(row["score"]),
                )
            )
        number, _, _ = _track_summary(readings)
        truth = next(iter(truths))
        correct = number is not None and truth.isdigit() and number == int(truth)
        tracks.append(CalibrationTrack(key, tuple(readings), correct))
    return tracks


def risk_coverage_curve(
    probabilities: Sequence[float],
    correct: Sequence[bool],
    *,
    eligible: Sequence[bool] | None = None,
) -> list[dict]:
    """Empirical track risk; equal confidence scores enter together."""
    if len(probabilities) != len(correct) or len(probabilities) == 0:
        raise ValueError("risk coverage requires equal nonempty sequences")
    p, y = np.asarray(probabilities), np.asarray(correct, dtype=bool)
    usable = np.ones(len(p), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if usable.shape != p.shape:
        raise ValueError("eligibility must match probabilities")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    curve = [
        {"threshold": math.nextafter(1.0, math.inf), "accepted": 0, "coverage": 0.0, "risk": None}
    ]
    for threshold in sorted(set(p[usable]), reverse=True):
        mask = (p >= threshold) & usable
        curve.append(
            {
                "threshold": float(threshold),
                "accepted": int(mask.sum()),
                "coverage": float(mask.mean()),
                "risk": float((~y[mask]).mean()),
            }
        )
    return curve


def fit_track_calibration(path: str | Path, *, alpha: float = 0.1) -> tuple[TrackCalibration, dict]:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    tracks = load_calibration_tracks(path)
    if len(tracks) < 12:
        raise ValueError("need at least 12 independent real calibration tracks")
    # Stable source-group split, never interleaved frames from the same track.
    ordered = sorted(tracks, key=lambda t: hashlib.sha256(t.track_id.encode()).hexdigest())
    held_n = max(4, len(ordered) // 3)
    train, held = ordered[held_n:], ordered[:held_n]
    scores = np.array([_track_summary(t.readings)[2] for t in train])
    labels = np.array([t.correct for t in train], dtype=float)
    if len(set(labels)) != 2:
        raise ValueError("temperature fitting needs correct and incorrect real tracks")
    s = np.clip(scores, 1e-12, 1 - 1e-12)
    x = np.log(s / (1 - s))

    def loss(params):
        slope, bias = params
        z = slope * x + bias
        return float(
            np.mean(np.logaddexp(0, z) - labels * z) + 1e-3 * (slope * slope + bias * bias)
        )

    fit = minimize(loss, [1.0, 0.0], bounds=[(0.01, 100), (-50, 50)], method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"track temperature fit failed: {fit.message}")
    temperature, bias = 1 / float(fit.x[0]), float(fit.x[1])
    provisional = TrackCalibration(temperature, bias, 1.0)
    probabilities = [provisional.read_track(t.readings).confidence for t in held]
    nonconformity = sorted(
        1 - p if t.correct else p for p, t in zip(probabilities, held, strict=True)
    )
    rank = math.ceil((len(held) + 1) * (1 - alpha))
    q = nonconformity[rank - 1] if rank <= len(held) else 1.0
    # Binary conformal set must include correct and exclude incorrect. Respect
    # ties at q by using nextafter: accepting an ambiguous set is not permitted.
    threshold = min(1.0, max(1 - q, math.nextafter(q, math.inf)))
    model = TrackCalibration(temperature, bias, threshold)
    accepted = [model.read_track(t.readings) for t in held]
    curve = risk_coverage_curve(
        probabilities,
        [t.correct for t in held],
        eligible=[r.support >= model.min_support for r in accepted],
    )
    selected = [i for i, r in enumerate(accepted) if not r.abstained]
    raw_rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    external = [r for r in raw_rows if r.get("dataset") != "validation-subset"]
    # Synthetic images are not independent tracklets. Report score direction
    # only, without claiming their frame accuracy estimates track-level risk.
    external_numeric = [
        r
        for r in external
        if r.get("status") == "ok"
        and r.get("roi_mode") == "torso"
        and _TOKEN.fullmatch(str(r.get("text", "")))
    ]
    ext_scores = [float(r["score"]) ** (1 / (len(r["text"]) + 1)) for r in external_numeric]
    ext_correct = [str(r.get("truth", "")) == r["text"] for r in external_numeric]
    median = float(np.median(ext_scores)) if ext_scores else 0.0

    def external_accuracy(high):
        picked = [y for s, y in zip(ext_scores, ext_correct, strict=True) if (s >= median) == high]
        return sum(picked) / len(picked) if picked else None

    report = {
        "fit_dataset": "validation-subset",
        "roi_mode": "torso",
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "fit_tracks": len(train),
        "calibration_tracks": len(held),
        "fit_ids": [t.track_id for t in train],
        "calibration_ids": [t.track_id for t in held],
        "external_only_rows": len(external),
        "alpha": alpha,
        "conformal_quantile": q,
        "synthetic_direction_check": {
            "numeric_torso_frames": len(external_numeric),
            "below_median_accuracy": external_accuracy(False),
            "above_median_accuracy": external_accuracy(True),
            "use": "external frame-level direction check only; no fitting or threshold selection",
        },
        "risk_coverage": curve,
        "operating_coverage": len(selected) / len(held),
        "operating_risk": (
            sum(not held[i].correct for i in selected) / len(selected) if selected else None
        ),
        "limitation": "Empirical track risk on the conformal holdout; no selective-risk guarantee. "
        "Torso glyph gating and production domain shift require remote validation.",
    }
    return model, report


class RawDigitBackend(Protocol):
    def predict(self, images: Sequence) -> list[JerseyDigitEvidence]: ...


class EBQwenDigitBackend:
    """Raw completed answers plus genuine digit token scores, without frame Platt gates.

    Uses the pinned EBQwen backend's loader and generation settings. Token logits
    are consumed here because its public predict() discards per-token evidence.
    """

    def __init__(self, directory: Path, device: str):
        from app.features.models.ebqwen import EBQwenBF16

        self.backend = EBQwenBF16(directory, device)

    def predict(self, images: Sequence) -> list[JerseyDigitEvidence]:
        if not images:
            return []
        import torch
        from transformers import GenerationConfig

        from app.features.models.ebqwen import _minimum_patch_image

        backend = self.backend
        if backend._model is None:
            backend._load()
        model, processor = backend._model, backend._processor
        inputs = processor(
            text=[backend._prompt] * len(images),
            images=[_minimum_patch_image(im) for im in images],
            padding=True,
            return_tensors="pt",
        ).to(backend.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        eos = model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        config = GenerationConfig(
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=eos,
            pad_token_id=processor.tokenizer.pad_token_id,
            max_new_tokens=5,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=config, use_model_defaults=False)
        ids = output.sequences[:, inputs["input_ids"].shape[1] :]
        log_p = torch.stack(
            [
                logits.float().log_softmax(-1).gather(1, ids[:, i, None]).squeeze(1)
                for i, logits in enumerate(output.scores)
            ],
            dim=1,
        )
        results = []
        for tokens, logs in zip(ids.tolist(), log_p.tolist(), strict=True):
            end = next((i for i, t in enumerate(tokens) if t in eos_ids), None)
            if end is None:
                results.append(JerseyDigitEvidence("", 0.0))
                continue
            text = processor.tokenizer.decode(tokens[:end], skip_special_tokens=False).strip()
            parts = [
                processor.tokenizer.decode([t], skip_special_tokens=False) for t in tokens[:end]
            ]
            digits = digit_confidences_from_tokens(parts, [math.exp(p) for p in logs[:end]], text)
            results.append(JerseyDigitEvidence(text, math.exp(sum(logs[: end + 1])), digits))
        return results


class CalibratedTrackOCR:
    """Select readable keyframes, preserve raw evidence, then calibrate whole runs."""

    def __init__(
        self,
        calibration: TrackCalibration,
        backend: RawDigitBackend,
        *,
        legibility: Callable[[np.ndarray], bool] | None = None,
    ):
        self.calibration, self.backend, self.legibility = calibration, backend, legibility

    def read_frames(
        self, frames: Iterable[tuple[int, np.ndarray]], *, batch_size: int = 8
    ) -> list[NumberReading]:
        from PIL import Image

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        # The existing splitter requests 16; match production EBQwen's safe
        # eight-image bound rather than doubling GPU memory in this adapter.
        batch_size = min(batch_size, 8)
        selected = select_legible_keyframes(frames, legibility=self.legibility)
        # The default gate already validates the torso. An injected detector can
        # own its ROI policy (useful for learned number-region detectors/tests).
        rois = [(f, im if self.legibility else prepare_jersey_torso_roi(im)) for f, im in selected]
        rois = [(f, im) for f, im in rois if im is not None]
        readings = []
        for start in range(0, len(rois), batch_size):
            chunk = rois[start : start + batch_size]
            answers = self.backend.predict([Image.fromarray(im) for _, im in chunk])
            for (frame, _), answer in zip(chunk, answers, strict=True):
                token = answer.raw_text.strip()
                reading = NumberReading(
                    frame,
                    int(token) if _TOKEN.fullmatch(token) else None,
                    raw_text=token,
                    digit_confidences=answer.digit_confidences,
                    raw_score=answer.raw_score,
                )
                if reading_is_legible(reading):
                    readings.append(reading)
        return readings

    def read_track(self, frames: Iterable[tuple[int, np.ndarray]]) -> TrackNumberReading:
        return self.calibration.read_track(self.read_frames(frames))

    def extract_batch(
        self, images: Iterable[np.ndarray], *, batch_size: int = 8
    ) -> list[JerseyNumberPrediction]:
        """Opt-in adapter for the existing number_timeline_extractor injection.

        Calibrate stable raw runs before returning frozen predictions. Unreadable,
        weak-digit and abstained frames stay empty, preserving input alignment.
        The existing splitter can consume this without changing its contract.
        """
        images = list(images)
        results = [JerseyNumberPrediction(None, 0.0, False, {}) for _ in images]
        readings = self.read_frames(enumerate(images), batch_size=batch_size)
        runs: list[list[NumberReading]] = []
        for r in readings:
            if runs and runs[-1][0].number == r.number:
                runs[-1].append(r)
            else:
                runs.append([r])
        for run in runs:
            track = self.calibration.read_track(run)
            if track.abstained:
                continue
            for r in run:
                results[r.frame] = JerseyNumberPrediction(
                    track.number,
                    track.confidence,
                    True,
                    {track.number: track.confidence},
                    r.raw_text,
                )
        return results


def _infer_games(args) -> None:
    """Read only machine inputs/crops; scoring manifest is intentionally absent."""
    from PIL import Image

    model = TrackCalibration.load(args.calibration)
    wrapper = CalibratedTrackOCR(model, EBQwenDigitBackend(args.weights_dir, args.device))
    args.out.mkdir(parents=True, exist_ok=False)
    sources, outputs = {}, {}
    paths = sorted(args.games_root.glob("*/input-*.json"))
    if not paths:
        raise ValueError("no frozen machine input-*.json files found")
    for source in paths:
        game, video = source.parent.name, source.stem.removeprefix("input-")
        payload = json.loads(source.read_text())
        crop_root = source.parent / "crops" / video / "samples"
        groups = defaultdict(list)
        for crop in sorted(crop_root.glob("T*-F*.png")):
            match = re.fullmatch(r"T(\d+)-F(\d+)", crop.stem)
            if match:
                groups[int(match[1])].append((int(match[2]), crop))
        # A missing sync must never silently become a zero-candidate run.
        if not groups:
            raise ValueError(f"no crops for frozen input: {source}")
        for track_id, files in sorted(groups.items()):
            frames = [(f, np.asarray(Image.open(p).convert("RGB"))) for f, p in sorted(files)]
            readings = wrapper.read_frames(frames)
            switches = detect_number_switches(readings, calibration=model)
            cache = args.out / "readings" / f"{game}_{video}_{track_id}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(
                json.dumps(
                    {
                        "input_frames": len(frames),
                        "readable_frames": len(readings),
                        "readings": [asdict(r) for r in readings],
                        "track_reading": asdict(model.read_track(readings)),
                    },
                    indent=2,
                )
            )
            entries = payload.setdefault("track_splits", [])
            entry = next((e for e in entries if int(e["track_id"]) == track_id), None)
            if entry is None:
                entry = {"track_id": track_id, "change_points": []}
                entries.append(entry)
            for switch in switches:
                # Central re-reads supply real source evidence, never a fabricated
                # 1.0 for a previously unverified timeline candidate.
                source_scores = []
                for number, boundary, left in (
                    (switch.left_number, switch.transition_start, True),
                    (switch.right_number, switch.transition_end, False),
                ):
                    supported = {r.frame for r in readings if r.number == number}
                    side = [
                        (f, im)
                        for f, im in frames
                        if f in supported and (f <= boundary if left else f >= boundary)
                    ]
                    side = side[-3:] if left else side[:3]
                    centered = [
                        (f, im[:, int(im.shape[1] * 0.1) : int(im.shape[1] * 0.9)])
                        for f, im in side
                    ]
                    checked = wrapper.read_frames(centered)
                    result = model.read_track(checked)
                    source_scores.append(
                        sum(r.number == number for r in checked) / len(side)
                        if side and not result.abstained and result.number == number
                        else 0.0
                    )
                entry.setdefault("change_points", []).append(
                    {
                        "transition_start": switch.transition_start,
                        "transition_end": switch.transition_end,
                        "left_number": switch.left_number,
                        "right_number": switch.right_number,
                        "ocr_support": switch.support,
                        "ocr_purity": min(
                            switch.left_mean_confidence, switch.right_mean_confidence
                        ),
                        "left_number_source": source_scores[0],
                        "right_number_source": source_scores[1],
                        "reason": f"number_timeline_rescue;{switch.reason}",
                    }
                )
        dest = args.out / "games" / game / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        outputs[str(dest.relative_to(args.out))] = hashlib.sha256(dest.read_bytes()).hexdigest()
        print(json.dumps({"game": game, "video": video, "tracks": len(groups)}), flush=True)
    (args.out / "frozen-hashes.json").write_text(
        json.dumps(
            {
                "sources": sources,
                "outputs": outputs,
                "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
                "code_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(__file__).with_name("number_timeline.py"),
                        Path(__file__).with_name("jersey_number.py"),
                    )
                },
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="offline: fit real tracks, external-check synthetics")
    fit.add_argument("--raw", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--alpha", type=float, default=0.1)
    infer = sub.add_parser("infer", help="raw EBQwen timeline candidates on frozen machine inputs")
    infer.add_argument("--games-root", type=Path, required=True)
    infer.add_argument("--calibration", type=Path, required=True)
    infer.add_argument("--weights-dir", type=Path, required=True)
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        model, report = fit_track_calibration(args.raw, alpha=args.alpha)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "calibration.json").write_text(json.dumps(model.to_mapping(), indent=2))
        (args.out / "report.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    **model.to_mapping(),
                    "coverage": report["operating_coverage"],
                    "risk": report["operating_risk"],
                }
            )
        )
    else:
        _infer_games(args)


if __name__ == "__main__":
    main()
