"""Score one selected player's frozen tracking and optional event timeline."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, TypeVar

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

from app.evaluation.golden_freeze import write_json

Key = Annotated[str, Field(min_length=1)]
FrameKey = tuple[str, int]
Model = TypeVar("Model", bound=BaseModel)


class EvaluationRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Clip(EvaluationRow):
    fps: PositiveFloat
    frame_count: PositiveInt


class Scope(EvaluationRow):
    match_id: Key
    target: Key
    clips: dict[Key, Clip]


class Observation(EvaluationRow):
    clip_id: Key
    frame_idx: NonNegativeInt
    track_id: Key


class FrameRange(EvaluationRow):
    clip_id: Key
    start_frame: NonNegativeInt
    end_frame: PositiveInt


class Visibility(FrameRange):
    # The player can be visible even if the upstream tracker produced no usable ID.
    track_ids: list[Key]


class EventPrediction(EvaluationRow):
    event_key: Key | None
    subject: Observation | None
    event_type: Key
    game_time_ms: NonNegativeInt | None
    on_timeline: bool


class EventTruth(EvaluationRow):
    event_key: Key
    subject: Observation | None
    event_type: Key
    game_time_ms: NonNegativeInt
    belongs_to_target: bool


class TrackingPredictions(Scope):
    observations: list[Observation]


class Predictions(TrackingPredictions):
    time_tolerance_ms: NonNegativeInt
    events: list[EventPrediction]


class TrackingTruth(Scope):
    visibility: list[Visibility]
    unreviewable: list[FrameRange] = Field(default_factory=list)


class Truth(TrackingTruth):
    events: list[EventTruth]


def _load_frozen(path: Path, expected: str, model: type[Model]) -> Model:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Frozen {model.__name__.lower()} hash mismatch: {path}")
    return model.model_validate_json(content)


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _check_frame(clips: dict[str, Clip], clip_id: str, frame: int) -> None:
    if clip_id not in clips or frame >= clips[clip_id].frame_count:
        raise ValueError(f"Frame outside frozen clip scope: {clip_id}/{frame}")


def _frames(clips: dict[str, Clip], span: FrameRange):
    _check_frame(clips, span.clip_id, span.end_frame - 1)
    if span.start_frame >= span.end_frame:
        raise ValueError(f"Empty or reversed visibility range: {span}")
    return ((span.clip_id, frame) for frame in range(span.start_frame, span.end_frame))


def _seconds(frames: set[FrameKey], clips: dict[str, Clip]) -> float:
    counts = Counter(clip for clip, _ in frames)
    return sum(counts[clip] / clips[clip].fps for clip in sorted(counts))


def _score_tracking(predictions: TrackingPredictions, truth: TrackingTruth) -> dict:
    visible: dict[FrameKey, set[str]] = defaultdict(set)
    for span in truth.visibility:
        for key in _frames(truth.clips, span):
            visible[key].update(span.track_ids)
    unknown = {key for span in truth.unreviewable for key in _frames(truth.clips, span)}
    if unknown.intersection(visible):
        raise ValueError("Visible target frames overlap unreviewable frames")

    correct, mixed, predicted = set(), set(), set()
    for obs in predictions.observations:
        _check_frame(truth.clips, obs.clip_id, obs.frame_idx)
        key = obs.clip_id, obs.frame_idx
        predicted.add(key)
        if key not in unknown:
            if obs.track_id in visible.get(key, ()):
                correct.add(key)
            else:
                mixed.add(key)

    visible_s = _seconds(set(visible), truth.clips)
    correct_s = _seconds(correct, truth.clips)
    mixed_s = _seconds(mixed, truth.clips)
    reviewed_s = _seconds(predicted - unknown, truth.clips)
    return {
        "visible_seconds": visible_s,
        "correct_seconds": correct_s,
        "missed_visible_seconds": _seconds(set(visible) - correct, truth.clips),
        "mixed_seconds": mixed_s,
        "mixed_and_correct_seconds": _seconds(correct & mixed, truth.clips),
        "unreviewable_output_seconds": _seconds(predicted & unknown, truth.clips),
        "reviewed_output_seconds": reviewed_s,
        "coverage": _ratio(correct_s, visible_s),
        "mixed_share_of_reviewed_output": _ratio(mixed_s, reviewed_s),
    }


def _score_events(predictions: Predictions, truth: Truth) -> tuple[dict, dict, list[dict]]:
    references = {event.event_key: event for event in truth.events}
    if len(references) != len(truth.events):
        raise ValueError("Duplicate canonical event keys in truth")
    for event in (*truth.events, *predictions.events):
        if event.subject is not None:
            subject = event.subject
            _check_frame(truth.clips, subject.clip_id, subject.frame_idx)

    targets = {key for key, event in references.items() if event.belongs_to_target}
    linked, correct = set(), set()
    timeline: list[dict] = []
    known_outputs: Counter[str] = Counter()
    clocks: list[int] = []
    for event in predictions.events:
        reference = references.get(event.event_key)
        correct_subject = reference is not None and (
            reference.subject is not None and event.subject == reference.subject
        )
        if correct_subject and reference.belongs_to_target:
            linked.add(reference.event_key)
        if not event.on_timeline:
            continue
        if event.game_time_ms is not None:
            clocks.append(event.game_time_ms)
        errors = []
        if reference is None:
            errors.append("unmatched_event")
        else:
            known_outputs[reference.event_key] += 1
            if not reference.belongs_to_target:
                errors.append("other_person_event")
            if not correct_subject:
                errors.append("wrong_or_missing_subject")
            if event.event_type != reference.event_type:
                errors.append("wrong_event_type")
            if event.game_time_ms is None or (
                abs(event.game_time_ms - reference.game_time_ms) > predictions.time_tolerance_ms
            ):
                errors.append("wrong_or_missing_time")
            if not errors:
                if reference.event_key in correct:
                    errors.append("duplicate_correct_event")
                correct.add(reference.event_key)
        timeline.append({**event.model_dump(exclude={"on_timeline"}), "errors": errors})

    error_counts = Counter(error for row in timeline for error in row["errors"])
    subject_score = {
        "target_events": len(targets),
        "correctly_linked_target_events": len(linked),
        "unlinked_target_event_keys": sorted(targets - linked),
        "coverage": _ratio(len(linked), len(targets)),
    }
    timeline_score = {
        "target_events": len(targets),
        "output_events": len(timeline),
        "correct_events": len(correct),
        "missed_target_event_keys": sorted(targets - known_outputs.keys()),
        "incorrect_target_event_keys": sorted((targets & known_outputs.keys()) - correct),
        "coverage": _ratio(len(correct), len(targets)),
        "precision": _ratio(len(correct), len(timeline)),
        "duplicate_rows": sum(count - 1 for count in known_outputs.values()),
        "rows_without_time": len(timeline) - len(clocks),
        "out_of_order_steps": sum(right < left for left, right in zip(clocks, clocks[1:])),
        "error_counts": dict(error_counts),
    }
    return subject_score, timeline_score, timeline


def score_frozen_player_timeline(
    predictions: Path,
    prediction_hash: str,
    truth: Path,
    truth_hash: str,
    output: Path,
    *,
    include_events: bool = False,
) -> dict:
    machine = _load_frozen(
        predictions, prediction_hash, Predictions if include_events else TrackingPredictions
    )
    review = _load_frozen(truth, truth_hash, Truth if include_events else TrackingTruth)
    if not machine.clips or (machine.match_id, machine.target, machine.clips) != (
        review.match_id,
        review.target,
        review.clips,
    ):
        raise ValueError("Prediction and truth must agree on match, target and clip scope")

    report = {
        "match_id": machine.match_id,
        "target": machine.target,
        "clip_count": len(machine.clips),
        "prediction_sha256": prediction_hash,
        "truth_sha256": truth_hash,
        "tracking": _score_tracking(machine, review),
    }
    if isinstance(machine, Predictions) and isinstance(review, Truth):
        subjects, timeline, rows = _score_events(machine, review)
        report.update(
            time_tolerance_ms=machine.time_tolerance_ms,
            event_subjects=subjects,
            timeline=timeline,
            timeline_rows=rows,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-sha256", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--truth-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-events", action="store_true", help="Score supplied event outputs")
    args = parser.parse_args()
    score_frozen_player_timeline(
        args.predictions,
        args.prediction_sha256,
        args.truth,
        args.truth_sha256,
        args.out,
        include_events=args.with_events,
    )


if __name__ == "__main__":
    main()
