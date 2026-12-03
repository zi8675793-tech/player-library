"""Opt-in, label-free within-segment analysis; missing evidence is neutral.

All report thresholds come from the versioned SwitchPolicy. Team distance is
relative to the dominant team's one-hot posterior. Consecutive means actual
video frames, not adjacent observations separated by a tracking gap.
DriftScorer is injected explicitly; this module never creates a GPU backend.

The context only records audits. Entry points persist them through
bind_consistency_audits in the same immutable transaction mechanism as trim
audits. Analysis cannot split, defer, relabel, or change matcher eligibility.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.features.dual_stream import TrackletSegment
from app.features.jersey_number import JerseyNumberPrediction
from app.features.jersey_team import (
    MatchTeamModel,
    classify_team_from_observations,
    extract_garment_observation,
)
from app.features.segment_trim import segment_from_rows
from app.features.switch_arbiter import SwitchPolicy
from app.features.track_drift import (
    CropInput,
    DriftScorer,
    FrameCrop,
    confidence,
    pixel_box,
    validate_frames,
)


@dataclass(frozen=True)
class FrameConsistency:
    frame_idx: int
    drift: float | None
    team_posterior: tuple[float, float] | None
    team_distance: float | None
    number: int | None
    number_confidence: float | None
    number_conflict: bool | None
    conflict: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ConsistencyResult:
    frames: tuple[FrameConsistency, ...]
    triggers: tuple[str, ...]
    conflict_count: int
    max_consecutive: int
    dominant_team: int | None
    dominant_number: int | None


def _body_rgb(crop: CropInput) -> np.ndarray:
    value = crop.image if isinstance(crop, FrameCrop) else crop
    if isinstance(value, np.ndarray):
        image = value
    else:
        with Image.open(value) as source:
            image = np.array(source.convert("RGB"))
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Consistency crops must be nonempty uint8 RGB images")
    if isinstance(crop, FrameCrop):
        x1, y1, x2, y2 = pixel_box(crop.box_xyxy, image.shape)
        image = image[y1:y2, x1:x2]
    return image


def _dominant(votes: Counter, policy: SwitchPolicy) -> int | None:
    leaders = votes.most_common(2)
    if not leaders or leaders[0][1] < policy.consistency_min_dominant_support:
        return None
    if len(leaders) > 1 and leaders[0][1] == leaders[1][1]:
        return None
    return leaders[0][0]


def analyze_segment_consistency(
    segment: TrackletSegment,
    crops: Mapping[int, CropInput],
    *,
    drift_scorer: DriftScorer | None = None,
    drift_scores: Mapping[int, float] | None = None,
    team_model: MatchTeamModel | None = None,
    team_posteriors: Mapping[int, tuple[float, float]] | None = None,
    jersey_extractor: Any = None,
    number_readings: Mapping[int, JerseyNumberPrediction] | None = None,
    policy: SwitchPolicy | None = None,
) -> ConsistencyResult:
    """Return per-observation evidence and conflict statistics, without decisions.

    Sparse crops/readings leave the other frames unknown. With a DriftScorer,
    crops must cover every observation, following its existing RGB protocol.
    Optional posterior/number maps are machine evidence, never human seeds.
    """
    policy = policy or SwitchPolicy()
    frames = [o.frame_idx for o in segment.observations]
    validate_frames(segment, dict.fromkeys(frames))
    for values in (crops, drift_scores, team_posteriors, number_readings):
        if values is not None and not set(values) <= set(frames):
            raise ValueError("Consistency evidence contains frames outside the segment")
    if drift_scorer is not None and drift_scores:
        raise ValueError("Choose a drift scorer or precomputed scores, not both")
    drift = dict(drift_scores or {})
    if drift_scorer is not None:
        validate_frames(segment, crops)
        scores = drift_scorer.score(segment, crops)
        if len(scores) != len(frames):
            raise ValueError("Drift score count must equal observation count")
        drift = dict(zip(frames, scores, strict=True))
    drift = {f: confidence(v) for f, v in drift.items()}
    posteriors = dict(team_posteriors or {})
    numbers = dict(number_readings or {})
    for obs in segment.observations:
        f = obs.frame_idx
        if f not in crops:
            continue
        if (team_posteriors is None and team_model is not None) or (
            number_readings is None and jersey_extractor is not None
        ):
            rgb = _body_rgb(crops[f])
            if team_posteriors is None and team_model is not None:
                garment = extract_garment_observation(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    frame_idx=f,
                    quality=obs.confidence,
                )
                team = classify_team_from_observations(
                    team_model, [garment] if garment is not None else []
                )
                if team.team in team_model.labels:
                    p = max(0.5, team.confidence)
                    posteriors[f] = (p, 1 - p) if team.team == team_model.labels[0] else (1 - p, p)
            if number_readings is None and jersey_extractor is not None:
                numbers[f] = jersey_extractor.extract(rgb)
    team_votes: Counter = Counter()
    for f, pair in posteriors.items():
        if len(pair) != 2:
            raise ValueError("Team posterior must have two probabilities")
        a, b = (confidence(p) for p in pair)
        if not np.isclose(a + b, 1.0, atol=1e-8, rtol=0):
            raise ValueError("Team posterior must sum to one")
        posteriors[f] = (a, b)
        if a != b:
            team_votes[int(b > a)] += 1
    dominant_team = _dominant(team_votes, policy)
    strong_numbers = {
        f: p.number
        for f, p in numbers.items()
        if p.number is not None
        and p.legible
        and confidence(p.confidence) >= policy.consistency_min_number_confidence
    }
    dominant_number = _dominant(Counter(strong_numbers.values()), policy)
    evidence = []
    longest = consecutive = 0
    for i, f in enumerate(frames):
        score, posterior = drift.get(f), posteriors.get(f)
        distance = (
            1 - posterior[dominant_team]
            if posterior is not None and dominant_team is not None
            else None
        )
        number = strong_numbers.get(f)
        number_conflict = (
            number != dominant_number
            if number is not None and dominant_number is not None
            else None
        )
        reasons = tuple(
            name
            for name, conflict in (
                ("track_drift", score is not None and score >= policy.consistency_drift_threshold),
                (
                    "team_colour",
                    distance is not None and distance > policy.consistency_max_team_distance,
                ),
                ("jersey_number", number_conflict is True),
            )
            if conflict
        )
        evidence.append(
            FrameConsistency(
                f,
                score,
                posterior,
                distance,
                number,
                confidence(numbers[f].confidence) if f in numbers else None,
                number_conflict,
                bool(reasons),
                reasons,
            )
        )
        consecutive = (
            consecutive + 1 if reasons and i and f == frames[i - 1] + 1 else int(bool(reasons))
        )
        longest = max(longest, consecutive)
    count = sum(f.conflict for f in evidence)
    triggers = tuple(
        name
        for name, active in (
            ("consecutive_frames", longest >= policy.consistency_min_conflict_frames),
            (
                "conflict_fraction",
                bool(frames) and count >= policy.consistency_min_conflict_fraction * len(frames),
            ),
        )
        if active
    )
    return ConsistencyResult(
        tuple(evidence), triggers, count, longest, dominant_team, dominant_number
    )


@dataclass
class ConsistencyContext:
    scorer: DriftScorer | None = None
    crops: Mapping[int, CropInput] = field(default_factory=dict)
    drift: Mapping[int, float] = field(default_factory=dict)
    team_model: MatchTeamModel | None = None
    team_posteriors: Mapping[int, tuple[float, float]] | None = None
    number_readings: Mapping[int, JerseyNumberPrediction] | None = None
    jersey_extractor: Any = None
    policy: SwitchPolicy = field(default_factory=SwitchPolicy)
    audits: dict[str, dict[str, Any]] = field(default_factory=dict)

    def analyze(self, rows: list[dict[str, Any]]) -> None:
        """Record evidence for one source segment; never return replacement children."""
        segment = segment_from_rows(rows)
        frames = {o.frame_idx for o in segment.observations}

        def subset(values):
            return {f: v for f, v in values.items() if f in frames} if values is not None else None

        result = analyze_segment_consistency(
            segment,
            subset(self.crops),
            drift_scorer=self.scorer,
            drift_scores=subset(self.drift),
            team_model=self.team_model,
            team_posteriors=subset(self.team_posteriors),
            number_readings=subset(self.number_readings),
            jersey_extractor=self.jersey_extractor,
            policy=self.policy,
        )
        self.audits[segment.segment_id] = {
            "version": "segment-consistency-v2-report-only",
            "source_segment_id": segment.segment_id,
            "status": "report_only",
            "policy_sha256": self.policy.sha256(),
            "policy": self.policy.to_dict(),
            "evidence": asdict(result),
        }
