"""Opt-in, label-free within-segment conflict proposals; missing evidence is neutral.

All thresholds come from the versioned SwitchPolicy. Team distance is total
variation from the dominant team's one-hot posterior. Consecutive means actual
video frames, not adjacent observations separated by a tracking gap.
Arbitration additionally requires corroborating streams, not just colour.
DriftScorer is injected explicitly; this module never creates a GPU backend.

Call split_track_observations(consistency_gate=True, consistency_context=ctx).
The caller must register ctx.pending_segment_ids with the matcher, and persist
ctx.audits, just as for TrimContext. No frozen segment fields are changed.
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
from app.features.switch_arbiter import (
    SwitchArbiter,
    SwitchPolicy,
    split_candidate_from_consistency,
)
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
class ConsistencyCandidate:
    left_frame: int
    right_frame: int
    conflict_frames: tuple[int, ...]
    support: int  # maximum simultaneous independent streams in the conflict run
    boundary_usable: bool
    triggers: tuple[str, ...]
    frames: tuple[FrameConsistency, ...]
    left_number: int | None = None
    right_number: int | None = None
    left_support_frames: int = 0
    right_support_frames: int = 0
    left_self_consistent: bool = False
    right_self_consistent: bool = False


@dataclass(frozen=True)
class ConsistencyResult:
    frames: tuple[FrameConsistency, ...]
    candidates: tuple[ConsistencyCandidate, ...]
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


def boundary_side_support(
    frames: tuple[FrameConsistency, ...],
    left: int,
    right: int,
) -> tuple[tuple[int, bool, int | None, int | None], ...]:
    """Count observed semantic support in the adjacent runs, never across a conflict.

    Unknown frames are neutral and do not count as support. A side containing
    contradictory strong team or number readings is not self-consistent; no
    majority vote is allowed to conceal a second person on that side.
    """
    split = next(i for i, f in enumerate(frames) if f.frame_idx == right)
    parts = []
    for indexes in (range(split - 1, -1, -1), range(split, len(frames))):
        part = []
        for i in indexes:
            if part and frames[i].conflict != part[-1].conflict:
                break
            part.append(frames[i])
        teams = [
            int(f.team_posterior[1] > f.team_posterior[0])
            for f in part
            if f.team_posterior is not None and f.team_posterior[0] != f.team_posterior[1]
        ]
        numbers = [f.number for f in part if f.number is not None]
        consistent = bool(teams or numbers) and len(set(teams)) <= 1 and len(set(numbers)) <= 1
        support = len(
            {
                f.frame_idx
                for f in part
                if f.number is not None
                or (f.team_posterior is not None and f.team_posterior[0] != f.team_posterior[1])
            }
        )
        parts.append(
            (
                support,
                consistent,
                teams[0] if teams and len(set(teams)) == 1 else None,
                numbers[0] if numbers and len(set(numbers)) == 1 else None,
            )
        )
    return tuple(parts)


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
    """Return one evidence triple per observation and unaccepted cut proposals.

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
    fraction_trigger = count >= policy.consistency_min_conflict_fraction * len(frames)
    candidates = {}
    if longest >= policy.consistency_min_conflict_frames or fraction_trigger:
        start = 0
        while start < len(frames):
            if not evidence[start].conflict:
                start += 1
                continue
            stop = start + 1
            while stop < len(frames) and evidence[stop].conflict:
                stop += 1
            run = evidence[start:stop]
            run_consecutive = streak = 1
            for a, b in zip(run, run[1:]):
                streak = streak + 1 if b.frame_idx == a.frame_idx + 1 else 1
                run_consecutive = max(run_consecutive, streak)
            if fraction_trigger or run_consecutive >= policy.consistency_min_conflict_frames:
                semantic_run = any(
                    "team_colour" in f.reasons or "jersey_number" in f.reasons for f in run
                )
                if policy.prefer_consistency_split and not semantic_run:
                    # Drift-only conflicts are tracker evidence, not proof of a
                    # person hand-off.  They may justify the separate head/tail
                    # trim pass, never a split request that would defer the
                    # whole segment.
                    start = stop
                    continue
                boundaries = []
                if start:
                    boundaries.append((frames[start - 1], frames[start]))
                if stop < len(frames):
                    boundaries.append((frames[stop - 1], frames[stop]))
                usable = bool(boundaries)
                triggers = tuple(
                    name
                    for name, active in (
                        (
                            "consecutive_frames",
                            run_consecutive >= policy.consistency_min_conflict_frames,
                        ),
                        ("conflict_fraction", fraction_trigger),
                    )
                    if active
                )

                def number_vote(part):
                    return _dominant(
                        Counter(f.number for f in part if f.number is not None), policy
                    )

                for left, right in boundaries or [(frames[0], frames[-1])]:
                    left_side, right_side = (
                        (evidence[:start], run)
                        if start and right == frames[start]
                        else (run, evidence[stop:])
                    )
                    sides = (
                        boundary_side_support(tuple(evidence), left, right)
                        if usable
                        else ((0, False, None, None), (0, False, None, None))
                    )
                    candidates[left, right] = ConsistencyCandidate(
                        left,
                        right,
                        tuple(f.frame_idx for f in run),
                        max(len(f.reasons) for f in run),
                        usable,
                        triggers,
                        tuple(evidence),
                        number_vote(left_side),
                        number_vote(right_side),
                        sides[0][0],
                        sides[1][0],
                        sides[0][1],
                        sides[1][1],
                    )
            start = stop
    return ConsistencyResult(
        tuple(evidence), tuple(candidates.values()), count, longest, dominant_team, dominant_number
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
    arbiter: SwitchArbiter = field(default_factory=SwitchArbiter)
    audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_segment_ids: set[str] = field(default_factory=set)

    def apply(self, rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        from app.features.split import ChangePoint, split_track_observations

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
            policy=self.arbiter.policy,
        )
        decisions = self.arbiter.arbitrate(
            split_candidate_from_consistency(
                c, video_id=segment.video_id, track_id=segment.local_track_id, consistency_gate=True
            )
            for c in result.candidates
        )
        status = "unchanged"
        children = [rows]
        accepted = [d for d in decisions if d.outcome == "accepted"]
        pending = [d for d in decisions if d.outcome == "pending"]
        if self.arbiter.policy.prefer_consistency_split:
            if accepted:
                cuts = [
                    ChangePoint(
                        c.left_frame,
                        c.right_frame,
                        c.left_frame,
                        c.right_frame,
                        0,
                        0,
                        0,
                        0,
                        0,
                        reason="within_segment_consistency",
                    )
                    for c in (d.candidate for d in accepted)
                ]
                children = split_track_observations(rows, cuts)
                status = "split"
                # Unresolved evidence defers only the child that contains it;
                # rejected edge/drift proposals never cancel a supported cut.
                unresolved = {f for d in pending for f in d.candidate.evidence["conflict_frames"]}
                for child in children:
                    if any(r["frame_idx"] in unresolved for r in child):
                        self.pending_segment_ids.add(segment_from_rows(child).segment_id)
            elif pending:
                status = "pending"
                self.pending_segment_ids.add(segment.segment_id)
        elif decisions and any(d.outcome != "accepted" for d in decisions):
            status = "pending"
            self.pending_segment_ids.add(segment.segment_id)
        elif decisions:
            cuts = [
                ChangePoint(
                    c.left_frame,
                    c.right_frame,
                    c.left_frame,
                    c.right_frame,
                    0,
                    0,
                    0,
                    0,
                    0,
                    reason="within_segment_consistency",
                )
                for c in (d.candidate for d in accepted)
            ]
            children = split_track_observations(rows, cuts)
            status = "split"
        self.audits[segment.segment_id] = {
            "version": "segment-consistency-v1",
            "source_segment_id": segment.segment_id,
            "status": status,
            "policy_sha256": self.arbiter.policy.sha256(),
            "policy": self.arbiter.policy.to_dict(),
            "evidence": asdict(result),
            "decisions": [asdict(d) for d in decisions],
            "children": [[child[0]["frame_idx"], child[-1]["frame_idx"]] for child in children],
        }
        return children
