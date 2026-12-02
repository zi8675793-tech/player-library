"""L2 switch layer: candidates in, one arbitrated change list out.

`split.py`, `gta_split.py` and `stitch.py` are candidate generators.  They may
disagree; this module is the only place that turns their evidence into an
accepted split or merge.  The policy is deliberately conservative:

* a split needs a jersey-number timeline conflict, a guarded physical jump,
  or appearance plus a two-sided role change;
* a merge is refused on a CONFIRMED team conflict or a jersey conflict;
* without team semantics, a stitch stays pending (the L2 "stitch after L1a"
  rule), unless the caller explicitly opts into legacy geometry-only merging.

Nothing here reads annotations or target labels.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SwitchKind = Literal["split", "merge"]
SwitchOutcome = Literal["accepted", "pending", "rejected"]


@dataclass(frozen=True)
class SwitchCandidate:
    """One split or merge proposal, normalized across all producers."""

    track_key: tuple[str, int]
    left_frame: int
    right_frame: int
    kind: SwitchKind
    sources: tuple[str, ...]
    score: float
    z: Mapping[str, float] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ("split", "merge"):
            raise ValueError("kind must be split or merge")
        if self.left_frame < 0 or self.right_frame < self.left_frame:
            raise ValueError("invalid switch frame range")
        if not self.sources:
            raise ValueError("a switch candidate needs at least one source")


@dataclass(frozen=True)
class SwitchDecision:
    candidate: SwitchCandidate
    outcome: SwitchOutcome
    rule: str
    reason: str


@dataclass(frozen=True)
class SwitchPolicy:
    """The single L2 arbitration policy.  Kept free of annotations and data paths."""

    name: str = "l2-canonical"
    version: str = "2026-12-02-number-evidence-hardening"
    min_split_score: float = 1.0
    min_merge_score: float = 0.8
    min_side_appearance_cosine: float = 0.30
    min_number_support: int = 2
    min_number_source: float = 0.5
    min_consistency_support: int = 2
    prefer_consistency_split: bool = False
    min_side_semantic_support: int = 2
    min_side_number_support: int = 3
    consistency_min_conflict_frames: int = 2
    consistency_min_conflict_fraction: float = 0.30
    consistency_drift_threshold: float = 0.75
    consistency_max_team_distance: float = 0.50
    consistency_min_number_confidence: float = 0.80
    consistency_min_dominant_support: int = 2
    min_cut_spacing_frames: int = 200
    physical_teleport_max_gap_frames: int = 2
    physical_teleport_min_distance_px: float = 240.0
    physical_teleport_max_distance_px: float = 420.0
    physical_gap_min_frames: int = 30
    physical_gap_max_frames: int = 60
    physical_gap_min_distance_px: float = 180.0
    physical_gap_max_distance_px: float = 300.0
    physical_max_iou: float = 0.05
    witness_min_gap_s: float = 3.0
    allow_appearance_only_split: bool = False
    allow_stitch_without_team: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SwitchArbiter:
    """Apply one policy to every candidate and expose only accepted switches."""

    def __init__(self, policy: SwitchPolicy | None = None) -> None:
        self.policy = policy or SwitchPolicy()

    def decide(self, candidate: SwitchCandidate) -> SwitchDecision:
        if candidate.kind == "split":
            return self._decide_split(candidate)
        return self._decide_merge(candidate)

    def arbitrate(self, candidates: Iterable[SwitchCandidate]) -> tuple[SwitchDecision, ...]:
        return tuple(self.decide(candidate) for candidate in candidates)

    def accepted(self, candidates: Iterable[SwitchCandidate]) -> tuple[SwitchCandidate, ...]:
        return tuple(
            decision.candidate
            for decision in self.arbitrate(candidates)
            if decision.outcome == "accepted"
        )

    def _decide_split(self, candidate: SwitchCandidate) -> SwitchDecision:
        evidence = candidate.evidence
        left_number = evidence.get("left_number")
        right_number = evidence.get("right_number")
        number_conflict = (
            left_number is not None and right_number is not None and left_number != right_number
        )
        number_support = int(evidence.get("ocr_support", 0) or 0)
        left_role = evidence.get("left_role")
        right_role = evidence.get("right_role")

        def known_label(value: Any) -> bool:
            return str(value or "").lower() not in {
                "",
                "none",
                "unknown",
                "unknown_role",
                "unknown_team",
            }

        left_role_name = str(left_role or "").lower()
        right_role_name = str(right_role or "").lower()
        role_change = bool(evidence.get("role_change")) or (
            known_label(left_role) and known_label(right_role) and left_role != right_role
        )
        # A referee/player hand-off is a role separation, not a player switch.
        role_separation = (
            role_change
            and "referee"
            in {
                left_role_name,
                right_role_name,
            }
            and "player" in {left_role_name, right_role_name}
        )
        left_team = evidence.get("left_team")
        right_team = evidence.get("right_team")
        team_change = known_label(left_team) and known_label(right_team) and left_team != right_team
        same_number = (
            left_number is not None and right_number is not None and left_number == right_number
        )
        app_cos = float(candidate.z.get("app_cosine", 0.0))
        physical = self._physical_split(evidence)

        if evidence.get("timeline_rescue") and not team_change and physical is None:
            # Number-timeline rescue has no spatial or appearance proof.  A
            # same-team number change alone is not enough: keep it as a
            # candidate, not a split, until physical or team evidence agrees.
            return SwitchDecision(
                candidate,
                "pending",
                "insufficient_confirmation",
                "number-timeline rescue on a same-team track needs physical evidence",
            )
        left_source = evidence.get("left_number_source")
        right_source = evidence.get("right_number_source")
        left_source = 1.0 if left_source is None else float(left_source)
        right_source = 1.0 if right_source is None else float(right_source)
        number_source = min(left_source, right_source)
        # 11 -> 2 is usually a clipped second digit, not a real jersey change.
        truncated_suffix = (
            left_number is not None
            and right_number is not None
            and (
                (left_number < 10 <= right_number and right_number % 10 == left_number)
                or (right_number < 10 <= left_number and left_number % 10 == right_number)
            )
        )
        if (
            number_conflict
            and number_support >= self.policy.min_number_support
            and number_source >= self.policy.min_number_source
            and not truncated_suffix
        ):
            return SwitchDecision(
                candidate,
                "accepted",
                "number_timeline",
                f"jersey timeline {left_number}->{right_number}, support={number_support}, "
                f"source={number_source:.2f}",
            )
        if physical is not None and not same_number:
            kind, gap, distance, iou = physical
            return SwitchDecision(
                candidate,
                "accepted",
                f"physical_{kind}",
                f"{kind} jump gap={gap}f, distance={distance:.1f}px, iou={iou:.2f}",
            )
        if candidate.sources == ("consistency",) and evidence.get("consistency_gate"):
            # Recount raw frame evidence using this policy, rather than trusting
            # producer flags or scores calculated under a different policy.
            frames = evidence.get("consistency_frames", ())
            conflict_frames = set(evidence.get("conflict_frames", ()))
            count = longest = consecutive = support = 0
            previous = None
            for frame in frames:
                drift = frame.get("drift")
                distance = frame.get("team_distance")
                streams = sum(
                    (
                        drift is not None and drift >= self.policy.consistency_drift_threshold,
                        distance is not None
                        and distance > self.policy.consistency_max_team_distance,
                        frame.get("number_conflict") is True
                        and (frame.get("number_confidence") or 0)
                        >= self.policy.consistency_min_number_confidence,
                    )
                )
                conflict = streams > 0
                count += conflict
                idx = frame["frame_idx"]
                consecutive = consecutive + 1 if conflict and previous == idx - 1 else int(conflict)
                longest = max(longest, consecutive)
                previous = idx
                if idx in conflict_frames:
                    support = max(support, streams)
            sustained = bool(frames) and (
                longest >= self.policy.consistency_min_conflict_frames
                or count >= self.policy.consistency_min_conflict_fraction * len(frames)
            )
            accepted = (
                not same_number
                and sustained
                and evidence.get("consistency_boundary_usable", False)
                and support >= self.policy.min_consistency_support
                and candidate.score >= self.policy.min_split_score
            )
            outcome: SwitchOutcome = "accepted" if accepted else "pending"
            side_reason = ""
            if self.policy.prefer_consistency_split:
                from app.features.segment_consistency import (
                    FrameConsistency,
                    boundary_side_support,
                    number_side_evidence,
                )

                raw = tuple(FrameConsistency(**frame) for frame in frames)
                run = tuple(f for f in raw if f.frame_idx in conflict_frames)
                semantic = any(
                    (
                        f.team_distance is not None
                        and f.team_distance > self.policy.consistency_max_team_distance
                    )
                    or (
                        f.number_conflict is True
                        and (f.number_confidence or 0)
                        >= self.policy.consistency_min_number_confidence
                    )
                    for f in run
                )
                internal = bool(raw and conflict_frames) and (
                    min(conflict_frames) > raw[0].frame_idx
                    and max(conflict_frames) < raw[-1].frame_idx
                )
                left_numbers, right_numbers = number_side_evidence(
                    raw, candidate.left_frame, candidate.right_frame, self.policy
                )
                shared_numbers = sorted(set(left_numbers.numbers) & set(right_numbers.numbers))
                number_class = (
                    left_number is not None
                    and right_number is not None
                    and left_number != right_number
                ) or (
                    left_numbers.dominant is not None
                    and right_numbers.dominant is not None
                    and left_numbers.dominant != right_numbers.dominant
                )
                if not semantic:
                    # Drift alone is tracker evidence, not a person hand-off.
                    # It may motivate head/tail trimming, never a split request.
                    outcome = "rejected"
                    side_reason = "drift_only_no_semantic_support; "
                elif same_number:
                    # The strict same-number veto survives the number evidence
                    # hardening: one jersey cannot be two people.
                    outcome = "pending"
                    side_reason = "same_number_veto; "
                elif shared_numbers:
                    # A jersey number that returns on the other side of the cut
                    # is an OCR oscillation, not a hand-off.  Hard-cutting it
                    # would turn one jersey into several identities.
                    outcome = "rejected"
                    side_reason = (
                        "number_oscillation_rejected: "
                        f"numbers {shared_numbers} appear on both sides; "
                    )
                elif number_class and (
                    min(left_numbers.support, right_numbers.support)
                    < self.policy.min_side_number_support
                ):
                    # A number-class cut needs real votes on both sides.  Thin
                    # evidence is rejected, not deferred: deferring would hold
                    # the whole segment forever on a single noisy reading.
                    outcome = "rejected"
                    side_reason = (
                        "insufficient_number_support: "
                        f"{left_numbers.support}/{right_numbers.support} strong frames "
                        f"< {self.policy.min_side_number_support}; "
                    )
                elif not internal:
                    # A one-sided boundary is an edge conflict: trimming, not a
                    # hard cut, is the only admissible action.
                    outcome = "rejected"
                    side_reason = "edge_conflict_needs_trim; "
                elif evidence.get("consistency_boundary_usable", False):
                    left, right = boundary_side_support(
                        raw, candidate.left_frame, candidate.right_frame
                    )
                    different = any(
                        a is not None and b is not None and a != b
                        for a, b in zip(left[2:], right[2:], strict=True)
                    )
                    accepted = (
                        not same_number
                        and sustained
                        and different
                        and min(left[0], right[0]) >= self.policy.min_side_semantic_support
                        and left[1]
                        and right[1]
                        and candidate.score >= self.policy.min_split_score
                    )
                    outcome = "accepted" if accepted else "pending"
                    side_reason = (
                        f"side_support={left[0]}/{right[0]}, self_consistent={left[1]}/{right[1]}; "
                    )
            return SwitchDecision(
                candidate,
                outcome,
                "within_segment_consistency",
                f"conflict_frames={count}/{len(frames)}, consecutive={longest}, "
                f"support={support}, same_number={same_number}; "
                f"{side_reason}"
                "unaccepted consistency proposals defer the whole segment",
            )
        if app_cos >= self.policy.min_side_appearance_cosine and role_separation:
            return SwitchDecision(
                candidate,
                "accepted",
                "role_separation",
                f"appearance cosine {app_cos:.3f} with player/referee role separation",
            )
        if app_cos >= self.policy.min_side_appearance_cosine and role_change:
            return SwitchDecision(
                candidate,
                "accepted",
                "appearance_semantics",
                f"appearance cosine {app_cos:.3f} with a two-sided role change",
            )
        if app_cos >= self.policy.min_side_appearance_cosine and team_change:
            # A team-only appearance change has no confirmed player-switch
            # evidence: on test10 all 16 such cuts were referees, sideline
            # drift, or occlusion.  Keep them pending until a number or a
            # guarded physical jump corroborates the identity hand-off.
            return SwitchDecision(
                candidate,
                "pending",
                "insufficient_confirmation",
                "team-only appearance change needs a number or physical jump",
            )
        if (
            self.policy.allow_appearance_only_split
            and candidate.score >= self.policy.min_split_score
        ):
            return SwitchDecision(
                candidate,
                "accepted",
                "appearance_legacy",
                "appearance-only split explicitly allowed by policy",
            )
        if number_conflict and number_support >= self.policy.min_number_support:
            reason = (
                "number conflict is a clipped suffix, not a jersey change"
                if truncated_suffix
                else f"number conflict needs main-box source (source={number_source:.2f})"
            )
            return SwitchDecision(candidate, "pending", "insufficient_confirmation", reason)
        return SwitchDecision(
            candidate,
            "pending",
            "insufficient_confirmation",
            "split needs a number conflict, a guarded physical jump, or appearance plus role change",
        )

    def _physical_split(self, evidence: Mapping[str, Any]) -> tuple[str, int, float, float] | None:
        """Return a guarded physical jump, or ``None`` when it is not decisive.

        Teleports are consecutive-frame jumps with no box overlap.  Gap splits
        have a real tracking gap.  Both use a distance band: tiny jumps are
        normal motion, while extreme jumps are more likely tracker errors than
        an identity hand-off, so they stay pending rather than creating a new
        identity.
        """
        kind = str(evidence.get("physical_kind") or "")
        gap = int(evidence.get("physical_gap_frames", 0) or 0)
        distance = float(evidence.get("physical_distance_px", 0.0) or 0.0)
        iou = float(evidence.get("physical_iou", 0.0) or 0.0)
        if not kind or iou > self.policy.physical_max_iou:
            return None
        if kind == "teleport":
            if gap > self.policy.physical_teleport_max_gap_frames:
                return None
            if not (
                self.policy.physical_teleport_min_distance_px
                <= distance
                <= self.policy.physical_teleport_max_distance_px
            ):
                return None
            return kind, gap, distance, iou
        if kind == "gap":
            if not (
                self.policy.physical_gap_min_frames <= gap <= self.policy.physical_gap_max_frames
            ):
                return None
            if not (
                self.policy.physical_gap_min_distance_px
                <= distance
                <= self.policy.physical_gap_max_distance_px
            ):
                return None
            return kind, gap, distance, iou
        return None

    def _decide_merge(self, candidate: SwitchCandidate) -> SwitchDecision:
        evidence = candidate.evidence
        if evidence.get("team_conflict") or evidence.get("number_conflict"):
            return SwitchDecision(
                candidate,
                "rejected",
                "hard_conflict",
                "CONFIRMED team conflict or jersey conflict forbids the merge",
            )
        team_known = bool(evidence.get("team_known", False))
        if not team_known and not self.policy.allow_stitch_without_team:
            return SwitchDecision(
                candidate,
                "pending",
                "semantics_not_ready",
                "stitch waits for L1a team semantics",
            )
        if not evidence.get("spatial_continuous", True):
            return SwitchDecision(
                candidate,
                "rejected",
                "spatial_discontinuity",
                "short track is not spatially continuous with the target",
            )
        if candidate.score < self.policy.min_merge_score:
            return SwitchDecision(
                candidate,
                "pending",
                "low_merge_score",
                f"merge score {candidate.score:.3f} below policy",
            )
        return SwitchDecision(
            candidate,
            "accepted",
            "geometry_and_semantics",
            "spatially continuous and compatible with team/number evidence",
        )


def split_candidate_from_consistency(
    consistency: Any,
    *,
    video_id: str,
    track_id: int,
    consistency_gate: bool = False,
) -> SwitchCandidate:
    """Normalize a sustained within-segment conflict, retaining its support.

    Support counts simultaneous independent streams (drift, colour, number),
    not repeated copies of one colour vote. The producer has already applied
    the two-consecutive-frames / 30%-of-observations proposal threshold.
    """
    return SwitchCandidate(
        track_key=(str(video_id), int(track_id)),
        left_frame=int(consistency.left_frame),
        right_frame=int(consistency.right_frame),
        kind="split",
        sources=("consistency",),
        score=float(consistency.support),
        z={"consistency_support": float(consistency.support)},
        evidence={
            "consistency_gate": consistency_gate,
            "consistency_frames": tuple(asdict(f) for f in consistency.frames),
            "consistency_support": int(consistency.support),
            "consistency_boundary_usable": bool(consistency.boundary_usable),
            "conflict_frames": tuple(consistency.conflict_frames),
            "consistency_triggers": tuple(consistency.triggers),
            "left_number": consistency.left_number,
            "right_number": consistency.right_number,
        },
    )


def split_candidate_from_change_point(
    change_point: Any,
    *,
    video_id: str,
    track_id: int,
    source: str = "split",
) -> SwitchCandidate:
    """Normalize a ``split.ChangePoint`` into the arbiter's language."""
    left_number = getattr(change_point, "left_number", None)
    right_number = getattr(change_point, "right_number", None)
    reason = str(getattr(change_point, "reason", "") or "")
    number_conflict = (
        left_number is not None and right_number is not None and left_number != right_number
    )
    d_cross = float(getattr(change_point, "d_cross", 0.0) or 0.0)
    app_cosine = max(0.0, 1.0 - d_cross)
    role_change = "role" in reason.lower()
    timeline_rescue = reason.startswith("number_timeline_rescue")
    score = 3.0 if number_conflict else (1.2 if app_cosine >= 0.30 else 0.4)
    if role_change:
        score += 0.4
    return SwitchCandidate(
        track_key=(str(video_id), int(track_id)),
        left_frame=int(getattr(change_point, "transition_start", 0)),
        right_frame=int(getattr(change_point, "transition_end", 0)),
        kind="split",
        sources=(source,),
        score=score,
        z={"app_cosine": app_cosine, "number": 1.0 if number_conflict else 0.0},
        evidence={
            "left_number": left_number,
            "right_number": right_number,
            "ocr_support": int(getattr(change_point, "ocr_support", 0) or 0),
            "left_number_source": (
                1.0
                if getattr(change_point, "left_number_source", None) is None
                else float(getattr(change_point, "left_number_source"))
            ),
            "right_number_source": (
                1.0
                if getattr(change_point, "right_number_source", None) is None
                else float(getattr(change_point, "right_number_source"))
            ),
            "left_role": getattr(change_point, "left_role", None),
            "right_role": getattr(change_point, "right_role", None),
            "left_team": getattr(change_point, "left_team", None),
            "right_team": getattr(change_point, "right_team", None),
            "role_change": role_change,
            "timeline_rescue": timeline_rescue,
            "reason": reason,
            "physical_kind": getattr(change_point, "physical_kind", ""),
            "physical_gap_frames": getattr(change_point, "physical_gap_frames", 0),
            "physical_distance_px": getattr(change_point, "physical_distance_px", 0.0),
            "physical_iou": getattr(change_point, "physical_iou", 0.0),
            "change_point": change_point,
        },
    )


def split_candidate_from_gta_plan(
    plan: Any,
    *,
    video_id: str,
    track_id: int,
) -> SwitchCandidate | None:
    """Normalize a verified ``GtaSwitchPlan``; deferred plans have no candidate."""
    change_point = getattr(plan, "change_point", None)
    if change_point is None or bool(getattr(plan, "deferred", False)):
        return None
    candidate = split_candidate_from_change_point(
        change_point, video_id=video_id, track_id=track_id, source="gta"
    )
    # GTA already verifies both sides; keep that as an explicit bonus rather
    # than letting it bypass the number/role rule.
    return SwitchCandidate(
        track_key=candidate.track_key,
        left_frame=candidate.left_frame,
        right_frame=candidate.right_frame,
        kind=candidate.kind,
        sources=("split", "gta"),
        score=candidate.score + 0.3,
        z=candidate.z,
        evidence={**candidate.evidence, "gta_verified": True},
    )


def merge_candidate_from_stitch(
    stitch: Any,
    *,
    video_id: str,
    team_known: bool,
    team_conflict: bool = False,
    number_conflict: bool = False,
) -> SwitchCandidate:
    """Normalize a ``stitch.StitchCandidate`` into a merge proposal."""
    gap = int(getattr(stitch, "gap_frames", 0))
    extrap = float(getattr(stitch, "extrap_norm_err", 0.0) or 0.0)
    same_frame_iou = float(getattr(stitch, "same_frame_iou", 0.0) or 0.0)
    score = max(0.0, 1.0 - extrap) + (0.2 if same_frame_iou >= 0.35 else 0.0)
    target = int(getattr(stitch, "target_track_id"))
    short = int(getattr(stitch, "short_track_id"))
    return SwitchCandidate(
        track_key=(str(video_id), target),
        left_frame=int(getattr(stitch, "reference_frame_idx", 0)),
        right_frame=int(getattr(stitch, "reference_frame_idx", 0)) + gap,
        kind="merge",
        sources=("stitch",),
        score=score,
        z={"same_frame_iou": same_frame_iou, "extrap_norm_err": extrap},
        evidence={
            "short_track_id": short,
            "target_track_id": target,
            "gap_frames": gap,
            "team_known": team_known,
            "team_conflict": team_conflict,
            "number_conflict": number_conflict,
            "spatial_continuous": extrap <= 0.30,
        },
    )
