"""L0 evidence ledger: one immutable, shared record per segment.

The old decision layer asked "is this the same person?" five times with five
separate binary gates, and every gate treated "unknown" as "no".  This module
fixes the vocabulary before any gate is rewritten:

* ``CONFIRMED`` — direct, checkable evidence (a legible jersey number, a
  confirmed team);
* ``PROBABLE`` — model evidence with a reliability, usable but downgradable;
* ``UNKNOWN`` — no evidence; weight zero, never a negative;
* ``CONTRADICTED`` — checkable evidence against, the only state allowed to veto,
  and it must carry the pair that produced it.

``SegmentEvidence`` is deliberately a frozen dataclass: a revision produces a
new record instead of mutating one, so a later contradiction can reopen a
decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class State(StrEnum):
    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"


@dataclass(frozen=True)
class ScoredLabel:
    """A name plus its evidence state; ``p`` is reliability, not a verdict."""

    label: str
    p: float
    state: State
    support: int = 0
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.label or not isinstance(self.label, str):
            raise ValueError("label must be a nonempty string")
        if not 0.0 <= float(self.p) <= 1.0:
            raise ValueError("p must lie in [0, 1]")
        if self.support < 0:
            raise ValueError("support must be non-negative")
        if self.state is State.UNKNOWN and self.label not in {"unknown", "UNKNOWN"}:
            raise ValueError("UNKNOWN state must use the neutral 'unknown' label")


def unknown_label(field_name: str = "") -> ScoredLabel:
    return ScoredLabel(label="unknown", p=0.0, state=State.UNKNOWN, reason=field_name)


def effective_weight(label: ScoredLabel) -> float:
    """Weight in a score: unknown is no evidence, contradicted is not evidence either."""
    if label.state is State.UNKNOWN or label.state is State.CONTRADICTED:
        return 0.0
    if label.state is State.CONFIRMED:
        return 1.0
    return float(label.p)


def soften(label: ScoredLabel, reliability: float, reason: str) -> ScoredLabel:
    """Degrade a confirmed label when its supporting model collapses.

    The plan's collapse rule is "CONFIRMED -> PROBABLE, weight times
    reliability"; this is the single place that encodes it.
    """
    if not 0.0 <= reliability <= 1.0:
        raise ValueError("reliability must lie in [0, 1]")
    if label.state is not State.CONFIRMED:
        return label
    return ScoredLabel(
        label=label.label,
        p=float(label.p) * reliability,
        state=State.PROBABLE,
        support=label.support,
        reason=reason,
    )


def carries_veto(label: ScoredLabel, *, rule: str = "") -> bool:
    """Only CONTRADICTED may hard-reject, and only with a checkable reason."""
    if label.state is not State.CONTRADICTED:
        return False
    return bool(label.reason or rule)


@dataclass(frozen=True)
class SegmentEvidence:
    """One segment's complete evidence packet, shared by every decision layer."""

    segment_id: str
    video_id: str
    t0: float
    t1: float
    appearance_768: np.ndarray
    appearance_512: np.ndarray
    quality: float
    n_crops: int
    jersey_votes: dict[int, float] = field(default_factory=dict)
    jersey_number: int | None = None
    jersey_conf: float = 0.0
    role: tuple[ScoredLabel, ...] = ()
    team: tuple[ScoredLabel, ...] = ()
    on_court: ScoredLabel = field(default_factory=unknown_label)
    palette: dict[str, float] = field(default_factory=dict)
    track: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.t1 < self.t0:
            raise ValueError("t1 must not precede t0")
        if self.n_crops < 0:
            raise ValueError("n_crops must be non-negative")
        if self.jersey_number is not None and not 0 <= int(self.jersey_number) <= 99:
            raise ValueError("jersey_number must lie in [0, 99]")
        if not 0.0 <= float(self.jersey_conf) <= 1.0:
            raise ValueError("jersey_conf must lie in [0, 1]")
        for name, vector in (
            ("appearance_768", self.appearance_768),
            ("appearance_512", self.appearance_512),
        ):
            array = np.asarray(vector)
            if array.ndim != 1 or not np.isfinite(array).all():
                raise ValueError(f"{name} must be a finite 1D vector")
        object.__setattr__(self, "role", tuple(self.role))
        object.__setattr__(self, "team", tuple(self.team))

    @property
    def duration(self) -> float:
        return float(self.t1 - self.t0)

    def label(self, family: str) -> ScoredLabel:
        """Top label of ``role``/``team``; UNKNOWN when the family is empty."""
        candidates = getattr(self, family)
        if not candidates:
            return unknown_label(family)
        return max(candidates, key=effective_weight)


def neutral_role(evidence: SegmentEvidence) -> ScoredLabel:
    """Role used by scoring: an unconfirmed non-player is a low-prior player, not a ban."""
    role = evidence.label("role")
    if role.state is State.UNKNOWN:
        return ScoredLabel("player", 0.2, State.PROBABLE, reason="unknown_role_low_prior")
    return role
