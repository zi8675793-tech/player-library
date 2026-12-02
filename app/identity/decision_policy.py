"""One policy object for the unified decision layer.

Every legacy gate keeps its own constants (0.25 / 0.18 / 0.04 / 0.0005, the
0.025 / 0.045 / 0.012 / 0.11 / 0.06 special cases, the consolidation margin).
The unified layer replaces all of them with one score and three cut points:

* accept a match at ``S >= 1.5`` with ``S - S2 >= 0.7``;
* start a new identity only when every candidate scores ``<= -0.5`` and the
  independent-witness rule passes;
* everything else is ``pending`` and is re-evaluated on the next revision.

``mode`` is the rollback switch.  It defaults to ``legacy`` so importing this
module never changes a running pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum


class DecisionMode(StrEnum):
    LEGACY = "legacy"
    UNIFIED = "unified"


@dataclass(frozen=True)
class DecisionPolicy:
    mode: DecisionMode = DecisionMode.LEGACY

    accept: float = 1.5
    margin: float = 0.7
    reject: float = -0.5

    appearance_weight: float = 1.0
    appearance_cap: float = 1.10
    appearance_floor: float = -2.0

    number_weight: float = 1.0
    number_same: float = 3.0
    number_other: float = -6.0
    number_high_conf: float = 0.9

    team_weight: float = 0.6
    team_confirmed_agree: float = 0.8
    team_probable_agree: float = 0.4
    team_probable_conflict: float = -0.8
    team_confirmed_conflict: float = -3.0

    role_weight: float = 0.4
    role_agree: float = 0.3
    role_conflict: float = -0.3

    context_weight: float = 0.3
    same_clip_bonus: float = 0.1
    cross_clip_bonus: float = 0.2
    long_gap_penalty: float = -0.2
    long_gap_s: float = 30.0
    short_segment_s: float = 0.3
    short_segment_penalty: float = -0.5

    new_requires_witnesses: int = 2

    # A new identity must be enrolable, not merely unlike every active profile.
    # Either a high-confidence jersey number, or a clean enough appearance view.
    new_number_conf: float = 0.9
    new_min_appearance_quality: float = 0.55
    new_min_crops: int = 3
    new_min_duration_s: float = 0.5

    def __post_init__(self) -> None:
        if self.margin <= 0:
            raise ValueError("margin must be positive")
        if self.reject >= self.accept:
            raise ValueError("reject must sit below accept")
        if (
            self.appearance_cap
            + self.context_weight * max(self.same_clip_bonus, self.cross_clip_bonus)
            >= self.accept
        ):
            raise ValueError("an appearance-only match must stay below the accept line")
        if self.appearance_floor > self.appearance_cap:
            raise ValueError("appearance floor must not exceed the cap")

    @property
    def unified(self) -> bool:
        return self.mode is DecisionMode.UNIFIED


DEFAULT_POLICY = DecisionPolicy()
UNIFIED_POLICY = DecisionPolicy(mode=DecisionMode.UNIFIED)


def current_policy() -> DecisionPolicy:
    """Read ``PLAYER_LIBRARY_DECISION_MODE``; unknown values fail loudly."""
    raw = os.environ.get("PLAYER_LIBRARY_DECISION_MODE", DecisionMode.LEGACY.value)
    try:
        mode = DecisionMode(raw.strip().lower())
    except ValueError as error:
        raise ValueError(f"unsupported decision mode: {raw!r}") from error
    return DecisionPolicy(mode=mode)
