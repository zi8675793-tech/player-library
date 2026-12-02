"""Bridge legacy bare team/role labels to L0 ``ScoredLabel`` evidence.

The frozen matchers exchanged ``dict[str, str]`` label maps and treated every
label as equally true.  A bare label cannot say whether a per-match team model
collapsed, so promoting it to ``CONFIRMED`` would fabricate evidence.  This
module is the single, disk-free place that translates:

* ``teams`` / ``roles`` (``dict[str, str]``), and
* a ``MatchTeamModel``'s ``collapsed`` / ``reliability``,

into the ``segment_evidence`` vocabulary.  The downgrade rule is exactly the
ADR §6 table: a confirmed label from a collapsed or low-reliability model is
softened to ``PROBABLE`` with ``p = reliability``.  Without model information a
label stays ``UNKNOWN`` (weight zero); it is never promoted to ``CONFIRMED``.

The functions are pure: no filesystem, database or label files are read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from app.features.segment_evidence import (
    ScoredLabel,
    State,
    soften,
    unknown_label,
)

__all__ = [
    "BridgeLabels",
    "NEUTRAL_ROLE_LABELS",
    "NEUTRAL_TEAM_LABELS",
    "RELIABILITY_THRESHOLD",
    "TeamModelLike",
    "build_state_labels",
    "is_neutral_role_label",
    "is_neutral_team_label",
    "role_scored_label",
    "team_scored_label",
]

# A model below this reliability is treated as downgraded even if it did not
# flag itself as collapsed (ADR §6: collapse or reliability < 0.5).
RELIABILITY_THRESHOLD = 0.5

NEUTRAL_TEAM_LABELS = frozenset({"", "UNKNOWN", "NONE", "UNKNOWN_TEAM"})
NEUTRAL_ROLE_LABELS = frozenset({"", "UNKNOWN", "NONE", "UNKNOWN_ROLE"})


class TeamModelLike(Protocol):
    """Structural type for the only two model fields this bridge consumes."""

    collapsed: bool
    reliability: float


@dataclass(frozen=True, slots=True)
class BridgeLabels:
    """Per-segment L0 labels converted from the legacy label maps."""

    teams: dict[str, ScoredLabel]
    roles: dict[str, ScoredLabel]


def _normalized(raw_label: Any) -> str:
    return str(raw_label or "").strip().upper()


def is_neutral_team_label(raw_label: Any) -> bool:
    return _normalized(raw_label) in NEUTRAL_TEAM_LABELS


def is_neutral_role_label(raw_label: Any) -> bool:
    return _normalized(raw_label) in NEUTRAL_ROLE_LABELS


def _model_state(model: TeamModelLike | None) -> tuple[bool, float] | None:
    """Return (collapsed, reliability) or None when no model information exists."""
    if model is None:
        return None
    collapsed = bool(getattr(model, "collapsed", False))
    reliability = float(getattr(model, "reliability", 0.0))
    if not 0.0 <= reliability <= 1.0:
        reliability = min(1.0, max(0.0, reliability))
    return collapsed, reliability


def team_scored_label(raw_label: Any, model: TeamModelLike | None) -> ScoredLabel:
    """Convert one legacy team label into a ``ScoredLabel``.

    * neutral label -> ``UNKNOWN``;
    * no model information -> ``UNKNOWN`` (never a fabricated ``CONFIRMED``);
    * collapsed or ``reliability < RELIABILITY_THRESHOLD`` -> ``PROBABLE`` with
      ``p = reliability`` via :func:`segment_evidence.soften`;
    * otherwise -> ``CONFIRMED``.
    """
    if is_neutral_team_label(raw_label):
        return unknown_label("team")
    state = _model_state(model)
    if state is None:
        return unknown_label("no_team_model")
    collapsed, reliability = state
    confirmed = ScoredLabel(
        label=_normalized(raw_label),
        p=1.0,
        state=State.CONFIRMED,
        reason="team_model",
    )
    if collapsed or reliability < RELIABILITY_THRESHOLD:
        reason = "team_model_collapsed" if collapsed else "team_model_low_reliability"
        return soften(confirmed, reliability, reason)
    return confirmed


def role_scored_label(
    raw_label: Any,
    reliability: float | None = None,
) -> ScoredLabel:
    """Convert one legacy role label into a ``ScoredLabel``.

    Roles carry no ``MatchTeamModel``; without an explicit reliability the
    conversion stays ``UNKNOWN`` rather than inventing ``CONFIRMED``.  A caller
    that does have a calibrated role reliability gets the same downgrade rule as
    teams.
    """
    if is_neutral_role_label(raw_label):
        return unknown_label("role")
    if reliability is None:
        return unknown_label("no_role_model")
    value = min(1.0, max(0.0, float(reliability)))
    confirmed = ScoredLabel(
        label=_normalized(raw_label).lower(),
        p=1.0,
        state=State.CONFIRMED,
        reason="role_model",
    )
    if value < RELIABILITY_THRESHOLD:
        return soften(confirmed, value, "role_model_low_reliability")
    return confirmed


def _reliability_for(
    segment_id: str,
    reliability: Mapping[str, float] | float | None,
) -> float | None:
    if reliability is None:
        return None
    if isinstance(reliability, Mapping):
        return reliability.get(segment_id)
    return float(reliability)


def build_state_labels(
    teams: Mapping[str, str],
    roles: Mapping[str, str] | None = None,
    *,
    team_model: TeamModelLike | None = None,
    role_reliability: Mapping[str, float] | float | None = None,
) -> BridgeLabels:
    """Translate whole label maps, preserving one entry per input segment."""
    team_labels = {sid: team_scored_label(label, team_model) for sid, label in teams.items()}
    role_labels: dict[str, ScoredLabel] = {}
    for sid, label in (roles or {}).items():
        role_labels[sid] = role_scored_label(label, _reliability_for(sid, role_reliability))
    return BridgeLabels(teams=team_labels, roles=role_labels)
