"""The single run profile for matching and segmentation entry points.

The repository accumulated several "almost the same" matcher presets: the class
default, the four-dataset baseline, the 162-clip strict eval, the full rebuild and
the workflow fallback.  This module freezes one profile and a sha256 over its
canonical JSON so a run cannot silently differ from the one it claims to use.

`recover_short_overlaps=True` is locked to the current L0/L1 segment set.  P3
will move stitching into `SwitchPolicy`; until then, changing it changes every
segment ID and requires rebuilding L0/L1.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

PROFILE_NAME = "canonical-d"
PROFILE_VERSION = "2026-12-03"


@dataclass(frozen=True)
class RunProfile:
    """One auditable profile shared by real batches, ingest, eval and rebuild."""

    name: str
    version: str
    appearance_backend: str
    ocr_backend: str
    gta_split: bool
    role_team_admission: bool
    recover_short_overlaps: bool
    distance_threshold: float
    competitive_margin: float
    min_quality: float
    min_prototype_weight: float
    max_prototypes: int
    high_confidence_distance: float
    high_confidence_margin: float
    require_dual_witness: bool
    witness_min_gap_s: float
    require_team_for_jersey_discount: bool
    state_aware_team_rules: bool

    def matcher_kwargs(self) -> dict[str, Any]:
        """Keyword arguments accepted by ``IncrementalMatcher``."""
        return {
            "distance_threshold": self.distance_threshold,
            "competitive_margin": self.competitive_margin,
            "min_quality": self.min_quality,
            "min_prototype_weight": self.min_prototype_weight,
            "max_prototypes": self.max_prototypes,
            "high_confidence_distance": self.high_confidence_distance,
            "high_confidence_margin": self.high_confidence_margin,
            "require_dual_witness": self.require_dual_witness,
            "witness_min_gap_s": self.witness_min_gap_s,
            "require_team_for_jersey_discount": self.require_team_for_jersey_discount,
            "state_aware_team_rules": self.state_aware_team_rules,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def canonical_profile() -> RunProfile:
    """The only profile a new run should use.

    Values are the former full-162 rebuild profile: 768 semantic view, 12
    prototypes, permissive high-confidence margin plus dual witnesses, and team
    gating for jersey discounts.  ``recover_short_overlaps`` stays True because
    the current L0/L1 revision 164 was built on those segment boundaries.
    """
    return RunProfile(
        name=PROFILE_NAME,
        version=PROFILE_VERSION,
        appearance_backend="vit",
        ocr_backend="ebqwen",
        gta_split=True,
        role_team_admission=True,
        recover_short_overlaps=True,
        distance_threshold=0.25,
        competitive_margin=0.04,
        min_quality=0.5,
        min_prototype_weight=0.1,
        max_prototypes=12,
        high_confidence_distance=0.18,
        high_confidence_margin=0.0005,
        require_dual_witness=True,
        witness_min_gap_s=3.0,
        require_team_for_jersey_discount=True,
        state_aware_team_rules=False,
    )


def profile_sha256(profile: RunProfile | None = None) -> str:
    return (profile or canonical_profile()).sha256()
