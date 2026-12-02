"""Canonical run profile tests: one set of values, one stable sha."""

from __future__ import annotations

from dataclasses import replace

from app.features.run_profile import canonical_profile, profile_sha256
from app.identity.matching import IncrementalMatcher


def test_canonical_profile_is_the_locked_rebuild_profile():
    profile = canonical_profile()
    assert profile.name == "canonical-d"
    assert profile.appearance_backend == "vit"
    assert profile.ocr_backend == "ebqwen"
    assert profile.gta_split is True
    assert profile.role_team_admission is True
    assert profile.recover_short_overlaps is True
    assert profile.max_prototypes == 12
    assert profile.high_confidence_margin == 0.0005
    assert profile.require_dual_witness is True
    assert profile.witness_min_gap_s == 3.0
    assert profile.require_team_for_jersey_discount is True


def test_matcher_kwargs_are_accepted_by_incremental_matcher():
    matcher = IncrementalMatcher(**canonical_profile().matcher_kwargs())
    assert matcher.max_prototypes == 12
    assert matcher.high_confidence_margin == 0.0005
    assert matcher.require_dual_witness is True
    assert matcher.require_team_for_jersey_discount is True


def test_profile_sha_is_deterministic_and_changes_with_values():
    profile = canonical_profile()
    assert profile.sha256() == profile_sha256()
    assert len(profile.sha256()) == 64
    changed = replace(profile, high_confidence_margin=0.020)
    assert changed.sha256() != profile.sha256()
