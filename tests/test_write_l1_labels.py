"""Tests for writing L1 labels into a new evidence revision."""

from __future__ import annotations

import numpy as np

from app.features.segment_evidence import SegmentEvidence, State
from scripts.write_l1_labels import apply_labels


def _evidence() -> SegmentEvidence:
    return SegmentEvidence(
        segment_id="1_0_0",
        video_id="1",
        t0=0.0,
        t1=2.0,
        appearance_768=np.ones(768, dtype=np.float32),
        appearance_512=np.ones(512, dtype=np.float32),
        quality=0.9,
        n_crops=5,
        meta={"builder": "test"},
    )


def _posterior() -> dict:
    return {
        "role": {"label": "referee", "p": 0.9, "state": "probable", "reason": "test"},
        "team": {"label": "unknown", "p": 0.0, "state": "unknown", "reason": "test"},
        "on_court": {"label": "on_court", "p": 0.8, "state": "probable"},
    }


def test_apply_labels_preserves_vectors_and_sets_new_labels():
    evidence = _evidence()
    updated = apply_labels(evidence, _posterior(), source="l1b-test")
    assert updated.segment_id == evidence.segment_id
    assert np.array_equal(updated.appearance_768, evidence.appearance_768)
    assert np.array_equal(updated.appearance_512, evidence.appearance_512)
    assert updated.meta["builder"] == "test"
    assert updated.meta["l1_label_source"] == "l1b-test"
    assert updated.role[0].label == "referee"
    assert updated.role[0].state is State.PROBABLE
    assert updated.team[0].state is State.UNKNOWN
    assert updated.on_court.label == "on_court"
    assert updated.on_court.p == 0.8
