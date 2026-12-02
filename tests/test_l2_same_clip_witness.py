"""L2: same-clip disjoint sub-segments can be two independent witnesses."""

from __future__ import annotations

import numpy as np

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    TrackletSegment,
    TrackObservation,
)
from app.identity.matching import IncrementalMatcher


def _segment(video: str, track: int, frames: tuple[int, ...]) -> TrackletSegment:
    observations = tuple(
        TrackObservation(video, track, frame, frame / 60, (0.0, 0.0, 20.0, 50.0), 0.9)
        for frame in frames
    )
    return TrackletSegment(
        f"{video}_{track}_{frames[0]}",
        video,
        track,
        frames[0],
        frames[-1],
        frames[0] / 60,
        frames[-1] / 60,
        len(observations),
        observations,
    )


def _vector(axis: int = 0) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[axis] = 1.0
    return vector


def _feature(segment: TrackletSegment, axis: int) -> DualStreamFeature:
    return DualStreamFeature(
        segment.segment_id,
        None,
        AppearanceEmbedding(_vector(axis), 0.95, "synthetic-l2-v1"),
    )


def test_same_clip_disjoint_segments_can_create_identity():
    first = _segment("clip", 1, (0, 1, 2))
    second = _segment("clip", 1, (240, 241, 242))
    third = _segment("clip", 1, (480, 481, 482))
    assert second.start_time_s - first.end_time_s >= 3.0
    assert third.start_time_s - second.end_time_s >= 3.0
    matcher = IncrementalMatcher(
        require_dual_witness=True,
        max_prototypes=12,
        high_confidence_margin=0.0005,
    )
    result = matcher.plan(
        [_feature(first, 0), _feature(second, 0), _feature(third, 0)],
        (),
        segments=[first, second, third],
        batch_id="l2-witness",
        from_revision=1,
    )
    assert len(result.new_players) == 1
    assert {d.segment_id for d in result.decisions} == {
        first.segment_id,
        second.segment_id,
        third.segment_id,
    }
    assert not result.deferred_segments
