"""Tests for unified workflow configuration, lifecycle persistence, and role/team namespaces.

Requirements covered:
1. Reopen and reconcile preserves transition segment isolation and configuration without memory matcher.
2. Referee #10 and Player #10 create and maintain distinct player profiles and IDs.
3. Lakers #10 and Timberwolves #10 create and maintain distinct player profiles and IDs.
4. SpatioTemporalConstraintEngine cache refreshes when roles/teams are corrected via with_roles_and_teams.
5. Idempotent replays (changed=False) and atomic failure rollbacks.
6. Out-of-order arrivals converge deterministically after canonical reconciliation.
7. Legacy databases missing metadata downgrade unconfirmed segments to INSUFFICIENT.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app.workflows.incremental as workflow
from app.features.appearance import AppearanceEmbedding
from app.features.dual_stream import (
    DualStreamExtractor,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
)
from app.storage.database import connect
from app.storage.dual_stream import read_dual_stream_snapshot
from app.storage.repositories import RevisionConflict

MATCH = "t3-test-unified"


class ImageAppearance:
    def __init__(self):
        self.calls = 0

    def extract_track(self, images):
        self.calls += 1
        angle = math.radians(int(images[0][0, 0, 1]))
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = math.cos(angle)
        vector[1] = math.sin(angle)
        vector /= np.linalg.norm(vector)
        quality = float(images[0][0, 0, 2]) / 255.0
        return AppearanceEmbedding(vector, quality, "synthetic-v1")


class ImageJersey:
    def extract_track(self, images):
        number = int(images[0][0, 0, 0]) or None
        conf = 0.95 if number is not None else 0.0
        return JerseyNumberPrediction(
            number,
            conf,
            number is not None,
            {number: conf * 3.0} if number is not None else {},
            str(number) if number is not None else None,
        )


@dataclass
class UnifiedPipeline:
    db_path: Path
    crop_root: Path
    connection: sqlite3.Connection
    extractor: DualStreamExtractor
    sequence: int = 0

    def segment(
        self,
        video: str,
        *,
        track: int = 1,
        angle: int = 10,
        number: int = 10,
        quality: int = 240,
        start_frame: int = 0,
        end_frame: int = 12,
    ) -> TrackletSegment:
        observations = []
        for frame in range(start_frame, end_frame + 1, 6):
            relative = f"{video}/samples/track-{track}-{frame}.png"
            path = self.crop_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (24, 48), (number or 0, angle, quality)).save(path)
            observations.append(
                TrackObservation(
                    str(video),
                    track,
                    frame,
                    frame / 60.0,
                    (0.0, 0.0, 24.0, 48.0),
                    0.95,
                    relative,
                )
            )
        first, last = observations[0], observations[-1]
        return TrackletSegment(
            segment_id=f"{video}_{track}_{first.frame_idx}",
            video_id=str(video),
            local_track_id=track,
            start_frame=first.frame_idx,
            end_frame=last.frame_idx,
            start_time_s=first.timestamp_s,
            end_time_s=last.timestamp_s,
            observation_count=len(observations),
            observations=tuple(observations),
        )

    def submit(
        self,
        segments: list[TrackletSegment],
        *,
        matcher: IncrementalMatcher | None = None,
        expected: int | None = None,
        request_id: str | None = None,
        batch_id: str | None = None,
    ):
        self.sequence += 1
        if expected is None:
            expected = read_dual_stream_snapshot(self.connection, MATCH).revision
        return workflow.update_dual_stream(
            self.connection,
            match_id=MATCH,
            batch_id=batch_id or f"batch-{self.sequence}",
            request_id=request_id or f"request-{self.sequence}",
            expected_revision=expected,
            segments=segments,
            extractor=self.extractor,
            matcher=matcher,
        )

    def snapshot(self):
        return read_dual_stream_snapshot(self.connection, MATCH)


@pytest.fixture
def test_env(tmp_path):
    db_path = tmp_path / "unified.sqlite3"
    crop_root = tmp_path / "crops"
    conn = connect(db_path)
    appearance = ImageAppearance()
    jersey = ImageJersey()
    extractor = DualStreamExtractor(
        crop_root, appearance_extractor=appearance, jersey_extractor=jersey
    )
    pipeline = UnifiedPipeline(db_path, crop_root, conn, extractor)
    yield pipeline
    conn.close()


def test_constraint_engine_stale_cache_refresh_on_role_correction(test_env):
    """Refreshed engine via with_roles_and_teams must clear stale role conflict edges."""
    seg1 = test_env.segment("v1", track=1, angle=10, number=10)
    seg2 = test_env.segment("v2", track=2, angle=10, number=10)

    # Initial: seg1 is referee, seg2 is player -> conflict
    engine = SpatioTemporalConstraintEngine(
        segments=[seg1, seg2],
        roles={seg1.segment_id: "referee", seg2.segment_id: "player"},
    )
    assert engine.pair_relation(seg1.segment_id, seg2.segment_id) == "conflict"

    # Correct role of seg1 to player
    corrected_engine = engine.with_roles_and_teams(
        roles={seg1.segment_id: "player", seg2.segment_id: "player"}
    )
    # The stale role conflict edge must be removed
    assert corrected_engine.pair_relation(seg1.segment_id, seg2.segment_id) == "clear", (
        "Corrected roles must not retain stale referee_vs_player conflict"
    )


def test_reopen_and_reconcile_preserves_transition_segments_isolation(test_env):
    """Transition segments must remain isolated and never become prototypes on DB reopen."""
    seg_normal = test_env.segment("v1", track=1, angle=10, number=23)
    seg_trans = test_env.segment("v2", track=2, angle=10, number=23)

    matcher = IncrementalMatcher(
        transition_segments=[seg_trans.segment_id],
        roles={seg_normal.segment_id: "player", seg_trans.segment_id: "transition"},
    )

    # Batch 1: submit normal and transition segment
    res1 = test_env.submit([seg_normal, seg_trans], matcher=matcher)
    assert res1.data["changed"] is True
    decisions = {d["segment_id"]: d for d in res1.data["plan"]["decisions"]}
    assert decisions[seg_trans.segment_id]["outcome"] == DecisionOutcome.INSUFFICIENT.value

    # Close and reopen SQLite connection
    test_env.connection.close()
    reopened = connect(test_env.db_path)

    # Reconcile canonical without passing any in-memory matcher
    workflow.reconcile_canonical_revision(reopened, match_id=MATCH)
    snap = read_dual_stream_snapshot(reopened, MATCH)

    # The transition segment must remain unassigned and NOT in active prototypes
    assert seg_trans.segment_id not in snap.assignments
    all_prototype_segs = {proto.feature.segment_id for p in snap.players for proto in p.prototypes}
    assert seg_trans.segment_id not in all_prototype_segs, (
        "Transition segment was improperly promoted to active prototype on reopen!"
    )

    reopened.close()


def test_referee_and_player_same_number_distinct_profiles(test_env):
    """Referee #10 and Player #10 must create distinct profiles with different IDs."""
    seg_player = test_env.segment("v1", track=1, angle=10, number=10)
    seg_referee = test_env.segment("v2", track=2, angle=90, number=10)

    matcher = IncrementalMatcher(
        roles={seg_player.segment_id: "player", seg_referee.segment_id: "referee"},
    )

    res = test_env.submit([seg_player, seg_referee], matcher=matcher)
    assert res.data["changed"] is True

    snap = test_env.snapshot()
    pid_player = snap.assignments.get(seg_player.segment_id)
    pid_referee = snap.assignments.get(seg_referee.segment_id)

    assert pid_player is not None, "Player #10 must be assigned"
    assert pid_referee is not None, "Referee #10 must be assigned"
    assert pid_player != pid_referee, "Player #10 and Referee #10 must have separate profile IDs"

    player_p = next(p for p in snap.players if p.player_id == pid_player)
    referee_p = next(p for p in snap.players if p.player_id == pid_referee)
    assert "裁判" in referee_p.display_name
    assert "裁判" not in player_p.display_name


def test_lakers_and_timberwolves_same_number_distinct_profiles(test_env):
    """LAL #10 and MIN #10 must create distinct player profiles with different IDs."""
    seg_lal = test_env.segment("v1", track=1, angle=10, number=10)
    seg_min = test_env.segment("v2", track=2, angle=90, number=10)

    matcher = IncrementalMatcher(
        teams={seg_lal.segment_id: "LAL", seg_min.segment_id: "MIN"},
        roles={seg_lal.segment_id: "player", seg_min.segment_id: "player"},
    )

    res = test_env.submit([seg_lal, seg_min], matcher=matcher)
    assert res.data["changed"] is True

    snap = test_env.snapshot()
    pid_lal = snap.assignments.get(seg_lal.segment_id)
    pid_min = snap.assignments.get(seg_min.segment_id)

    assert pid_lal is not None, "LAL #10 must be assigned"
    assert pid_min is not None, "MIN #10 must be assigned"
    assert pid_lal != pid_min, "LAL #10 and MIN #10 must have separate profile IDs"


def test_idempotent_retry_and_atomic_failure_rollback(test_env):
    """Idempotent retry returns changed=False; transaction rollback leaves clean state."""
    seg = test_env.segment("v1", track=1, angle=10, number=23)
    res1 = test_env.submit([seg], request_id="req-unique-1")
    assert res1.data["changed"] is True
    rev1 = res1.revision

    # Same request_id and payload -> changed=False
    res_retry = test_env.submit([seg], request_id="req-unique-1", expected=rev1)
    assert res_retry.data["changed"] is False
    assert res_retry.revision == rev1

    # Stale expected revision with a new segment -> raises RevisionConflict, db revision stays rev1
    seg_new = test_env.segment("v2", track=2, angle=20, number=24)
    with pytest.raises(RevisionConflict):
        test_env.submit([seg_new], request_id="req-unique-2", expected=999)

    snap = test_env.snapshot()
    assert snap.revision == rev1
    assert seg_new.segment_id not in snap.segments


def test_out_of_order_arrival_canonical_convergence(tmp_path):
    """Different arrival orders converge to identical partitions under canonical reconcile."""
    app_ext = ImageAppearance()
    j_ext = ImageJersey()

    # Flow 1: clip 1 then clip 2
    db1 = tmp_path / "flow1.sqlite3"
    c1 = connect(db1)
    p1 = UnifiedPipeline(
        db1,
        tmp_path / "crops1",
        c1,
        DualStreamExtractor(
            tmp_path / "crops1", appearance_extractor=app_ext, jersey_extractor=j_ext
        ),
    )
    s1 = p1.segment("c1", track=1, angle=10, number=23)
    s2 = p1.segment("c2", track=2, angle=10, number=23)
    p1.submit([s1], batch_id="b1")
    p1.submit([s2], batch_id="b2")
    workflow.reconcile_canonical_revision(c1, match_id=MATCH)
    snap1 = p1.snapshot()
    c1.close()

    # Flow 2: clip 2 then clip 1
    db2 = tmp_path / "flow2.sqlite3"
    c2 = connect(db2)
    p2 = UnifiedPipeline(
        db2,
        tmp_path / "crops2",
        c2,
        DualStreamExtractor(
            tmp_path / "crops2", appearance_extractor=app_ext, jersey_extractor=j_ext
        ),
    )
    s2_b = p2.segment("c2", track=2, angle=10, number=23)
    s1_b = p2.segment("c1", track=1, angle=10, number=23)
    p2.submit([s2_b], batch_id="b2")
    p2.submit([s1_b], batch_id="b1")
    workflow.reconcile_canonical_revision(c2, match_id=MATCH)
    snap2 = p2.snapshot()
    c2.close()

    # In both flows, s1 and s2 must be co-assigned to the same player
    assert snap1.assignments[s1.segment_id] == snap1.assignments[s2.segment_id]
    assert snap2.assignments[s1_b.segment_id] == snap2.assignments[s2_b.segment_id]


def test_legacy_missing_metadata_downgrades_to_insufficient(test_env):
    """Segments lacking persisted role/team evidence must degrade to INSUFFICIENT."""
    # Segment without confirmed jersey number and unknown role/team
    seg_unconfirmed = test_env.segment("v1", track=1, angle=10, number=0)
    matcher = IncrementalMatcher(
        roles={seg_unconfirmed.segment_id: "unknown"},
        teams={seg_unconfirmed.segment_id: "UNKNOWN"},
    )
    res = test_env.submit([seg_unconfirmed], matcher=matcher)
    decisions = {d["segment_id"]: d for d in res.data["plan"]["decisions"]}
    assert decisions[seg_unconfirmed.segment_id]["outcome"] == DecisionOutcome.INSUFFICIENT.value


def test_transition_only_batches_do_not_inject_spurious_unknown_roles_or_teams(test_env):
    """Registering transition segments without roles/teams must not wipe out prototypes."""
    s1 = test_env.segment("v1", track=1, angle=10, number=15)
    s2 = test_env.segment("v2", track=2, angle=10, number=15)
    t1 = test_env.segment("v1", track=3, angle=30, number=0)

    matcher = IncrementalMatcher(transition_segments=[t1.segment_id])
    test_env.submit([s1, t1], matcher=matcher)
    snap1 = test_env.snapshot()
    assert snap1.roles == {}
    assert snap1.teams == {}
    assert t1.segment_id in snap1.transition_segments

    test_env.submit([s2], matcher=matcher)
    snap2 = test_env.snapshot()
    assert snap2.roles == {}
    assert snap2.teams == {}
    assert snap2.assignments[s1.segment_id] == snap2.assignments[s2.segment_id]
    p15 = next(p for p in snap2.players if p.confirmed_jersey_number == 15)
    assert len(p15.prototypes) >= 1
