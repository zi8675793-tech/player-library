"""Unit tests for post-canonical gallery consolidation (merge duplicates, absorb stubs, prune orphans)."""

from __future__ import annotations

import math

import numpy as np

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.identity.consolidation import consolidate_canonical_gallery
from app.identity.matching import (
    DecisionOutcome,
    IncrementalDecision,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)


def _vec(angle_deg: float = 0.0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    rad = math.radians(angle_deg)
    v[0] = math.cos(rad)
    v[1] = math.sin(rad)
    return v / np.linalg.norm(v)


def _seg(video: str, track: int = 1, start: int = 0) -> TrackletSegment:
    obs = tuple(
        TrackObservation(video, track, f, f / 60.0, (10.0, 10.0, 50.0, 100.0), 0.95)
        for f in range(start, start + 30, 10)
    )
    return TrackletSegment(
        f"{video}_{track}_{start}",
        video,
        track,
        start,
        obs[-1].frame_idx,
        obs[0].timestamp_s,
        obs[-1].timestamp_s,
        len(obs),
        obs,
    )


def _feat(sid: str, number: int | None = None, angle: float = 0.0) -> DualStreamFeature:
    j = (
        JerseyNumberPrediction(number, 0.95, True, {number: 2.0}, str(number))
        if number is not None
        else JerseyNumberPrediction(None, 0.0, False, {}, None)
    )
    return DualStreamFeature(sid, j, AppearanceEmbedding(_vec(angle), 0.92, "sportsmot-osnet"))


def test_consolidation_merges_duplicate_numbered_and_unnamed_clone_and_dissolves_orphan():
    segs = [_seg(f"c{i}") for i in range(1, 13)]
    # Mature #6 (c1..c6)
    feats = {
        s.segment_id: _feat(s.segment_id, 6 if i < 2 else None, angle=0.0)
        for i, s in enumerate(segs[:6])
    }
    # Duplicate #6 (c7..c8)
    feats[segs[6].segment_id] = _feat(segs[6].segment_id, 6, angle=5.0)
    feats[segs[7].segment_id] = _feat(segs[7].segment_id, 6, angle=6.0)
    # Unnamed clone near #6 (c9..c10)
    feats[segs[8].segment_id] = _feat(segs[8].segment_id, None, angle=4.0)
    feats[segs[9].segment_id] = _feat(segs[9].segment_id, None, angle=7.0)
    # Orphaned 2-clip unnamed far stub (c11..c12) -> must dissolve
    feats[segs[10].segment_id] = _feat(segs[10].segment_id, None, angle=85.0)
    feats[segs[11].segment_id] = _feat(segs[11].segment_id, None, angle=88.0)

    roles = {s.segment_id: "player" for s in segs}
    teams = {s.segment_id: "LAL" for s in segs}
    p6_protos = tuple(
        PlayerPrototype(f"pr6_{i}", "p6", "generic", feats[s.segment_id], 0.92, 1)
        for i, s in enumerate(segs[:6])
    )
    p6_dup = tuple(
        PlayerPrototype(f"pd6_{i}", "p6_dup", "generic", feats[s.segment_id], 0.92, 1)
        for i, s in enumerate(segs[6:8])
    )
    p_clone = tuple(
        PlayerPrototype(f"pc_{i}", "p_clone", "generic", feats[s.segment_id], 0.92, 1)
        for i, s in enumerate(segs[8:10])
    )
    p_orphan = tuple(
        PlayerPrototype(f"po_{i}", "p_orphan", "generic", feats[s.segment_id], 0.92, 1)
        for i, s in enumerate(segs[10:12])
    )

    gallery = {
        "p6": PlayerProfile("p6", "6号球员", 6, p6_protos, "active", 1),
        "p6_dup": PlayerProfile("p6_dup", "6号球员", 6, p6_dup, "active", 1),
        "p_clone": PlayerProfile("p_clone", "未命名球员_clone", None, p_clone, "active", 1),
        "p_orphan": PlayerProfile("p_orphan", "未命名球员_orphan", None, p_orphan, "active", 1),
    }
    assignments = {}
    for pid, idx_range in [
        ("p6", range(0, 6)),
        ("p6_dup", range(6, 8)),
        ("p_clone", range(8, 10)),
        ("p_orphan", range(10, 12)),
    ]:
        for idx in idx_range:
            assignments[segs[idx].segment_id] = pid
    decisions = {
        s.segment_id: IncrementalDecision(
            s.segment_id, DecisionOutcome.MATCHED_EXISTING, assignments[s.segment_id], 0.05, 0.2, {}
        )
        for s in segs
    }

    matcher = IncrementalMatcher(roles=roles, teams=teams, require_dual_witness=True)
    new_assign, new_gal, new_dec = consolidate_canonical_gallery(
        segs,
        feats,
        assignments,
        gallery,
        decisions,
        matcher=matcher,
        revision=2,
        roles=roles,
        teams=teams,
    )
    assert set(new_gal) == {"p6"}
    for s in segs[:10]:
        assert new_assign[s.segment_id] == "p6"
    for s in segs[10:12]:
        assert s.segment_id not in new_assign
        assert new_dec[s.segment_id].outcome == DecisionOutcome.INSUFFICIENT


def test_consolidation_blocks_cross_team_and_same_frame_conflict():
    s1 = [_seg(f"v{i}", 1) for i in range(1, 10)]
    s2 = _seg("v1", 2)  # Same clip/frame as s1[0]!
    s3 = _seg("v10", 1)
    segs = [*s1, s2, s3]
    feats = {s.segment_id: _feat(s.segment_id, 2 if s in s1 else None, angle=0.0) for s in segs}
    roles = {s.segment_id: "player" for s in segs}
    teams = {s.segment_id: "LAL" for s in segs}
    p2 = PlayerProfile(
        "p2",
        "2号球员",
        2,
        tuple(
            PlayerPrototype(f"p2_{i}", "p2", "generic", feats[s.segment_id], 0.9, 1)
            for i, s in enumerate(s1)
        ),
        "active",
        1,
    )
    p_conf = PlayerProfile(
        "p_conf",
        "未命名球员_c",
        None,
        (
            PlayerPrototype("pc1", "p_conf", "generic", feats[s2.segment_id], 0.9, 1),
            PlayerPrototype("pc2", "p_conf", "generic", feats[s3.segment_id], 0.9, 1),
        ),
        "active",
        1,
    )
    assignments = {
        **{s.segment_id: "p2" for s in s1},
        s2.segment_id: "p_conf",
        s3.segment_id: "p_conf",
    }
    decisions = {
        s.segment_id: IncrementalDecision(
            s.segment_id, DecisionOutcome.MATCHED_EXISTING, assignments[s.segment_id], 0.0, 0.5, {}
        )
        for s in segs
    }
    matcher = IncrementalMatcher(roles=roles, teams=teams, require_dual_witness=True)
    new_assign, new_gal, _ = consolidate_canonical_gallery(
        segs,
        feats,
        assignments,
        {"p2": p2, "p_conf": p_conf},
        decisions,
        matcher=matcher,
        revision=2,
        roles=roles,
        teams=teams,
    )
    assert "p2" in new_gal
    assert (
        s2.segment_id not in new_assign
    )  # blocked from merging due to same-frame overlap + <3 clip stub dissolved


def test_cross_role_and_weak_ocr_stub_hygiene_in_large_corpus() -> None:
    """In >=50-clip corpora, absorb cross-role/suffix ref duplicates and prune weak OCR glitches."""
    segs: list[TrackletSegment] = []
    feats: dict[str, DualStreamFeature] = {}
    roles: dict[str, str] = {}
    teams: dict[str, str] = {}
    assignments: dict[str, str] = {}
    decisions: dict[str, IncrementalDecision] = {}

    vec_ref54 = _vec(0.05)
    vec_ref10 = _vec(0.25)
    vec_noise = _vec(0.45)

    # Create 60 clips (54 unique clips) so corpus crosses the 50-clip consolidation gate.
    for i in range(60):
        vid = str(i)
        if i < 20:
            s = _seg(vid, 1, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id,
                JerseyNumberPrediction(54, 0.96, True, {54: 5.0}, "54"),
                AppearanceEmbedding(vec_ref54, 0.9, "sports-reid-v1"),
            )
            roles[s.segment_id] = "referee"
            teams[s.segment_id] = "unknown"
            assignments[s.segment_id] = "ref54"
        if i in {20, 21, 22, 23}:
            s = _seg(vid, 2, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id,
                JerseyNumberPrediction(54, 0.92, True, {54: 3.0}, "54"),
                AppearanceEmbedding(vec_ref54, 0.88, "sports-reid-v1"),
            )
            roles[s.segment_id] = "player"
            teams[s.segment_id] = "MIN"
            assignments[s.segment_id] = "fake_player_54"
        if 25 <= i < 37:
            s = _seg(vid, 3, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id,
                JerseyNumberPrediction(10, 0.94, True, {10: 4.0}, "10"),
                AppearanceEmbedding(vec_ref10, 0.9, "sports-reid-v1"),
            )
            roles[s.segment_id] = "referee"
            teams[s.segment_id] = "unknown"
            assignments[s.segment_id] = "ref10"
        if i in {40, 41, 42}:
            s = _seg(vid, 4, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id,
                JerseyNumberPrediction(0, 0.94, True, {0: 4.0}, "0"),
                AppearanceEmbedding(vec_ref10, 0.85, "sports-reid-v1"),
            )
            roles[s.segment_id] = "referee"
            teams[s.segment_id] = "unknown"
            assignments[s.segment_id] = "ref0_suffix"
        if i in {45, 46, 47}:
            s = _seg(vid, 5, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id,
                JerseyNumberPrediction(2, 0.92, True, {2: 1.9}, "2"),
                AppearanceEmbedding(vec_noise, 0.89, "sports-reid-v1"),
            )
            roles[s.segment_id] = "player"
            teams[s.segment_id] = "MIN"
            assignments[s.segment_id] = "weak_stub_2"
        if i >= 48:
            # Padding clips to reach >= 50 unique clips in the corpus
            s = _seg(vid, 9, 0)
            segs.append(s)
            feats[s.segment_id] = DualStreamFeature(
                s.segment_id, None, AppearanceEmbedding(_vec(0.7 + 0.01 * i), 0.7, "sports-reid-v1")
            )
            roles[s.segment_id] = "unknown_role"
            teams[s.segment_id] = "unknown"

    for sid, pid in assignments.items():
        decisions[sid] = IncrementalDecision(
            sid, DecisionOutcome.MATCHED_EXISTING, pid, 0.05, 0.2, {}
        )

    def _prof(pid: str, name: str, num: int | None) -> PlayerProfile:
        sids = [s for s, p in assignments.items() if p == pid][:2]
        return PlayerProfile(
            pid,
            name,
            num,
            tuple(PlayerPrototype(f"pr_{sid}", pid, "generic", feats[sid], 0.9, 1) for sid in sids),
            "active",
            1,
        )

    gallery = {
        "ref54": _prof("ref54", "54号裁判", 54),
        "fake_player_54": _prof("fake_player_54", "54号球员", 54),
        "ref10": _prof("ref10", "10号裁判", 10),
        "ref0_suffix": _prof("ref0_suffix", "0号裁判", 0),
        "weak_stub_2": _prof("weak_stub_2", "2号球员", 2),
    }
    matcher = IncrementalMatcher(roles=roles, teams=teams, require_dual_witness=True)
    new_assign, new_gal, new_dec = consolidate_canonical_gallery(
        segs,
        feats,
        assignments,
        gallery,
        decisions,
        matcher=matcher,
        revision=2,
        roles=roles,
        teams=teams,
    )
    assert "ref54" in new_gal and "fake_player_54" not in new_gal
    assert new_assign["20_2_0"] == "ref54"
    assert "ref10" in new_gal and "ref0_suffix" not in new_gal
    assert new_assign["40_4_0"] == "ref10"
    assert "weak_stub_2" not in new_gal
    assert "45_5_0" not in new_assign
    assert new_dec["45_5_0"].evidence["reason"] == "pruned_weak_ocr_spurious_profile"
