"""Post-canonical gallery consolidation: fragment absorption, duplicate merge, stub pruning."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from app.features.dual_stream import DualStreamFeature, TrackletSegment
from app.identity.constraints import SpatioTemporalConstraintEngine


def consolidate_canonical_gallery(
    segments: list[TrackletSegment] | tuple[TrackletSegment, ...],
    features: Mapping[str, DualStreamFeature],
    assignments: dict[str, str],
    gallery: dict[str, Any],
    decisions: dict[str, Any],
    *,
    matcher: Any,
    revision: int,
    transition_segments: Collection[str] = (),
    roles: Mapping[str, str] | None = None,
    teams: Mapping[str, str] | None = None,
    prune_orphans: bool = True,
    enforce_semantic_cannot_link: bool = False,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """Merge compatible fragments/duplicates and dissolve orphaned <3-clip unnamed stubs.

    Enforces physical same-frame separation, semantic role/team consistency, and
    OCR non-conflict before any merge, then rebuilds canonical prototypes cleanly.
    """
    from app.identity.matching import (
        DecisionOutcome,
        IncrementalDecision,
        _has_blocking_stray_votes,
        _is_digit_compatible,
        _jersey,
        _profile_role_and_team,
        select_canonical_prototypes,
    )

    if not gallery or not assignments:
        return assignments, gallery, decisions

    all_roles = dict(roles or {})
    all_teams = dict(teams or {})
    transitions = set(transition_segments)
    segs_by_id = {s.segment_id: s for s in segments}

    # Physical + role + team constraint engine (does not use transition barriers for valid split merges).
    phys_engine = SpatioTemporalConstraintEngine(
        segments=segments,
        roles=all_roles,
        teams=all_teams,
    )
    unit_vecs: dict[str, np.ndarray] = {}
    for sid, feat in features.items():
        arr = np.asarray(feat.appearance.vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        unit_vecs[sid] = (arr / norm) if norm > 0 else arr

    p_members: dict[str, list[str]] = defaultdict(list)
    for sid, pid in assignments.items():
        if pid in gallery:
            p_members[pid].append(sid)

    def _dom_team(pid: str) -> str:
        counts = Counter(
            str(all_teams.get(m, "unknown")).upper()
            for m in p_members.get(pid, ())
            if str(all_teams.get(m, "unknown")).upper() not in {"", "UNKNOWN", "NONE"}
        )
        return (
            counts.most_common(1)[0][0]
            if len(counts) == 1
            else ("CONFLICT" if len(counts) > 1 else "unknown")
        )

    def _dom_role(pid: str) -> str:
        counts = Counter(
            str(all_roles.get(m, "unknown")).lower()
            for m in p_members.get(pid, ())
            if str(all_roles.get(m, "unknown")).lower() in {"player", "referee"}
        )
        if len(counts) == 1:
            return next(iter(counts))
        pr, _ = _profile_role_and_team(gallery[pid], assignments, phys_engine, all_roles, all_teams)
        return pr

    def _teams_compatible(ta: str, tb: str) -> bool:
        if "CONFLICT" in {ta, tb}:
            return False
        if ta == "unknown" or tb == "unknown":
            return True
        return ta == tb

    def _members_physically_clear(sids_a: list[str], sids_b: list[str]) -> bool:
        for sa in sids_a:
            for sb in sids_b:
                if phys_engine.pair_relation(sa, sb) != "clear":
                    return False
        return True

    def _proto_pair_stats(pid_a: str, pid_b: str) -> tuple[float, int]:
        pa, pb = gallery[pid_a], gallery[pid_b]
        if not pa.prototypes or not pb.prototypes:
            return math.inf, 0
        va = np.stack([unit_vecs[pr.feature.segment_id] for pr in pa.prototypes])
        vb = np.stack([unit_vecs[pr.feature.segment_id] for pr in pb.prototypes])
        dmat = np.clip(1.0 - (va @ vb.T), 0.0, 2.0)
        min_d = float(np.min(dmat))
        # Count distinct prototypes of b supported closely by a
        b_close = int(np.sum(np.min(dmat, axis=0) <= 0.18))
        return min_d, b_close

    changed = True
    while changed:
        changed = False
        best_candidate: tuple[float, str, str] | None = None
        pids = sorted(pid for pid, p in gallery.items() if p.status == "active" and p.prototypes)
        for keep in pids:
            pk = gallery[keep]
            if pk.confirmed_jersey_number is None:
                continue
            rk, tk = _dom_role(keep), _dom_team(keep)
            for drop in pids:
                if drop == keep:
                    continue
                pd = gallery[drop]
                rd, td = _dom_role(drop), _dom_team(drop)
                if rk != rd or not _teams_compatible(tk, td):
                    continue
                if pd.confirmed_jersey_number is not None:
                    # Rule 1: Duplicate same-number, same-role, compatible-team profiles.
                    if pd.confirmed_jersey_number != pk.confirmed_jersey_number:
                        continue
                    if (len(p_members[drop]), drop) > (len(p_members[keep]), keep):
                        continue
                    min_d, close_cnt = _proto_pair_stats(keep, drop)
                    req_close = 2 if len(pd.prototypes) >= 2 else 1
                    if min_d > 0.16 or close_cnt < req_close:
                        continue
                else:
                    # Rule 2: Unnamed fragment clone (<=6 members) absorbed into mature (>=6) numbered profile.
                    if len(p_members[keep]) < 6 or len(p_members[drop]) > 6:
                        continue
                    if any(
                        (
                            _jersey(features[m]) is not None
                            and _jersey(features[m]) != pk.confirmed_jersey_number
                        )
                        or _has_blocking_stray_votes(features[m], pk.confirmed_jersey_number)
                        for m in p_members[drop]
                    ):
                        continue
                    min_d, close_cnt = _proto_pair_stats(keep, drop)
                    req_close = (
                        len(pd.prototypes)
                        if len(p_members[drop]) > 3
                        else min(len(pd.prototypes), 2)
                    )
                    max_d_rule2 = 0.11 if len(p_members[drop]) > 3 else 0.14
                    if min_d > max_d_rule2 or close_cnt < req_close:
                        continue
                if _members_physically_clear(p_members[keep], p_members[drop]):
                    if best_candidate is None or min_d < best_candidate[0]:
                        best_candidate = (min_d, keep, drop)

        if best_candidate is not None:
            min_d, keep, drop = best_candidate
            for m in list(p_members[drop]):
                assignments[m] = keep
                p_members[keep].append(m)
                old_dec = decisions.get(m)
                decisions[m] = IncrementalDecision(
                    m,
                    DecisionOutcome.MATCHED_EXISTING,
                    keep,
                    old_dec.best_distance
                    if old_dec and math.isfinite(old_dec.best_distance)
                    else float(min_d),
                    old_dec.competitive_margin if old_dec else 0.04,
                    {
                        **(old_dec.evidence if old_dec else {}),
                        "consolidated_into": keep,
                        "dropped_profile": drop,
                    },
                )
            p_members.pop(drop, None)
            gallery.pop(drop, None)
            rebuilt = select_canonical_prototypes(
                gallery[keep],
                p_members[keep],
                features,
                max_prototypes=matcher.max_prototypes,
                min_quality=matcher.min_quality,
                min_prototype_weight=matcher.min_prototype_weight,
                transition_segments=transitions,
                segments_by_id=segs_by_id,
                all_roles=all_roles,
                all_teams=all_teams,
                assignments=assignments,
                player_to_segments=p_members,
                prototype_factory=matcher._prototype,
                revision=revision,
            )
            if rebuilt:
                gallery[keep] = replace(gallery[keep], prototypes=rebuilt)
            changed = True

    num_clips = len({s.video_id for s in segments})
    if num_clips >= 50 and gallery:
        merge_engine = (
            phys_engine
            if enforce_semantic_cannot_link
            else SpatioTemporalConstraintEngine(segments=segments)
        )
        # Cross-role same-number duplicate (e.g. mis-roled referee clone) & referee suffix consolidation
        pids = sorted(gallery.keys())
        for drop in pids:
            if drop not in gallery:
                continue
            pd = gallery[drop]
            if pd.confirmed_jersey_number is None:
                continue
            m_drop = p_members.get(drop, [])
            for keep in pids:
                if keep == drop or keep not in gallery:
                    continue
                pk = gallery[keep]
                if pk.confirmed_jersey_number is None or len(p_members.get(keep, [])) < 2.5 * len(
                    m_drop
                ):
                    continue
                same_num = pk.confirmed_jersey_number == pd.confirmed_jersey_number
                ref_suffix = (
                    sum(1 for m in m_drop if str(all_roles.get(m, "")).lower() == "player") == 0
                    and sum(
                        1
                        for m in p_members.get(keep, [])
                        if str(all_roles.get(m, "")).lower() == "referee"
                    )
                    >= 10
                    and (
                        _is_digit_compatible(pd.confirmed_jersey_number, pk.confirmed_jersey_number)
                        or (
                            0 <= pd.confirmed_jersey_number <= 9
                            and pk.confirmed_jersey_number >= 10
                            and str(pk.confirmed_jersey_number).endswith(
                                str(pd.confirmed_jersey_number)
                            )
                        )
                    )
                )
                if not (same_num or ref_suffix):
                    continue
                min_d, _ = _proto_pair_stats(keep, drop)
                if min_d <= (0.12 if same_num else 0.08) and all(
                    merge_engine.pair_relation(sa, sb) == "clear"
                    for sa in p_members[keep]
                    for sb in m_drop
                ):
                    for m in list(m_drop):
                        assignments[m] = keep
                        p_members[keep].append(m)
                        old_dec = decisions.get(m)
                        decisions[m] = IncrementalDecision(
                            m,
                            DecisionOutcome.MATCHED_EXISTING,
                            keep,
                            old_dec.best_distance
                            if old_dec and math.isfinite(old_dec.best_distance)
                            else float(min_d),
                            old_dec.competitive_margin if old_dec else 0.04,
                            {
                                **(old_dec.evidence if old_dec else {}),
                                "consolidated_cross_role_or_suffix": keep,
                                "dropped_profile": drop,
                            },
                        )
                    p_members.pop(drop, None)
                    gallery.pop(drop, None)
                    rebuilt = select_canonical_prototypes(
                        gallery[keep],
                        p_members[keep],
                        features,
                        max_prototypes=matcher.max_prototypes,
                        min_quality=matcher.min_quality,
                        min_prototype_weight=matcher.min_prototype_weight,
                        transition_segments=transitions,
                        segments_by_id=segs_by_id,
                        all_roles=all_roles,
                        all_teams=all_teams,
                        assignments=assignments,
                        player_to_segments=p_members,
                        prototype_factory=matcher._prototype,
                        revision=revision,
                    )
                    if rebuilt:
                        gallery[keep] = replace(gallery[keep], prototypes=rebuilt)
                    break

        # Dissolve tiny low-vote accidental OCR-glitch stubs (prevents systematic wrong-number profiles)
        for pid in sorted(list(gallery.keys())):
            p = gallery[pid]
            if p.confirmed_jersey_number is None:
                continue
            mems = p_members.get(pid, [])
            is_ref = (
                sum(1 for m in mems if str(all_roles.get(m, "")).lower() == "referee")
                > len(mems) * 0.5
            )
            if is_ref:
                continue
            n = p.confirmed_jersey_number
            votes = [
                float(features[m].jersey.votes.get(n, 0.0))
                for m in mems
                if m in features
                and _jersey(features[m]) == n
                and features[m].jersey
                and features[m].jersey.votes
            ]
            ge3 = sum(1 for v in votes if v >= 3.0)
            tot_v = sum(votes)
            if len(mems) <= 10 and ge3 <= 1 and tot_v <= 15.0:
                for m in list(mems):
                    assignments.pop(m, None)
                    decisions[m] = IncrementalDecision(
                        m,
                        DecisionOutcome.INSUFFICIENT,
                        None,
                        math.inf,
                        0.0,
                        {"reason": "pruned_weak_ocr_spurious_profile", "dropped_profile": pid},
                    )
                p_members.pop(pid, None)
                gallery.pop(pid, None)

    if prune_orphans:
        assignments, gallery, decisions = prune_orphaned_unnamed_stubs(
            segments,
            assignments,
            gallery,
            decisions,
            matcher=matcher,
        )

    return assignments, gallery, decisions


def prune_orphaned_unnamed_stubs(
    segments: list[TrackletSegment] | tuple[TrackletSegment, ...],
    assignments: dict[str, str],
    gallery: dict[str, Any],
    decisions: dict[str, Any],
    *,
    matcher: Any,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """Dissolve orphaned <3-clip unnamed stubs in full-scale dual-witness runs."""
    from app.identity.matching import DecisionOutcome, IncrementalDecision

    if not gallery or not assignments:
        return assignments, gallery, decisions

    segs_by_id = {s.segment_id: s for s in segments}
    p_members: dict[str, list[str]] = defaultdict(list)
    for sid, pid in assignments.items():
        if pid in gallery:
            p_members[pid].append(sid)

    total_videos = len({s.video_id for s in segments})
    min_unnamed_videos = (
        3 if (total_videos >= 10 and getattr(matcher, "require_dual_witness", False)) else 2
    )
    for pid in sorted(list(gallery)):
        p = gallery[pid]
        if p.confirmed_jersey_number is None:
            vids = {segs_by_id[m].video_id for m in p_members.get(pid, ()) if m in segs_by_id}
            if len(vids) < min_unnamed_videos:
                for m in list(p_members.get(pid, ())):
                    assignments.pop(m, None)
                    decisions[m] = IncrementalDecision(
                        m,
                        DecisionOutcome.INSUFFICIENT,
                        None,
                        math.inf,
                        0.0,
                        {"reason": "dissolved_orphaned_unnamed_stub", "dropped_profile": pid},
                    )
                p_members.pop(pid, None)
                gallery.pop(pid, None)

    return assignments, gallery, decisions
