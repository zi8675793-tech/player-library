"""Same-clip spatio-temporal short-track stitching before pipeline length filtering."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StitchCandidate:
    """A short track uniquely matched to a long track in geometry/kinematics."""

    short_track_id: int
    target_track_id: int
    rows: tuple[dict[str, Any], ...]
    gap_frames: int
    extrap_norm_err: float
    height_ratio: float
    width_ratio: float
    reference_frame_idx: int
    stitch_mode: str = "kinematic"
    same_frame_iou: float = 0.0
    competitor_track_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class StitchPlan:
    """Result of geometry-based same-clip short-track stitching."""

    long_tracks: dict[int, list[dict[str, Any]]]
    short_tracks: dict[int, list[dict[str, Any]]]
    candidates: tuple[StitchCandidate, ...]
    skipped: tuple[dict[str, Any], ...]


def bbox_center_wh(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(0.0, x2 - x1), max(0.0, y2 - y1)


def bbox_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def _estimate_velocity(
    rows: Sequence[dict[str, Any]], *, from_end: bool, max_span: int = 10
) -> tuple[float, float] | None:
    """Estimate per-frame center velocity (vx, vy) near the start or end of a track."""
    if len(rows) < 2:
        return None
    anchor = rows[-1] if from_end else rows[0]
    anchor_f = anchor["frame_idx"]
    acx, acy, _, _ = bbox_center_wh(anchor["bbox_xyxy"])
    if from_end:
        window = [r for r in rows[:-1] if 1 <= anchor_f - r["frame_idx"] <= max_span]
        if not window:
            return None
        ref = window[0]
        dt = anchor_f - ref["frame_idx"]
        rcx, rcy, _, _ = bbox_center_wh(ref["bbox_xyxy"])
        return (acx - rcx) / dt, (acy - rcy) / dt
    window = [r for r in rows[1:] if 1 <= r["frame_idx"] - anchor_f <= max_span]
    if not window:
        return None
    ref = window[-1]
    dt = ref["frame_idx"] - anchor_f
    rcx, rcy, _, _ = bbox_center_wh(ref["bbox_xyxy"])
    return (rcx - acx) / dt, (rcy - acy) / dt


def _short_velocity(rows: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    if len(rows) < 2:
        return None
    first, last = rows[0], rows[-1]
    dt = last["frame_idx"] - first["frame_idx"]
    if dt <= 0:
        return None
    cx0, cy0, _, _ = bbox_center_wh(first["bbox_xyxy"])
    cx1, cy1, _, _ = bbox_center_wh(last["bbox_xyxy"])
    return (cx1 - cx0) / dt, (cy1 - cy0) / dt


def _evaluate_kinematic_fit(
    srows: Sequence[dict[str, Any]],
    lrows: Sequence[dict[str, Any]],
    *,
    max_gap_frames: int,
) -> tuple[int, float, float, float, int] | None:
    """Measure kinematic extrapolation error and scale consistency against one long track.

    Returns ``(gap_frames, max_norm_err, max_h_ratio, max_w_ratio, ref_frame_idx)``
    or ``None`` if outside the temporal window or directionally inconsistent.
    """
    sf0, sf1 = srows[0]["frame_idx"], srows[-1]["frame_idx"]
    before = [r for r in lrows if r["frame_idx"] < sf0]
    after = [r for r in lrows if r["frame_idx"] > sf1]
    b_adj = before[-1] if before and sf0 - before[-1]["frame_idx"] <= max_gap_frames else None
    a_adj = after[0] if after and after[0]["frame_idx"] - sf1 <= max_gap_frames else None
    if b_adj is None and a_adj is None:
        return None

    short_vel = _short_velocity(srows)
    max_err = 0.0
    max_h_ratio = 1.0
    max_w_ratio = 1.0

    if b_adj is not None and a_adj is not None:
        fb, fa = b_adj["frame_idx"], a_adj["frame_idx"]
        bcx, bcy, bw, bh = bbox_center_wh(b_adj["bbox_xyxy"])
        acx, acy, aw, ah = bbox_center_wh(a_adj["bbox_xyxy"])
        gap_frames = min(sf0 - fb, fa - sf1)
        ref_frame_idx = fb if sf0 - fb <= fa - sf1 else fa
        bracket_vel = ((acx - bcx) / (fa - fb), (acy - bcy) / (fa - fb))
        if short_vel is not None:
            s_speed = math.hypot(*short_vel)
            b_speed = math.hypot(*bracket_vel)
            if s_speed > 2.0 and b_speed > 2.0:
                cos_dir = (short_vel[0] * bracket_vel[0] + short_vel[1] * bracket_vel[1]) / (
                    s_speed * b_speed
                )
                if cos_dir < -0.2:
                    return None
        for sr in srows:
            alpha = (sr["frame_idx"] - fb) / (fa - fb)
            pcx = bcx + alpha * (acx - bcx)
            pcy = bcy + alpha * (acy - bcy)
            pw = bw + alpha * (aw - bw)
            ph = bh + alpha * (ah - bh)
            scx, scy, sw, sh = bbox_center_wh(sr["bbox_xyxy"])
            err = math.hypot(scx - pcx, scy - pcy) / max(ph, 1.0)
            hr = max(sh, ph) / max(min(sh, ph), 1.0)
            wr = max(sw, pw) / max(min(sw, pw), 1.0)
            max_err = max(max_err, err)
            max_h_ratio = max(max_h_ratio, hr)
            max_w_ratio = max(max_w_ratio, wr)
        return gap_frames, max_err, max_h_ratio, max_w_ratio, ref_frame_idx

    adj = b_adj if b_adj is not None else a_adj
    assert adj is not None
    fa = adj["frame_idx"]
    acx, acy, aw, ah = bbox_center_wh(adj["bbox_xyxy"])
    gap_frames = (sf0 - fa) if b_adj is not None else (fa - sf1)
    ref_frame_idx = fa
    vel = _estimate_velocity(before if b_adj is not None else after, from_end=b_adj is not None)
    vx, vy = vel if vel is not None else (0.0, 0.0)
    if short_vel is not None and vel is not None:
        s_speed = math.hypot(*short_vel)
        l_speed = math.hypot(vx, vy)
        if s_speed > 2.0 and l_speed > 2.0:
            cos_dir = (short_vel[0] * vx + short_vel[1] * vy) / (s_speed * l_speed)
            if cos_dir < -0.2:
                return None

    for sr in srows:
        dt = sr["frame_idx"] - fa
        pcx, pcy = acx + vx * dt, acy + vy * dt
        scx, scy, sw, sh = bbox_center_wh(sr["bbox_xyxy"])
        err = math.hypot(scx - pcx, scy - pcy) / max(ah, 1.0)
        raw_dist_norm = math.hypot(scx - acx, scy - acy) / max(ah, 1.0)
        # Prevent far-away matches caused by noisy velocity extrapolation.
        if raw_dist_norm > 0.25 + 0.05 * abs(dt):
            return None
        hr = max(sh, ah) / max(min(sh, ah), 1.0)
        wr = max(sw, aw) / max(min(sw, aw), 1.0)
        max_err = max(max_err, err)
        max_h_ratio = max(max_h_ratio, hr)
        max_w_ratio = max(max_w_ratio, wr)
    return gap_frames, max_err, max_h_ratio, max_w_ratio, ref_frame_idx


def plan_short_track_stitches(
    grouped: Mapping[int, Sequence[dict[str, Any]]],
    *,
    min_frames: int = 3,
    min_duration_s: float = 0.1,
    max_gap_frames: int = 15,
    max_extrap_norm_err: float = 0.30,
    max_height_ratio: float = 1.25,
    max_width_ratio: float = 1.35,
    max_same_frame_iou: float = 0.25,
    allow_duplicate_overlap: bool = False,
    min_duplicate_iou: float = 0.35,
    allow_bystander_overlap: bool = False,
) -> StitchPlan:
    """Find unique, non-ambiguous short-to-long track stitch candidates in one clip.

    Short tracks (< min_frames or < min_duration_s) are matched conservatively
    against non-overlapping long tracks within ``max_gap_frames`` using position/
    motion extrapolation and bounding-box scale consistency. When ``allow_duplicate_overlap``
    is enabled, same-frame duplicate short detections overlapping a long track
    (mean IoU >= ``min_duplicate_iou``) are emitted with ``stitch_mode="duplicate"``
    for downstream same-frame appearance/role/team verification without merging rows.
    When ``allow_bystander_overlap`` is enabled, kinematic matching proceeds past
    moderate bystander overlaps for downstream visual verification.
    """
    long_tracks: dict[int, list[dict[str, Any]]] = {}
    short_tracks: dict[int, list[dict[str, Any]]] = {}
    by_frame: dict[int, list[tuple[int, tuple[float, ...]]]] = defaultdict(list)

    for track_id, raw_rows in sorted(grouped.items()):
        rows = sorted(raw_rows, key=lambda row: row["frame_idx"])
        if len({row["frame_idx"] for row in rows}) != len(rows):
            raise ValueError("Duplicate machine track frame")
        for row in rows:
            by_frame[row["frame_idx"]].append((track_id, tuple(row["bbox_xyxy"])))
        if (
            len(rows) < min_frames
            or rows[-1]["timestamp_s"] - rows[0]["timestamp_s"] < min_duration_s
        ):
            short_tracks[track_id] = rows
        else:
            long_tracks[track_id] = rows

    long_frame_sets = {tid: {row["frame_idx"] for row in rows} for tid, rows in long_tracks.items()}
    long_by_frame = {
        tid: {row["frame_idx"]: row for row in rows} for tid, rows in long_tracks.items()
    }
    tentative: list[StitchCandidate] = []
    skipped: list[dict[str, Any]] = []

    for short_id, srows in sorted(short_tracks.items()):
        sframes = {row["frame_idx"] for row in srows}
        if allow_duplicate_overlap:
            shared_by_long: dict[int, list[tuple[float, float, float, int]]] = defaultdict(list)
            for sr in srows:
                sf = sr["frame_idx"]
                _, _, sw, sh = bbox_center_wh(sr["bbox_xyxy"])
                for long_id, fmap in long_by_frame.items():
                    lr = fmap.get(sf)
                    if lr is None:
                        continue
                    iou_val = bbox_iou(sr["bbox_xyxy"], lr["bbox_xyxy"])
                    if iou_val >= 0.20:
                        _, _, lw, lh = bbox_center_wh(lr["bbox_xyxy"])
                        hr = max(sh, lh) / max(min(sh, lh), 1.0)
                        wr = max(sw, lw) / max(min(sw, lw), 1.0)
                        shared_by_long[long_id].append((iou_val, hr, wr, sf))
            dup_hits: list[tuple[float, int, float, float, int]] = []
            req_shared = max(1, math.ceil(len(srows) / 2))
            for long_id, ovs in shared_by_long.items():
                if len(ovs) < req_shared:
                    continue
                mean_iou = sum(x[0] for x in ovs) / len(ovs)
                max_hr = max(x[1] for x in ovs)
                max_wr = max(x[2] for x in ovs)
                if mean_iou >= min_duplicate_iou and max_hr <= 1.50 and max_wr <= 1.85:
                    best_sf = max(ovs, key=lambda x: x[0])[3]
                    dup_hits.append((mean_iou, long_id, max_hr, max_wr, best_sf))
            if dup_hits:
                dup_hits.sort(key=lambda item: (-item[0], item[1]))
                best_iou, best_id, best_hr, best_wr, best_sf = dup_hits[0]
                comps = tuple(lid for _, lid, _, _, _ in dup_hits[1:4])
                if not comps:
                    extra_comps = sorted(
                        (
                            max(x[0] for x in ovs),
                            lid,
                        )
                        for lid, ovs in shared_by_long.items()
                        if lid != best_id and max(x[0] for x in ovs) >= 0.20
                    )
                    comps = tuple(lid for _, lid in sorted(extra_comps, reverse=True)[:3])
                tentative.append(
                    StitchCandidate(
                        short_track_id=short_id,
                        target_track_id=best_id,
                        rows=tuple(srows),
                        gap_frames=0,
                        extrap_norm_err=0.0,
                        height_ratio=best_hr,
                        width_ratio=best_wr,
                        reference_frame_idx=best_sf,
                        stitch_mode="duplicate",
                        same_frame_iou=best_iou,
                        competitor_track_ids=comps,
                    )
                )
                continue

        max_overlap_any = max(
            (
                bbox_iou(sr["bbox_xyxy"], obbox)
                for sr in srows
                for oid, obbox in by_frame[sr["frame_idx"]]
                if oid != short_id
            ),
            default=0.0,
        )
        overlap_ambiguous = max_overlap_any > max_same_frame_iou
        if overlap_ambiguous and not allow_bystander_overlap:
            skipped.append(
                {
                    "track_id": short_id,
                    "reason": "pipeline_short_track",
                    "stitch_status": "overlap_ambiguity",
                    "observation_count": len(srows),
                }
            )
            continue

        strict_hits: list[tuple[int, int, float, float, float, int]] = []
        relaxed_hits: list[int] = []
        for long_id, lrows in long_tracks.items():
            if not sframes.isdisjoint(long_frame_sets[long_id]):
                continue
            fit = _evaluate_kinematic_fit(srows, lrows, max_gap_frames=max_gap_frames)
            if fit is None:
                continue
            gap_frames, max_err, max_hr, max_wr, ref_f = fit
            if (
                max_err <= max_extrap_norm_err
                and max_hr <= max_height_ratio
                and max_wr <= max_width_ratio
            ):
                strict_hits.append((long_id, gap_frames, max_err, max_hr, max_wr, ref_f))
            if (
                max_err <= max(0.65, max_extrap_norm_err * 2.0)
                and max_hr <= max(1.45, max_height_ratio * 1.15)
                and max_wr <= max(1.55, max_width_ratio * 1.15)
            ):
                relaxed_hits.append(long_id)

        if (
            len(strict_hits) == 1
            and len(relaxed_hits) == 1
            and strict_hits[0][0] == relaxed_hits[0]
        ):
            long_id, gap_frames, max_err, max_hr, max_wr, ref_f = strict_hits[0]
            tentative.append(
                StitchCandidate(
                    short_track_id=short_id,
                    target_track_id=long_id,
                    rows=tuple(srows),
                    gap_frames=gap_frames,
                    extrap_norm_err=max_err,
                    height_ratio=max_hr,
                    width_ratio=max_wr,
                    reference_frame_idx=ref_f,
                    stitch_mode="kinematic",
                    same_frame_iou=max_overlap_any,
                )
            )
        else:
            status = (
                "multiple_candidates"
                if len(relaxed_hits) > 1
                else ("overlap_ambiguity" if overlap_ambiguous else "no_unique_match")
            )
            skipped.append(
                {
                    "track_id": short_id,
                    "reason": "pipeline_short_track",
                    "stitch_status": status,
                    "observation_count": len(srows),
                }
            )

    # Reject inter-short frame collisions targeting the same long track (kinematic merges only).
    target_frame_claims: dict[tuple[int, int], list[int]] = defaultdict(list)
    for cand in tentative:
        if cand.stitch_mode == "duplicate":
            continue
        for row in cand.rows:
            target_frame_claims[cand.target_track_id, row["frame_idx"]].append(cand.short_track_id)
    collided_shorts = {
        sid for claims in target_frame_claims.values() if len(claims) > 1 for sid in claims
    }

    final_candidates: list[StitchCandidate] = []
    for cand in tentative:
        if cand.short_track_id in collided_shorts and cand.stitch_mode != "duplicate":
            skipped.append(
                {
                    "track_id": cand.short_track_id,
                    "reason": "pipeline_short_track",
                    "stitch_status": "frame_collision",
                    "observation_count": len(cand.rows),
                }
            )
        else:
            final_candidates.append(cand)

    skipped.sort(key=lambda item: item["track_id"])
    return StitchPlan(
        long_tracks=long_tracks,
        short_tracks=short_tracks,
        candidates=tuple(final_candidates),
        skipped=tuple(skipped),
    )


def find_duplicate_long_track_candidates(
    tracks: Mapping[int, Sequence[dict[str, Any]]],
    *,
    min_iou: float = 0.65,
    min_shared_ratio: float = 0.60,
    min_high_iou_ratio: float = 0.55,
) -> list[tuple[int, int, int, float]]:
    """Find overlapping long-track pairs (shadow_tid, master_tid, high_iou_frames, mean_iou) for visual dedup."""
    by_frame: dict[int, list[tuple[int, tuple[float, ...]]]] = defaultdict(list)
    for tid, rows in sorted(tracks.items()):
        for row in rows:
            by_frame[int(row["frame_idx"])].append((tid, tuple(row["bbox_xyxy"])))

    shared_cnt: dict[tuple[int, int], int] = defaultdict(int)
    high_cnt: dict[tuple[int, int], int] = defaultdict(int)
    iou_sum: dict[tuple[int, int], float] = defaultdict(float)
    for items in by_frame.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            ta, ba = items[i]
            for j in range(i + 1, len(items)):
                tb, bb = items[j]
                if ta == tb:
                    continue
                pair = (ta, tb) if ta < tb else (tb, ta)
                shared_cnt[pair] += 1
                iou = bbox_iou(ba, bb)
                iou_sum[pair] += iou
                if iou >= min_iou:
                    high_cnt[pair] += 1

    results: list[tuple[int, int, int, float]] = []
    for (ta, tb), high in sorted(high_cnt.items()):
        if high < 3:
            continue
        shared = shared_cnt[ta, tb]
        la, lb = len(tracks[ta]), len(tracks[tb])
        master, shadow = (ta, tb) if (la, -ta) >= (lb, -tb) else (tb, ta)
        m_len, s_len = len(tracks[master]), len(tracks[shadow])
        if shared < max(3, int(min_shared_ratio * s_len)):
            continue
        if high < max(3, int(min_high_iou_ratio * shared)) or high < max(3, int(0.45 * s_len)):
            continue
        if m_len < 2 * s_len and high < max(3, int(0.75 * s_len)):
            continue
        results.append((shadow, master, high, iou_sum[ta, tb] / max(shared, 1)))
    return results
