"""Paired blind visual-audit sampling, McNemar testing, and dual-rater kappa.

Designed strictly on the evaluation side of the firewall: reads frozen run
databases without touching annotations/target labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

BOUNDARY_DENSE_FRACTIONS = (
    0.0,
    0.02,
    0.05,
    0.10,
    0.25,
    0.45,
    0.65,
    0.85,
    0.90,
    0.95,
    0.98,
    1.0,
)
UNIFORM_6_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
IDENTITY_ERROR_VERDICTS = frozenset({"identity_switch", "track_lost"})
UPSTREAM_BBOX_VERDICTS = frozenset({"double_bbox"})
ALL_POLLUTION_VERDICTS = IDENTITY_ERROR_VERDICTS | UPSTREAM_BBOX_VERDICTS


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lo, hi) for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def mcnemar_exact(n01: int, n10: int) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired discordant counts.

    ``n01`` = clean in Arm A, error in Arm B.
    ``n10`` = error in Arm A, clean in Arm B.
    """
    n_disc = n01 + n10
    if n_disc == 0:
        return {
            "n_discordant": 0,
            "n01_a_clean_b_err": n01,
            "n10_a_err_b_clean": n10,
            "p_value_exact": 1.0,
            "chi2_cc": 0.0,
        }
    k = min(n01, n10)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
    p_exact = min(1.0, 2.0 * tail)
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2 / n_disc) if abs(n01 - n10) >= 1 else 0.0
    return {
        "n_discordant": n_disc,
        "n01_a_clean_b_err": n01,
        "n10_a_err_b_clean": n10,
        "p_value_exact": round(p_exact, 6),
        "chi2_cc": round(chi2_cc, 4),
    }


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> dict[str, Any]:
    """Compute unweighted Cohen's kappa and raw agreement for two raters."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Rater label lists must have identical length")
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    po = sum(a == b for a, b in zip(labels_a, labels_b, strict=True)) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    cats = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return {
        "n": n,
        "agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def select_observation_positions(
    n_obs: int,
    *,
    boundary_dense: bool = True,
) -> list[int]:
    """Select ordered unique observation indices with dense head/tail coverage."""
    if n_obs <= 0:
        return []
    fractions = BOUNDARY_DENSE_FRACTIONS if boundary_dense else UNIFORM_6_FRACTIONS
    positions = sorted({min(n_obs - 1, max(0, int(round(f * (n_obs - 1))))) for f in fractions})
    return positions


def load_run_matched_segments(
    db_path: Path,
    *,
    match_id: str | None = None,
    evidence_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load matched segments with frame ranges and optional L2 rule attribution."""
    uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        if match_id is None:
            mrows = conn.execute("SELECT match_id, revision FROM matches").fetchall()
            if len(mrows) != 1:
                raise ValueError(f"Expected 1 match in {db_path}, found {mrows}")
            match_id, rev = str(mrows[0][0]), int(mrows[0][1])
        else:
            row = conn.execute(
                "SELECT revision FROM matches WHERE match_id=?", (match_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Match {match_id!r} absent in {db_path}")
            rev = int(row[0])

        decisions = {
            sid: json.loads(payload)
            for sid, payload in conn.execute(
                "SELECT d.segment_id, d.json FROM dual_stream_decisions d "
                "WHERE d.match_id=? AND d.revision=(SELECT MAX(q.revision) FROM dual_stream_decisions q "
                "WHERE q.match_id=d.match_id AND q.segment_id=d.segment_id AND q.revision<=?)",
                (match_id, rev),
            )
        }
        segments = {
            sid: json.loads(payload)
            for sid, payload in conn.execute(
                "SELECT segment_id, segment_json FROM dual_stream_segments "
                "WHERE match_id=? AND created_revision<=?",
                (match_id, rev),
            )
        }
        profiles = {
            pid: json.loads(payload)
            for pid, payload in conn.execute(
                "SELECT p.player_id, p.json FROM dual_stream_profiles p "
                "WHERE p.match_id=? AND p.revision=(SELECT MAX(q.revision) FROM dual_stream_profiles q "
                "WHERE q.match_id=p.match_id AND q.player_id=p.player_id AND q.revision<=?)",
                (match_id, rev),
            )
        }

    # Optional L2 rule attribution from input-<clip>.json switch_decisions
    rule_by_seg: dict[str, str] = {}
    if evidence_dir is not None and evidence_dir.is_dir():
        for inp in sorted(evidence_dir.glob("input-*.json")):
            payload = json.loads(inp.read_text(encoding="utf-8"))
            clip = str(payload.get("clip", ""))
            for tr in payload.get("track_splits", []):
                tid = int(tr["track_id"])
                accepted_rules = [
                    str(dec.get("rule", ""))
                    for dec in tr.get("switch_decisions", [])
                    if dec.get("outcome") == "accepted" and dec.get("rule")
                ]
                rule_label = "|".join(sorted(set(accepted_rules))) if accepted_rules else "unsplit"
                for sub in tr.get("subsegments", []):
                    sid = f"{clip}_{tid}_{int(sub['start_frame'])}"
                    rule_by_seg[sid] = rule_label

    rows: list[dict[str, Any]] = []
    for sid, dec in sorted(decisions.items()):
        if dec.get("outcome") != "matched_existing":
            continue
        seg = segments.get(sid)
        if seg is None:
            continue
        pid = dec.get("target_player_id")
        prof = profiles.get(pid, {})
        obs = seg.get("observations") or []
        frames = [int(o["frame_idx"]) for o in obs]
        start_f = int(seg.get("start_frame", min(frames) if frames else 0))
        end_f = int(seg.get("end_frame", max(frames) if frames else 0))
        start_s = float(seg.get("start_time_s", 0.0))
        end_s = float(seg.get("end_time_s", start_s))
        rows.append(
            {
                "segment_id": sid,
                "clip": str(seg.get("video_id", sid.split("_")[0])),
                "track": int(seg.get("local_track_id", sid.split("_")[1])),
                "player_id": pid,
                "player_name": prof.get("display_name"),
                "jersey_number": prof.get("confirmed_jersey_number"),
                "start_frame": start_f,
                "end_frame": end_f,
                "frames": set(frames),
                "duration_s": round(end_s - start_s, 3),
                "n_obs": int(seg.get("observation_count", len(obs))),
                "l2_rule": rule_by_seg.get(sid, "unknown"),
            }
        )
    return rows


def build_paired_audit_plan(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    arm_a: str,
    arm_b: str,
    target_n: int = 80,
    seed: int = 20261202,
    dual_rater_fraction: float = 0.20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a paired, rule-stratified, blind-order audit plan across two arms.

    Matches segments sharing ``(clip, track)`` with maximum frame overlap, then
    stratifies by ``l2_rule`` (e.g. ``role_separation``, ``number_timeline``,
    ``physical_gap``, ``physical_teleport``, ``unsplit``) before filling up to
    ``target_n``. Returns ``(blind_plan, blinding_key)``.
    """
    by_ct_a: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_a:
        by_ct_a[(r["clip"], r["track"])].append(r)

    pairs: list[dict[str, Any]] = []
    used_a: set[str] = set()
    for rb in rows_b:
        cands = [
            ra
            for ra in by_ct_a.get((rb["clip"], rb["track"]), [])
            if ra["segment_id"] not in used_a
        ]
        best_a = None
        best_ov = 0
        for ra in cands:
            ov = len(ra["frames"] & rb["frames"])
            if ov > best_ov:
                best_ov = ov
                best_a = ra
        if best_a is None or best_ov <= 0:
            continue
        used_a.add(best_a["segment_id"])
        rule_bucket = rb["l2_rule"] if rb["l2_rule"] != "unknown" else best_a["l2_rule"]
        pairs.append(
            {
                "clip": rb["clip"],
                "track": rb["track"],
                "overlap_frames": best_ov,
                "rule_bucket": rule_bucket,
                "a": {k: v for k, v in best_a.items() if k != "frames"},
                "b": {k: v for k, v in rb.items() if k != "frames"},
            }
        )

    rng = random.Random(seed)
    by_rule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_rule[p["rule_bucket"]].append(p)
    for bucket in by_rule.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    # Round-robin across rules to guarantee coverage of rare rules like role_separation.
    rule_names = sorted(by_rule)
    while len(selected) < target_n and any(by_rule[r] for r in rule_names):
        for r in rule_names:
            if len(selected) >= target_n:
                break
            if by_rule[r]:
                selected.append(by_rule[r].pop(0))

    selected.sort(
        key=lambda item: (
            int(item["clip"]) if item["clip"].isdigit() else 0,
            item["track"],
            item["b"]["start_frame"],
        )
    )

    # Tag 20% for dual-annotator kappa
    n_dual = max(1, int(round(len(selected) * dual_rater_fraction))) if selected else 0
    dual_indices = set(rng.sample(range(len(selected)), min(n_dual, len(selected))))

    blind_plan: list[dict[str, Any]] = []
    blinding_key: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, 1):
        pair_id = f"pair_{idx:03d}"
        swap = rng.random() < 0.5
        slot1_arm, slot2_arm = (arm_b, arm_a) if swap else (arm_a, arm_b)
        slot1_row, slot2_row = (item["b"], item["a"]) if swap else (item["a"], item["b"])
        blind_plan.append(
            {
                "pair_id": pair_id,
                "clip": item["clip"],
                "track": item["track"],
                "overlap_frames": item["overlap_frames"],
                "rule_bucket": item["rule_bucket"],
                "dual_rater": (idx - 1) in dual_indices,
                "slot_1": {
                    "segment_id": slot1_row["segment_id"],
                    "player_name": slot1_row["player_name"],
                    "jersey_number": slot1_row["jersey_number"],
                    "duration_s": slot1_row["duration_s"],
                },
                "slot_2": {
                    "segment_id": slot2_row["segment_id"],
                    "player_name": slot2_row["player_name"],
                    "jersey_number": slot2_row["jersey_number"],
                    "duration_s": slot2_row["duration_s"],
                },
            }
        )
        blinding_key.append(
            {
                "pair_id": pair_id,
                "slot_1_arm": slot1_arm,
                "slot_2_arm": slot2_arm,
                "slot_1_segment_id": slot1_row["segment_id"],
                "slot_2_segment_id": slot2_row["segment_id"],
            }
        )
    return blind_plan, blinding_key


def score_blind_verdicts(
    *,
    arm_a_verdicts: dict[str, str],
    arm_b_verdicts: dict[str, str],
    arm_a_name: str = "baseline",
    arm_b_name: str = "candidate",
    paired_keys: list[tuple[str, str]] | None = None,
    rater2_verdicts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score identity contamination separately from double_bbox, with McNemar & kappa."""

    def arm_summary(verdicts: dict[str, str]) -> dict[str, Any]:
        n = len(verdicts)
        counts = Counter(verdicts.values())
        id_err = sum(v in IDENTITY_ERROR_VERDICTS for v in verdicts.values())
        bbox_err = sum(v in UPSTREAM_BBOX_VERDICTS for v in verdicts.values())
        any_err = sum(v in ALL_POLLUTION_VERDICTS for v in verdicts.values())
        return {
            "n": n,
            "counts": dict(counts),
            "identity_error_count": id_err,
            "identity_error_rate": round(id_err / n, 4) if n else None,
            "identity_error_wilson_95ci": wilson_ci(id_err, n),
            "identity_precision": round(1.0 - id_err / n, 4) if n else None,
            "upstream_double_bbox_count": bbox_err,
            "upstream_double_bbox_rate": round(bbox_err / n, 4) if n else None,
            "upstream_double_bbox_wilson_95ci": wilson_ci(bbox_err, n),
            "any_pollution_count": any_err,
            "any_pollution_rate": round(any_err / n, 4) if n else None,
            "any_pollution_wilson_95ci": wilson_ci(any_err, n),
        }

    # Build paired comparison on identity_error vs non-identity-error (and any_pollution)
    if paired_keys is None:
        shared = sorted(set(arm_a_verdicts) & set(arm_b_verdicts))
        paired_keys = [(sid, sid) for sid in shared]

    id_n01 = id_n10 = id_00 = id_11 = 0
    any_n01 = any_n10 = any_00 = any_11 = 0
    for key_a, key_b in paired_keys:
        va = arm_a_verdicts.get(key_a)
        vb = arm_b_verdicts.get(key_b)
        if va is None or vb is None:
            continue
        err_a = va in IDENTITY_ERROR_VERDICTS
        err_b = vb in IDENTITY_ERROR_VERDICTS
        if not err_a and err_b:
            id_n01 += 1
        elif err_a and not err_b:
            id_n10 += 1
        elif not err_a and not err_b:
            id_00 += 1
        else:
            id_11 += 1

        any_a = va in ALL_POLLUTION_VERDICTS
        any_b = vb in ALL_POLLUTION_VERDICTS
        if not any_a and any_b:
            any_n01 += 1
        elif any_a and not any_b:
            any_n10 += 1
        elif not any_a and not any_b:
            any_00 += 1
        else:
            any_11 += 1

    kappa_report = None
    if rater2_verdicts:
        # Compare against combined arm verdicts keyed by segment/pair key
        rater1 = {**arm_a_verdicts, **arm_b_verdicts}
        overlap = sorted(set(rater1) & set(rater2_verdicts))
        if overlap:
            r1_4 = [rater1[k] for k in overlap]
            r2_4 = [rater2_verdicts[k] for k in overlap]
            r1_bin = ["id_error" if v in IDENTITY_ERROR_VERDICTS else "ok" for v in r1_4]
            r2_bin = ["id_error" if v in IDENTITY_ERROR_VERDICTS else "ok" for v in r2_4]
            kappa_report = {
                "overlap_n": len(overlap),
                "four_class": cohens_kappa(r1_4, r2_4),
                "binary_identity_error": cohens_kappa(r1_bin, r2_bin),
            }

    return {
        "schema": "blind-audit-score-v1",
        "arms": {
            arm_a_name: arm_summary(arm_a_verdicts),
            arm_b_name: arm_summary(arm_b_verdicts),
        },
        "paired_comparison": {
            "n_pairs": id_00 + id_01_sum(id_n01, id_n10) + id_11,
            "identity_error": {
                "both_ok": id_00,
                "both_error": id_11,
                **mcnemar_exact(id_n01, id_n10),
            },
            "any_pollution": {
                "both_clean": any_00,
                "both_polluted": any_11,
                **mcnemar_exact(any_n01, any_n10),
            },
        },
        "dual_rater_kappa": kappa_report,
    }


def id_01_sum(a: int, b: int) -> int:
    return a + b


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
