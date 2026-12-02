"""Quantitative GT-join purity, coverage, and hard-conflict evaluation.

This module sits strictly on the evaluation side of the firewall: it reads
frozen machine outputs (``player-library.sqlite3`` or ``segments.csv``) first,
computes corpus coverage and machine hard conflicts without touching labels,
and only then joins human track-level ground truth to score purity,
fragmentation, pair errors, and global one-to-one Hungarian accuracy.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_identity(raw: str) -> str:
    """Canonicalize ``20250501_LAL_MIN:LAL:23`` and ``LAL 23`` to ``LAL:23``."""
    text = (raw or "").strip()
    if not text:
        return ""
    if ":" in text:
        parts = [part for part in text.split(":") if part]
        if len(parts) >= 2:
            return f"{parts[-2]}:{parts[-1]}"
    parts = text.split()
    if len(parts) == 2:
        return f"{parts[0]}:{parts[1]}"
    return text


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [
                name
                for name in archive.namelist()
                if name.endswith("annotations.csv") and not name.startswith("__MACOSX")
            ]
            if not candidates:
                raise ValueError(f"No annotations.csv found inside zip: {path}")
            preferred = next((name for name in candidates if name == "truth/annotations.csv"), None)
            target = preferred or sorted(candidates)[0]
            text = archive.read(target).decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_track_labels(
    annotations: Sequence[Path] = (),
    extra_labels: Sequence[Path] = (),
) -> tuple[dict[tuple[str, int], str], dict[str, Any]]:
    """Load and merge single-identity track labels from CSV/ZIP and JSON sheets.

    Returns ``(clean_labels, hygiene_summary)`` where ``clean_labels`` keeps only
    tracks with exactly one unambiguous human identity.
    """
    raw_sets: dict[tuple[str, int], set[str]] = defaultdict(set)
    hygiene: dict[str, Any] = {
        "annotation_files": [str(path) for path in annotations],
        "extra_label_files": [str(path) for path in extra_labels],
        "raw_annotation_rows": 0,
        "raw_extra_rows": 0,
        "excluded_non_identified": 0,
        "excluded_by_flag": Counter(),
        "empty_identity": 0,
        "conflicting_tracks": [],
    }

    for path in annotations:
        for row in _read_csv_rows(path):
            hygiene["raw_annotation_rows"] += 1
            if (row.get("status") or "").strip() != "identified":
                hygiene["excluded_non_identified"] += 1
                continue
            gt = normalize_identity(row.get("person_gt_id") or "")
            if not gt:
                hygiene["empty_identity"] += 1
                continue
            raw_sets[(str(row["video_id"]).strip(), int(row["track_id"]))].add(gt)

    for path in extra_labels:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            hygiene["raw_extra_rows"] += 1
            flag = (row.get("flag") or "").strip()
            if flag:
                hygiene["excluded_by_flag"][flag] += 1
                continue
            gt = normalize_identity(row.get("identity") or "")
            if not gt:
                hygiene["empty_identity"] += 1
                continue
            raw_sets[(str(row["clip"]).strip(), int(row["track"]))].add(gt)

    clean: dict[tuple[str, int], str] = {}
    for key, values in sorted(raw_sets.items()):
        if len(values) == 1:
            clean[key] = next(iter(values))
        else:
            hygiene["conflicting_tracks"].append(
                {"clip": key[0], "track": key[1], "identities": sorted(values)}
            )

    hygiene["excluded_by_flag"] = dict(hygiene["excluded_by_flag"])
    hygiene["single_identity_tracks"] = len(clean)
    return clean, hygiene


def load_segments_from_csv(path: Path) -> list[dict[str, Any]]:
    """Read segment rows from a gallery ``segments.csv`` export."""
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            obs = int(row["observations"]) if (row.get("observations") or "").strip() else 1
            rows.append(
                {
                    "segment_id": str(row["segment_id"]),
                    "clip_id": str(row["clip_id"]),
                    "track_id": int(row["track_id"]),
                    "observations": obs,
                    "player_id": (row.get("player_id") or "").strip() or None,
                    "outcome": (row.get("outcome") or "").strip(),
                    "role": (row.get("role") or "unknown").strip(),
                    "team": (row.get("team") or "UNKNOWN").strip(),
                    "is_transition": (row.get("is_transition") or "").strip().lower() == "true",
                }
            )
    return rows


def _resolve_match_id(conn: sqlite3.Connection, match_id: str | None) -> tuple[str, int]:
    rows = conn.execute("SELECT match_id, revision FROM matches ORDER BY match_id").fetchall()
    if not rows:
        raise ValueError("Database contains no matches")
    if match_id is None:
        if len(rows) > 1:
            ids = [str(row[0]) for row in rows]
            raise ValueError(f"Multiple matches in DB {ids}; pass --match-id explicitly")
        return str(rows[0][0]), int(rows[0][1])
    for mid, rev in rows:
        if str(mid) == match_id:
            return str(mid), int(rev)
    raise ValueError(f"Match {match_id!r} not found in database")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _compute_hard_conflicts(
    rows: list[dict[str, Any]],
    frames_by_segment: dict[str, set[int]],
    confirmed_numbers_by_profile: dict[str, int | None],
) -> dict[str, Any]:
    assigned_by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["player_id"]:
            assigned_by_profile[row["player_id"]].append(row)

    team_conflicts = []
    role_conflicts = []
    number_conflicts = []
    physical_conflicts = []

    for pid, members in sorted(assigned_by_profile.items()):
        teams = {str(m["team"]).upper() for m in members} - {"", "UNKNOWN", "NONE"}
        if len(teams) > 1:
            team_conflicts.append({"player_id": pid, "teams": sorted(teams)})

        roles = {str(m["role"]).lower() for m in members} - {"", "unknown", "unknown_role"}
        if {"referee", "player"} <= roles:
            role_conflicts.append({"player_id": pid, "roles": sorted(roles)})

        nums: set[int] = set()
        if confirmed_numbers_by_profile.get(pid) is not None:
            nums.add(int(confirmed_numbers_by_profile[pid]))  # type: ignore[arg-type]
        for m in members:
            if m.get("ocr_number") is not None and float(m.get("ocr_conf") or 0.0) >= 0.85:
                nums.add(int(m["ocr_number"]))
        if len(nums) > 1:
            number_conflicts.append({"player_id": pid, "numbers": sorted(nums)})

        by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in members:
            by_clip[m["clip_id"]].append(m)
        for clip_id, clip_members in by_clip.items():
            for idx, seg_a in enumerate(clip_members):
                fa = frames_by_segment.get(seg_a["segment_id"], set())
                for seg_b in clip_members[idx + 1 :]:
                    fb = frames_by_segment.get(seg_b["segment_id"], set())
                    if fa & fb:
                        physical_conflicts.append(
                            {
                                "player_id": pid,
                                "video_id": clip_id,
                                "a": seg_a["segment_id"],
                                "b": seg_b["segment_id"],
                            }
                        )

    transition_assigned = sorted(
        row["segment_id"] for row in rows if row["is_transition"] and row["player_id"]
    )
    all_passed = not (
        team_conflicts
        or role_conflicts
        or number_conflicts
        or physical_conflicts
        or transition_assigned
    )
    return {
        "all_passed": all_passed,
        "physical_conflicts": physical_conflicts,
        "number_conflicts": number_conflicts,
        "role_conflicts": role_conflicts,
        "team_conflicts": team_conflicts,
        "transition_assigned": transition_assigned,
        "counts": {
            "physical": len(physical_conflicts),
            "number": len(number_conflicts),
            "role": len(role_conflicts),
            "team": len(team_conflicts),
            "transition_assigned": len(transition_assigned),
        },
    }


def load_segments_from_sqlite(
    db_path: Path,
    *,
    match_id: str | None = None,
    revision: int | None = None,
    role_team_path: Path | None = None,
    machine_checks_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Read segments, latest decisions, and hard conflicts from a frozen SQLite DB."""
    uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        resolved_match, latest_rev = _resolve_match_id(conn, match_id)
        rev = latest_rev if revision is None else revision
        if rev < 0 or rev > latest_rev:
            raise ValueError(f"Revision {rev} outside committed history [0, {latest_rev}]")

        decisions: dict[str, dict[str, Any]] = {}
        for sid, payload in conn.execute(
            "SELECT d.segment_id, d.json FROM dual_stream_decisions d "
            "WHERE d.match_id=? AND d.revision=(SELECT MAX(q.revision) FROM dual_stream_decisions q "
            "WHERE q.match_id=d.match_id AND q.segment_id=d.segment_id AND q.revision<=?) "
            "ORDER BY d.segment_id",
            (resolved_match, rev),
        ):
            decisions[sid] = json.loads(payload)

        confirmed_numbers: dict[str, int | None] = {}
        if _table_exists(conn, "dual_stream_profiles"):
            for pid, payload in conn.execute(
                "SELECT p.player_id, p.json FROM dual_stream_profiles p "
                "WHERE p.match_id=? AND p.revision=(SELECT MAX(q.revision) FROM dual_stream_profiles q "
                "WHERE q.match_id=p.match_id AND q.player_id=p.player_id AND q.revision<=?)",
                (resolved_match, rev),
            ):
                prof = json.loads(payload)
                confirmed_numbers[str(pid)] = prof.get("confirmed_jersey_number")

        meta_map: dict[str, tuple[str, str, bool]] = {}
        if _table_exists(conn, "dual_stream_segment_metadata"):
            for msid, mrole, mteam, mtrans in conn.execute(
                "SELECT m.segment_id, m.role, m.team, m.is_transition "
                "FROM dual_stream_segment_metadata m "
                "WHERE m.match_id=? AND m.revision=(SELECT MAX(q.revision) "
                "FROM dual_stream_segment_metadata q WHERE q.match_id=m.match_id "
                "AND q.segment_id=m.segment_id AND q.revision<=?)",
                (resolved_match, rev),
            ):
                meta_map[str(msid)] = (
                    str(mrole or "unknown"),
                    str(mteam or "UNKNOWN"),
                    bool(mtrans),
                )

        if not meta_map and role_team_path and role_team_path.is_file():
            rt_payload = json.loads(role_team_path.read_text(encoding="utf-8"))
            roles_d = rt_payload.get("roles", {})
            teams_d = rt_payload.get("teams", {})
            for sid in set(roles_d) | set(teams_d):
                meta_map[sid] = (
                    str(roles_d.get(sid, "unknown")),
                    str(teams_d.get(sid, "UNKNOWN")),
                    False,
                )

        rows: list[dict[str, Any]] = []
        frames_by_segment: dict[str, set[int]] = {}
        for sid, seg_raw, feat_raw in conn.execute(
            "SELECT segment_id, segment_json, feature_json FROM dual_stream_segments "
            "WHERE match_id=? AND created_revision<=? ORDER BY segment_id",
            (resolved_match, rev),
        ):
            seg = json.loads(seg_raw)
            feat = json.loads(feat_raw)
            dec = decisions.get(sid, {})
            outcome = str(dec.get("outcome") or "")
            player_id = dec.get("target_player_id")
            if not player_id and outcome == "created_new":
                player_id = (dec.get("evidence") or {}).get("new_player_id")
            jersey = feat.get("jersey") or {}
            role, team, is_trans = meta_map.get(sid, ("unknown", "UNKNOWN", False))
            obs_list = seg.get("observations") or []
            frames_by_segment[sid] = {int(o["frame_idx"]) for o in obs_list}
            obs_count = int(seg.get("observation_count") or len(obs_list))
            rows.append(
                {
                    "segment_id": str(sid),
                    "clip_id": str(seg["video_id"]),
                    "track_id": int(seg["local_track_id"]),
                    "observations": obs_count,
                    "player_id": str(player_id) if player_id else None,
                    "outcome": outcome,
                    "role": role,
                    "team": team,
                    "is_transition": is_trans,
                    "ocr_number": jersey.get("number"),
                    "ocr_conf": float(jersey.get("confidence") or 0.0),
                }
            )

    computed_checks = _compute_hard_conflicts(rows, frames_by_segment, confirmed_numbers)
    if machine_checks_path and machine_checks_path.is_file():
        external_checks = json.loads(machine_checks_path.read_text(encoding="utf-8"))
        computed_checks["external_machine_checks"] = external_checks

    corpus_meta = {
        "source": "sqlite",
        "database": str(db_path),
        "database_sha256": file_sha256(db_path),
        "match_id": resolved_match,
        "revision": rev,
    }
    return corpus_meta, rows, computed_checks


def _pair_errors_and_majority(
    assigned_items: list[dict[str, Any]],
    *,
    weight_key: str | None = None,
) -> dict[str, Any]:
    profile_to_id: dict[str, Counter[str]] = defaultdict(Counter)
    id_to_profiles: dict[str, set[str]] = defaultdict(set)
    id_profile_weights: dict[tuple[str, str], int] = Counter()

    for item in assigned_items:
        weight = int(item[weight_key]) if weight_key else 1
        pid = item["player_id"]
        ident = item["identity"]
        profile_to_id[pid][ident] += weight
        id_to_profiles[ident].add(pid)
        id_profile_weights[(ident, pid)] += weight

    total_weight = sum(sum(c.values()) for c in profile_to_id.values())
    majority_correct = 0
    mixed_pairs = 0
    strict_mixed_profiles = 0
    per_profile: dict[str, Any] = {}

    for pid, counts in sorted(profile_to_id.items()):
        subtotal = sum(counts.values())
        top_id, top_count = counts.most_common(1)[0]
        majority_correct += top_count
        mixed_pairs += subtotal * (subtotal - 1) // 2 - sum(
            v * (v - 1) // 2 for v in counts.values()
        )
        if len(counts) > 1:
            strict_mixed_profiles += 1
        per_profile[pid] = {
            "weight": subtotal,
            "majority_identity": top_id,
            "majority_share": round(top_count / subtotal, 4) if subtotal else None,
            "identities": dict(counts),
        }

    split_pairs = 0
    per_identity: dict[str, Any] = {}
    for ident, pids in sorted(id_to_profiles.items()):
        weights = [id_profile_weights[(ident, p)] for p in pids]
        total_id = sum(weights)
        split_pairs += total_id * (total_id - 1) // 2 - sum(w * (w - 1) // 2 for w in weights)
        per_identity[ident] = {
            "profiles": len(pids),
            "extra_profiles": max(0, len(pids) - 1),
            "weight": total_id,
        }

    # Global 1-to-1 Hungarian alignment (same semantics as app/evaluation/mupnit.py)
    profiles = sorted(profile_to_id)
    identities = sorted(id_to_profiles)
    one_to_one_correct = 0
    mapping: dict[str, str] = {}
    if profiles and identities:
        mat = np.array(
            [[profile_to_id[p][g] for g in identities] for p in profiles], dtype=np.int64
        )
        rr, cc = linear_sum_assignment(mat, maximize=True)
        for a, b in zip(rr, cc, strict=True):
            if mat[a, b] > 0:
                one_to_one_correct += int(mat[a, b])
                mapping[profiles[a]] = identities[b]

    purity = round(majority_correct / total_weight, 4) if total_weight else None
    return {
        "assigned_weight": total_weight,
        "majority_correct": majority_correct,
        "purity": purity,
        "impurity": round(1.0 - majority_correct / total_weight, 4) if total_weight else None,
        "mixed_pairs": mixed_pairs,
        "split_pairs": split_pairs,
        "extra_profiles": sum(v["extra_profiles"] for v in per_identity.values()),
        "strict_mixed_profiles": strict_mixed_profiles,
        "profiles_with_labels": len(profiles),
        "identities_with_labels": len(identities),
        "one_to_one_correct": one_to_one_correct,
        "one_to_one_accuracy": round(one_to_one_correct / total_weight, 4)
        if total_weight
        else None,
        "profile_to_gt_one_to_one": mapping,
        "per_profile": per_profile,
        "per_identity": per_identity,
    }


def score_dataset_purity(
    segments: list[dict[str, Any]],
    labels: dict[tuple[str, int], str],
    *,
    label_meta: dict[str, Any] | None = None,
    hard_conflicts: dict[str, Any] | None = None,
    corpus_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute corpus coverage, GT-joined segment & observation purity, and conflicts."""
    corpus_segs = len(segments)
    corpus_assigned = sum(1 for row in segments if row.get("player_id"))
    corpus_obs = sum(int(row.get("observations") or 0) for row in segments)
    corpus_assigned_obs = sum(
        int(row.get("observations") or 0) for row in segments if row.get("player_id")
    )
    active_profiles = len({row["player_id"] for row in segments if row.get("player_id")})

    labeled_items: list[dict[str, Any]] = []
    for row in segments:
        key = (str(row["clip_id"]), int(row["track_id"]))
        identity = labels.get(key)
        if not identity:
            continue
        labeled_items.append(
            {
                "clip": key[0],
                "track": key[1],
                "segment_id": row["segment_id"],
                "observations": int(row.get("observations") or 0),
                "identity": identity,
                "player_id": row.get("player_id"),
                "outcome": row.get("outcome", ""),
            }
        )

    assigned = [item for item in labeled_items if item["player_id"]]
    labeled_obs_total = sum(item["observations"] for item in labeled_items)
    labeled_obs_assigned = sum(item["observations"] for item in assigned)

    seg_stats = _pair_errors_and_majority(assigned, weight_key=None)
    obs_stats = _pair_errors_and_majority(assigned, weight_key="observations")

    labeled_seg_total = len(labeled_items)
    labeled_seg_assigned = len(assigned)

    return {
        "schema": "dataset-purity-v1",
        "labels_read": True,
        "corpus": {
            **(corpus_meta or {}),
            "segments": corpus_segs,
            "assigned_segments": corpus_assigned,
            "segment_assignment_rate": (
                round(corpus_assigned / corpus_segs, 4) if corpus_segs else None
            ),
            "observations": corpus_obs,
            "assigned_observations": corpus_assigned_obs,
            "observation_assignment_rate": (
                round(corpus_assigned_obs / corpus_obs, 4) if corpus_obs else None
            ),
            "active_profiles": active_profiles,
        },
        "label_hygiene": label_meta or {"single_identity_tracks": len(labels)},
        "labeled_segment_level": {
            "labeled_tracks": len({(i["clip"], i["track"]) for i in labeled_items}),
            "labeled_segments": labeled_seg_total,
            "labeled_assigned": labeled_seg_assigned,
            "labeled_deferred": labeled_seg_total - labeled_seg_assigned,
            "labeled_coverage": (
                round(labeled_seg_assigned / labeled_seg_total, 4) if labeled_seg_total else None
            ),
            "one_to_one_recall_against_labeled": (
                round(seg_stats["one_to_one_correct"] / labeled_seg_total, 4)
                if labeled_seg_total
                else None
            ),
            **seg_stats,
        },
        "labeled_observation_level": {
            "labeled_observations": labeled_obs_total,
            "labeled_assigned_observations": labeled_obs_assigned,
            "labeled_deferred_observations": labeled_obs_total - labeled_obs_assigned,
            "labeled_obs_coverage": (
                round(labeled_obs_assigned / labeled_obs_total, 4) if labeled_obs_total else None
            ),
            "one_to_one_obs_recall_against_labeled": (
                round(obs_stats["one_to_one_correct"] / labeled_obs_total, 4)
                if labeled_obs_total
                else None
            ),
            **obs_stats,
        },
        "hard_conflicts": hard_conflicts,
    }
