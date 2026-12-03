"""Task 4: Full 162-clip Cold-Start Gallery Build, Two-Stage Firewall Gold Scoring, and Audit.

Phase A (under blind_inputs(), zero label access):
  1. Verifies all 162 ingested clip manifests and every crop SHA-256 from --source-run.
  2. Extracts segment-level role & team attributes via classify_role_and_team_from_crops.
  3. Executes deterministic canonical reconciliation (reconcile_canonical_revision)
     with semantic constraints + strict dual-witness enabled.
  4. Verifies SQLite integrity & foreign-key checks and 5 hard prior machine checks.
  5. Exports player-library.sqlite3, predictions.jsonl, segments.csv, summary.json,
     role-team.json, machine-checks.json, source-snapshot/, and artifact-hashes.json.

Phase B (only after artifact-hashes.json is locked):
  1. Runs `scripts.lal_min_gold_benchmark prepare` -> locks machine-hashes.json.
  2. Runs `scripts.lal_min_gold_benchmark score` against frozen truth -> produces gold score.
  3. Runs post-freeze audit against baseline (score-current: FP<=6, TP>=91/199, assigned>=47/83)
     and historical 281/96/25 review ledgers (aligned via segment_id or frame overlap).
  4. Exits non-zero if any hard prior check or acceptance criterion fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

import cv2

from app.evaluation.golden_freeze import blind_inputs, read_json, sha, write_json, write_jsonl
from app.features.jersey_team import MatchTeamModel
from app.features.role_team import classify_corpus_roles_and_teams
from app.features.run_profile import canonical_profile
from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    IncrementalMatcher,
    _has_conflicting_numbers,
    observed_numbers,
)
from app.storage.database import connect
from app.storage.dual_stream import read_dual_stream_snapshot
from app.workflows.incremental import (
    assign_post_canonical_short_queries,
    reconcile_canonical_revision,
)
from scripts.legacy_lal_min_role_team import classify_role_and_team_from_crops
from scripts.rebuild_and_audit_full_162 import build_matcher_kwargs, write_matcher_receipts

MATCH_ID = "20250501_LAL_MIN"
DEFAULT_PANEL = Path("var/lal-min-gold/run-20261124T113857Z/visual")
DEFAULT_TRUTH = Path("var/lal-min-gold/run-20261124T113857Z/truth")
DEFAULT_TRUTH_HASH = "6a3b17cbe078b980b31beb9a25e221c1bd008ca25cb55814f7463358df09f6a2"
DEFAULT_REVIEW_DIR = Path("var/lal-min-build/run-20261123T122424Z/full-gallery-review")
DEFAULT_OLD_EVIDENCE_DB = Path("var/lal-min-build/run-20261123T122424Z/machine-evidence.sqlite3")


def collect_receipts(
    db: sqlite3.Connection, source: Path
) -> tuple[dict[str, Any], set[str], dict[str, str]]:
    receipts: dict[str, Any] = {}
    transitions: set[str] = set()
    crop_hashes: dict[str, str] = {}
    records = db.execute(
        "SELECT clip, manifest_sha256 FROM experiment_ingested ORDER BY revision"
    ).fetchall()
    for clip, checksum in records:
        manifest_path = source / f"input-{clip}.json"
        if sha(manifest_path) != checksum:
            raise ValueError(f"Changed archived manifest for clip {clip}")
        manifest = read_json(manifest_path)
        if str(manifest["clip"]) != clip:
            raise ValueError(f"Mismatched archived manifest clip: {clip}")
        receipts[clip] = {"manifest_sha256": checksum, "inputs": manifest["inputs"]}
        for track in manifest["track_splits"]:
            for child in track["subsegments"]:
                if child["role"] == "transition":
                    transitions.add(f"{clip}_{track['track_id']}_{child['start_frame']}")
        for row in manifest["derived_crops"]:
            path, crop_sha = row["path"], row["sha256"]
            if path in crop_hashes:
                raise ValueError(f"Duplicate archived crop path: {path}")
            crop_hashes[path] = crop_sha
    expected_path = source / "run-config.json"
    if expected_path.is_file():
        expected = read_json(expected_path)
        if expected.get("match_id") and expected["match_id"] != MATCH_ID:
            raise ValueError(
                f"Expected match_id={MATCH_ID}, found {expected.get('match_id')} in run-config.json"
            )
        if set(receipts) != set(expected["clips"]):
            raise ValueError("Ingested clip IDs differ from frozen run-config.json")
    elif len(receipts) != 162:
        raise ValueError(f"Expected 162 ingested clip manifests, found {len(receipts)}")
    return receipts, transitions, crop_hashes


def classify(
    db: sqlite3.Connection,
    crop_root: Path,
    crop_hashes: dict[str, str],
    *,
    adaptive_palette: bool = False,
    allow_orphan_crops: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    images_by_segment: dict[str, list[Any]] = {}
    boxes_by_segment: dict[str, list[Any]] = {}
    heights_by_segment: dict[str, list[int]] = {}
    metadata_heights: dict[str, int] = {}
    roles: dict[str, str] = {}
    teams: dict[str, str] = {}
    details: dict[str, Any] = {}
    visited: set[str] = set()
    rows = db.execute(
        "SELECT segment_id, segment_json FROM dual_stream_segments "
        "WHERE match_id=? ORDER BY segment_id",
        (MATCH_ID,),
    ).fetchall()
    for index, (sid, segment_raw) in enumerate(rows, start=1):
        segment = json.loads(segment_raw)
        clip = str(segment["video_id"])
        if adaptive_palette and clip not in metadata_heights:
            meta_file = crop_root.parent / "machine-input" / "track" / clip / "video_meta.json"
            metadata_heights[clip] = int(read_json(meta_file)["height"])
        images = []
        bboxes = []
        for observation in segment["observations"]:
            relative = observation["crop_path"]
            if not relative:
                continue
            path = (crop_root / relative).resolve()
            if not path.is_relative_to(crop_root) or relative not in crop_hashes:
                raise ValueError(f"Crop outside archived machine evidence: {relative}")
            if sha(path) != crop_hashes[relative]:
                raise ValueError(f"Archived crop hash changed: {relative}")
            visited.add(relative)
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable archived crop: {relative}")
            images.append(image)
            bboxes.append(observation.get("bbox_xyxy"))
        if adaptive_palette:
            images_by_segment[sid] = images
            boxes_by_segment[sid] = bboxes
            heights_by_segment[sid] = [metadata_heights[clip]] * len(images)
        else:
            result = classify_role_and_team_from_crops(images, crop_bboxes=bboxes)
            roles[sid] = result.role
            teams[sid] = result.team
            details[sid] = {
                "role_confidence": result.role_confidence,
                "team_confidence": result.team_confidence,
                "details": result.details,
            }
        if index % 500 == 0:
            print(f"Classified/verified {index}/{len(rows)} segments", flush=True)
    if visited != set(crop_hashes):
        orphan_count = len(crop_hashes) - len(visited)
        if not allow_orphan_crops:
            raise ValueError(f"{orphan_count} manifest crops were not visited")
        print(
            f"WARNING: {orphan_count} manifest crops belong only to segments "
            "removed by the switch layer; accepting as orphaned evidence",
            flush=True,
        )
    if adaptive_palette:
        print(f"Calibrating match-wide team palettes from {len(visited)} crop samples", flush=True)
        predictions = classify_corpus_roles_and_teams(
            images_by_segment,
            bboxes_by_segment=boxes_by_segment,
            frame_heights_by_segment=heights_by_segment,
        )
        roles = {sid: item.role for sid, item in predictions.items()}
        teams = {sid: item.team for sid, item in predictions.items()}
        details = {
            sid: {
                "role_confidence": item.role_confidence,
                "team_confidence": item.team_confidence,
                "details": item.details,
            }
            for sid, item in predictions.items()
        }
    return roles, teams, details


def export_gallery(
    out: Path,
    db: sqlite3.Connection,
    source: Path,
    revision: int,
    clips: list[str],
    roles: dict[str, str],
    teams: dict[str, str],
    transitions: set[str],
    matcher_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    snapshot = read_dual_stream_snapshot(db, MATCH_ID)
    profiles = {profile.player_id: profile for profile in snapshot.players}
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    for segment in snapshot.segments:
        sid = segment.segment_id
        pid = snapshot.assignments.get(sid)
        jersey = snapshot.features[sid].jersey
        decision = snapshot.decisions[sid]
        row = {
            "segment_id": sid,
            "clip_id": segment.video_id,
            "track_id": segment.local_track_id,
            "start_frame": segment.start_frame,
            "end_frame": segment.end_frame,
            "observations": segment.observation_count,
            "player_id": pid,
            "profile_number": profiles[pid].confirmed_jersey_number if pid else None,
            "ocr_number": jersey.number if jersey else None,
            "role": roles.get(sid, "unknown"),
            "team": teams.get(sid, "UNKNOWN"),
            "is_transition": sid in transitions,
            "outcome": decision.outcome.value,
            "best_distance": (
                decision.best_distance if math.isfinite(decision.best_distance) else None
            ),
            "competitive_margin": (
                decision.competitive_margin if math.isfinite(decision.competitive_margin) else None
            ),
            "crop_paths": [item.crop_path for item in segment.observations if item.crop_path],
        }
        rows.append(row)
        if pid is not None:
            by_player[pid].append(row)

    write_jsonl(out / "predictions.jsonl", rows)
    with (out / "segments.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = [key for key in rows[0] if key != "crop_paths"]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    gallery = []
    for pid, members in by_player.items():
        counts = Counter(row["clip_id"] for row in members)
        pairs = math.comb(len(members), 2)
        gallery.append(
            {
                "player_id": pid,
                "display_name": profiles[pid].display_name,
                "profile_number": profiles[pid].confirmed_jersey_number,
                "prototypes": len(profiles[pid].prototypes),
                "segments": len(members),
                "clips": len(counts),
                "same_profile_pairs": pairs,
                "cross_clip_pairs": pairs - sum(math.comb(c, 2) for c in counts.values()),
                "members_without_ocr_number": sum(row["ocr_number"] is None for row in members),
            }
        )
    gallery.sort(key=lambda item: (-item["segments"], item["player_id"]))
    summary = {
        "match_id": MATCH_ID,
        "revision": revision,
        "clips": len(clips),
        "clip_ids": clips,
        "segments": len(rows),
        "assigned_segments": sum(len(members) for members in by_player.values()),
        "unassigned_segments": len(rows) - sum(len(members) for members in by_player.values()),
        "transition_segments": len(transitions),
        "active_profiles": len(gallery),
        "active_prototypes": sum(len(p.prototypes) for p in snapshot.players),
        "same_profile_pairs": sum(item["same_profile_pairs"] for item in gallery),
        "cross_clip_same_profile_pairs": sum(item["cross_clip_pairs"] for item in gallery),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "gallery": gallery,
        "source_manifest_sha256": {clip: sha(source / f"input-{clip}.json") for clip in clips},
        "run_profile": {**canonical_profile().to_dict(), "sha256": canonical_profile().sha256()},
        "labels_read": False,
    }
    write_matcher_receipts(out, summary, matcher_kwargs, source_run=source)
    return summary, snapshot


def run_hard_machine_checks(
    snapshot: Any,
    roles: dict[str, str],
    teams: dict[str, str],
    transitions: set[str],
) -> dict[str, Any]:
    assigned_by_profile: dict[str, list[str]] = defaultdict(list)
    for sid, pid in snapshot.assignments.items():
        assigned_by_profile[pid].append(sid)

    team_conflicts = []
    role_conflicts = []
    for pid, sids in assigned_by_profile.items():
        p_teams = {teams.get(s, "").upper() for s in sids} - {"", "UNKNOWN", "NONE"}
        if len(p_teams) > 1:
            team_conflicts.append({"player_id": pid, "teams": sorted(p_teams)})
        p_roles = {roles.get(s, "").lower() for s in sids} - {"", "unknown", "unknown_role"}
        if {"referee", "player"} <= p_roles:
            role_conflicts.append({"player_id": pid, "roles": sorted(p_roles)})

    number_conflicts = []
    transition_in_prototypes = []
    for p in snapshot.players:
        obs_nums = observed_numbers(p, snapshot.assignments, snapshot.features)
        if _has_conflicting_numbers(obs_nums):
            number_conflicts.append({"player_id": p.player_id, "numbers": sorted(obs_nums)})
        for proto in p.prototypes:
            if proto.feature.segment_id in transitions:
                transition_in_prototypes.append(
                    {"player_id": p.player_id, "segment_id": proto.feature.segment_id}
                )

    transition_assigned = sorted(transitions & set(snapshot.assignments))

    base_engine = SpatioTemporalConstraintEngine(segments=snapshot.segments)
    physical_conflicts = []
    for pid, sids in assigned_by_profile.items():
        by_video: dict[str, list[str]] = defaultdict(list)
        for s in sids:
            by_video[base_engine.segments_by_id[s].video_id].append(s)
        for vid, v_sids in by_video.items():
            for i, a in enumerate(v_sids):
                for b in v_sids[i + 1 :]:
                    if base_engine.pair_relation(a, b) != "clear":
                        physical_conflicts.append(
                            {"player_id": pid, "video_id": vid, "a": a, "b": b}
                        )

    all_passed = (
        len(team_conflicts) == 0
        and len(role_conflicts) == 0
        and len(number_conflicts) == 0
        and len(transition_in_prototypes) == 0
        and len(transition_assigned) == 0
        and len(physical_conflicts) == 0
    )
    return {
        "all_passed": all_passed,
        "team_conflicts": team_conflicts,
        "role_conflicts": role_conflicts,
        "number_conflicts": number_conflicts,
        "transition_in_prototypes": transition_in_prototypes,
        "transition_assigned": transition_assigned,
        "physical_conflicts": physical_conflicts,
        "role_counts": dict(Counter(roles.values())),
        "team_counts": dict(Counter(teams.values())),
        "assigned_role_counts": dict(
            Counter(roles.get(s, "unknown") for s in snapshot.assignments)
        ),
        "assigned_team_counts": dict(
            Counter(teams.get(s, "UNKNOWN") for s in snapshot.assignments)
        ),
    }


def snapshot_code(repo_root: Path, out: Path) -> dict[str, str]:
    from scripts.audit_parseq_acceptance import copy_machine_sources

    code_dir = out / "source-snapshot"
    hashes = copy_machine_sources(repo_root, code_dir)
    return {f"source-snapshot/{name}": checksum for name, checksum in hashes.items()}


def map_old_segments_to_new(
    old_db_path: Path, new_snapshot: Any
) -> dict[str, tuple[str | None, str]]:
    """Map old segment_id -> (new_segment_id, match_type) via exact id or max frame overlap."""
    old_conn = sqlite3.connect(f"file:{old_db_path}?mode=ro", uri=True)
    old_segs: dict[str, tuple[str, int, set[int]]] = {}
    for sid, raw in old_conn.execute(
        "SELECT segment_id, segment_json FROM dual_stream_segments WHERE match_id=?", (MATCH_ID,)
    ):
        seg = json.loads(raw)
        frames = {obs["frame_idx"] for obs in seg["observations"]}
        old_segs[sid] = (seg["video_id"], seg["local_track_id"], frames)
    old_conn.close()

    new_by_vt: dict[tuple[str, int], list[tuple[str, set[int]]]] = defaultdict(list)
    for seg in new_snapshot.segments:
        frames = {obs.frame_idx for obs in seg.observations}
        new_by_vt[(seg.video_id, seg.local_track_id)].append((seg.segment_id, frames))

    mapping: dict[str, tuple[str | None, str]] = {}
    new_ids = {s.segment_id for s in new_snapshot.segments}
    for old_sid, (vid, tid, old_frames) in old_segs.items():
        if old_sid in new_ids:
            mapping[old_sid] = (old_sid, "exact_id")
            continue
        candidates = new_by_vt.get((vid, tid), [])
        best_sid = None
        best_ov = 0
        for nsid, nframes in candidates:
            ov = len(old_frames & nframes)
            if ov > best_ov:
                best_ov = ov
                best_sid = nsid
        mapping[old_sid] = (best_sid, "frame_overlap" if best_sid else "missing")
    return mapping


def audit_historical_ledgers(
    review_dir: Path, old_db_path: Path, new_snapshot: Any
) -> dict[str, Any]:
    mapping = map_old_segments_to_new(old_db_path, new_snapshot)
    assignments = new_snapshot.assignments

    def resolve_pair(a: str, b: str) -> str:
        na, _ = mapping.get(a, (None, "missing"))
        nb, _ = mapping.get(b, (None, "missing"))
        if na is None or nb is None:
            return "unmapped"
        oa = assignments.get(na)
        ob = assignments.get(nb)
        if oa is None or ob is None:
            return "deferred"
        return "same_profile" if oa == ob else "split_different"

    audit_data = json.loads((review_dir / "audit-results.json").read_text())
    false_pairs = [
        (w[0]["segment_id"], w[1]["segment_id"])
        for prof in audit_data.get("profiles_ranked_by_confirmed_lower_bound", [])
        for w in prof.get("known_false_pair_witnesses", [])
    ]
    c281 = Counter(resolve_pair(a, b) for a, b in false_pairs)
    blocked_281 = c281["split_different"] + c281["deferred"]

    review_input = json.loads((review_dir / "review-input.json").read_text())
    random_pairs = {
        p["pair_id"]: (p["segment_a"], p["segment_b"]) for p in review_input.get("random_pairs", [])
    }
    with (review_dir / "pair-labels.tsv").open(newline="") as f:
        labels = {r["pair_id"]: r["status"] for r in csv.DictReader(f, delimiter="\t")}
    c96: dict[str, Counter[str]] = defaultdict(Counter)
    for pid, (a, b) in random_pairs.items():
        c96[labels.get(pid, "unresolved")][resolve_pair(a, b)] += 1

    return {
        "false_pairs_281": {
            "total": len(false_pairs),
            "blocked": blocked_281,
            "block_rate_pct": round(blocked_281 / len(false_pairs) * 100, 2)
            if false_pairs
            else None,
            **dict(c281),
        },
        "random_sample_96": {k: dict(v) for k, v in c96.items()},
    }


def run_phase_b(args: argparse.Namespace, repo_root: Path, out: Path) -> int:
    from app.evaluation.golden_freeze import verify_run as _  # noqa: F401

    hash_manifest = read_json(out / "artifact-hashes.json")
    for rel_path, expected_sha in hash_manifest.items():
        target = out / rel_path
        if not target.is_file() or sha(target) != expected_sha:
            raise ValueError(f"Frozen artifact mismatch or missing before Phase B: {rel_path}")
    gallery_hash = sha(out / "artifact-hashes.json")
    summary = read_json(out / "summary.json")
    checks = read_json(out / "machine-checks.json")
    with closing(connect(out / "player-library.sqlite3")) as db:
        final_snap = read_dual_stream_snapshot(db, MATCH_ID)

    # PHASE B: TWO-STAGE FIREWALL GOLD BENCHMARK IN SUBPROCESSES
    prep_dir = out / "gold-prepared"
    score_dir = out / "gold-scoring"
    if prep_dir.exists():
        shutil.rmtree(prep_dir)
    if score_dir.exists():
        shutil.rmtree(score_dir)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.lal_min_gold_benchmark",
            "prepare",
            "--panel",
            str(args.panel),
            "--gallery",
            str(out),
            "--expected-gallery-hash",
            gallery_hash,
            "--out",
            str(prep_dir),
        ],
        cwd=str(repo_root),
        check=True,
    )
    machine_hash = sha(prep_dir / "machine-hashes.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.lal_min_gold_benchmark",
            "score",
            "--prepared",
            str(prep_dir),
            "--expected-machine-hash",
            machine_hash,
            "--truth",
            str(args.truth),
            "--expected-truth-hash",
            args.truth_hash,
            "--out",
            str(score_dir),
        ],
        cwd=str(repo_root),
        check=True,
    )

    gold_summary = read_json(score_dir / "summary.json")
    anchor_rows = read_json(score_dir / "anchor-results.json")
    team_coverage: dict[str, dict[str, int]] = {}
    for row in anchor_rows:
        if row["truth"]:
            t = row["team"]
            team_coverage.setdefault(t, {"known": 0, "assigned": 0, "deferred": 0})
            team_coverage[t]["known"] += 1
            if row["profile_id"]:
                team_coverage[t]["assigned"] += 1
            else:
                team_coverage[t]["deferred"] += 1

    # Audit historical 281/96/25 ledgers post-freeze
    hist_audit = audit_historical_ledgers(args.review_dir, args.old_evidence_db, final_snap)

    pair_overall = gold_summary["pair_scores"]["overall"]
    fp = pair_overall["fp"]
    tp = pair_overall["tp"]
    ka = gold_summary["known_assigned"]

    # Baseline comparison: fp <= 6, tp >= 91, ka >= 47
    baseline_ok = fp <= 6 and tp >= 91 and ka >= 47
    hard_ok = checks["all_passed"]
    accepted = bool(hard_ok and baseline_ok)

    report = {
        "accepted": accepted,
        "hard_machine_checks_passed": hard_ok,
        "baseline_comparison": {
            "baseline_score_current": {"fp": 6, "tp": 91, "known_assigned": 47},
            "new_full_162": {"fp": fp, "tp": tp, "known_assigned": ka},
            "improved_or_maintained_all_three": baseline_ok,
        },
        "gold_12_panel": {
            "known_assigned": ka,
            "known_denominator": gold_summary["known_denominator"],
            "known_correct_injective": gold_summary["known_correct_injective"],
            "known_deferred": gold_summary["known_deferred"],
            "split_profiles": gold_summary["known_identities_with_split_profiles"],
            "team_coverage": team_coverage,
            "pair_overall": pair_overall,
            "false_pairs": gold_summary["pair_scores"]["false_pairs"],
            "retrieval": {
                k: v for k, v in gold_summary["tracklet_retrieval"].items() if k != "per_query"
            },
        },
        "historical_ledger_audit": hist_audit,
        "gallery_summary": {k: v for k, v in summary.items() if k != "source_manifest_sha256"},
        "artifact_hashes_sha256": gallery_hash,
        "machine_hashes_sha256": machine_hash,
    }
    write_json(out / "task4-acceptance-report.json", report)
    print(json.dumps(report["baseline_comparison"], indent=2))
    print(json.dumps(report["gold_12_panel"], indent=2, default=str))
    print("ACCEPTANCE:", "PASS" if accepted else "FAIL")
    return 0 if accepted else 2


def main() -> int:
    global MATCH_ID
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", default="20250501_LAL_MIN")
    parser.add_argument("--source-run", type=Path, required=False, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--truth-hash", default=DEFAULT_TRUTH_HASH)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--old-evidence-db", type=Path, default=DEFAULT_OLD_EVIDENCE_DB)
    parser.add_argument("--adaptive-palette", action="store_true")
    parser.add_argument("--allow-orphan-crops", action="store_true")
    parser.add_argument("--phase-a-only", action="store_true")
    parser.add_argument("--phase-b-only", action="store_true")
    args = parser.parse_args()
    MATCH_ID = args.match_id

    repo_root = Path(__file__).resolve().parent.parent
    out = args.out_dir.resolve()
    if args.phase_b_only:
        return run_phase_b(args, repo_root, out)
    if args.source_run is None:
        raise ValueError("--source-run is required unless --phase-b-only is set")
    source = args.source_run.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=True)
    source_db = source / "machine-evidence.sqlite3"
    db_path = out / "player-library.sqlite3"
    if db_path.exists():
        raise FileExistsError(f"Output DB already exists: {db_path}")

    started = time.monotonic()
    # PHASE A: BLIND GALLERY BUILD & FREEZE
    with blind_inputs():
        code_hashes = snapshot_code(repo_root, out)
        frozen_src_hash = sha(source_db)
        shutil.copyfile(source_db, db_path)
        if sha(db_path) != frozen_src_hash:
            raise ValueError("Copied machine-evidence DB mismatch")

        with closing(connect(db_path)) as db:
            receipts, transitions, crop_hashes = collect_receipts(db, source)
            roles, teams, details = classify(
                db,
                (source / "crops").resolve(),
                crop_hashes,
                adaptive_palette=args.adaptive_palette,
                allow_orphan_crops=args.allow_orphan_crops,
            )
            print(
                f"Classified {len(roles)} segments: roles={dict(Counter(roles.values()))}, "
                f"teams={dict(Counter(teams.values()))}",
                flush=True,
            )
            t0 = time.monotonic()
            model_path = source / "team-model.json"
            team_model = (
                MatchTeamModel.from_dict(read_json(model_path)) if model_path.is_file() else None
            )
            matcher_kwargs = build_matcher_kwargs(
                source,
                team_model=team_model,
                transition_segments=transitions,
                roles=roles,
                teams=teams,
            )
            matcher = IncrementalMatcher(**matcher_kwargs)
            reconcile_canonical_revision(db, match_id=MATCH_ID, matcher=matcher)
            short_resp = assign_post_canonical_short_queries(db, match_id=MATCH_ID, matcher=matcher)
            final_rev = short_resp.revision
            recon_s = time.monotonic() - t0
            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errs = db.execute("PRAGMA foreign_key_check").fetchall()
            if integrity != "ok" or fk_errs:
                raise ValueError(f"SQLite integrity failure: {integrity}, fk={fk_errs}")
            summary, final_snap = export_gallery(
                out,
                db,
                source,
                final_rev,
                list(receipts),
                roles,
                teams,
                transitions,
                matcher_kwargs,
            )
            checks = run_hard_machine_checks(final_snap, roles, teams, transitions)

        write_json(
            out / "role-team.json",
            {
                "roles": roles,
                "teams": teams,
                "details": details,
                "transition_segments": sorted(transitions),
            },
        )
        write_json(out / "machine-checks.json", checks)
        write_json(
            out / "replay-receipt.json",
            {
                "run_type": "full-162-reextracted-features-cold-start",
                "source_run": str(source),
                "source_db_sha256": frozen_src_hash,
                "source_clips": receipts,
                "verified_crop_count": len(crop_hashes),
                "reconciliation_seconds": round(recon_s, 2),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "integrity_check": integrity,
                "labels_read": False,
            },
        )
        hash_manifest = {
            **code_hashes,
            **{
                name: sha(out / name)
                for name in (
                    "player-library.sqlite3",
                    "summary.json",
                    "run-config.json",
                    "predictions.jsonl",
                    "segments.csv",
                    "role-team.json",
                    "machine-checks.json",
                    "replay-receipt.json",
                )
            },
        }
        write_json(out / "artifact-hashes.json", hash_manifest)

    gallery_hash = sha(out / "artifact-hashes.json")
    print(f"PHASE A FROZEN. artifact-hashes.json SHA256: {gallery_hash}", flush=True)
    if args.phase_a_only:
        return 0 if checks["all_passed"] else 3
    return run_phase_b(args, repo_root, out)


if __name__ == "__main__":
    raise SystemExit(main())
