"""Generalized independent MuPNIT 5-game evaluator with strict firewall.

Unlike ``scripts/mupnit_evaluation.py`` which hardcodes the legacy 3-model
comparison, this module scores any set of named runs (legacy gallery exports or
Task 4 ``player-library.sqlite3`` frozen outputs) across the 5 MuPNIT games,
preserving per-game separation (val vs test) alongside 5-game aggregates.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from app.evaluation.mupnit import file_sha, match_boxes, read_gt, score_clusters, verify_files

MUPNIT_GAMES = (
    "0021600457",
    "0021800938",
    "0022100735",
    "0042100404",
    "0042200115",
)


def deny_truth(event: str, args: tuple[Any, ...]) -> None:
    """Audit hook preventing any access to human GT files during preparation."""
    if event not in ("open", "os.listdir", "os.scandir") or not args or isinstance(args[0], int):
        return
    path = Path(args[0] if isinstance(args[0], str) else args[0].decode()).resolve()
    if any(
        part in path.parts
        for part in ("evaluation-vault", "truth-vault", "target", "gt", "annotations")
    ):
        raise PermissionError("Truth must remain closed until machine preparation freezes")


def _load_clip_plan(clip_plan_path: Path) -> list[dict[str, Any]]:
    return json.loads(clip_plan_path.read_text(encoding="utf-8"))


def _load_truth_receipts(
    acquisition_index: Path | None,
    truth_receipts_json: Path | None,
) -> dict[str, str]:
    receipts: dict[str, str] = {}
    if truth_receipts_json is not None:
        payload = json.loads(truth_receipts_json.read_text(encoding="utf-8"))
        if "truth_receipts" in payload:
            payload = payload["truth_receipts"]
        return {str(k): str(v) for k, v in payload.items()}
    if acquisition_index is not None:
        for line in acquisition_index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("kind") == "gt":
                receipts[Path(item["path"]).parts[-2]] = str(item["sha256"])
    return receipts


def _load_raw_geometry(
    game: str,
    game_plan: list[dict[str, Any]],
    *,
    inputs_root: Path | None,
    geometry_dir: Path | None,
) -> list[dict[str, Any]]:
    if inputs_root is not None and (inputs_root / game / "track").is_dir():
        inputs = inputs_root / game
        freeze_file = inputs / "machine-freeze.json"
        if freeze_file.is_file():
            verify_files(inputs, json.loads(freeze_file.read_text(encoding="utf-8")))
        rows: list[dict[str, Any]] = []
        for item in game_plan:
            path = inputs / "track" / str(item["clip"]) / "tracks.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rows.append(
                    {
                        "clip": str(item["clip"]),
                        "frame_idx": int(row["frame_idx"]),
                        "track_id": str(row["track_id"]),
                        "bbox": [float(v) for v in row["bbox_xyxy"]],
                    }
                )
        return rows

    if geometry_dir is not None:
        candidates = sorted(geometry_dir.glob(f"*-{game}.jsonl"))
        if not candidates:
            raise FileNotFoundError(f"No reference geometry *-{game}.jsonl in {geometry_dir}")
        rows = []
        for line in candidates[0].read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "clip": str(row["clip"]),
                    "frame_idx": int(row["frame_idx"]),
                    "track_id": str(row["track_id"]),
                    "bbox": [float(v) for v in row["bbox"]],
                }
            )
        return rows

    raise FileNotFoundError(f"Cannot locate raw geometry for game {game}")


def _resolve_game_artifacts(run_dir: Path, game: str) -> dict[str, Path | None]:
    candidates = [run_dir / game / "gallery", run_dir / game]
    if run_dir.name == game:
        candidates.insert(0, run_dir)
    if (run_dir / "gallery").is_dir():
        candidates.append(run_dir / "gallery")
    for base in candidates:
        db = base / "player-library.sqlite3"
        if db.is_file():
            return {
                "base": base,
                "db": db,
                "hashes": base / "artifact-hashes.json"
                if (base / "artifact-hashes.json").is_file()
                else None,
                "predictions": base / "predictions.jsonl"
                if (base / "predictions.jsonl").is_file()
                else None,
                "role_team": base / "role-team.json"
                if (base / "role-team.json").is_file()
                else None,
                "machine_checks": base / "machine-checks.json"
                if (base / "machine-checks.json").is_file()
                else None,
                "summary": base / "summary.json" if (base / "summary.json").is_file() else None,
            }
    raise FileNotFoundError(f"No player-library.sqlite3 found for game={game} under {run_dir}")


def _read_assignments_and_roles(
    conn: sqlite3.Connection,
    game: str,
    artifacts: dict[str, Path | None],
) -> tuple[dict[str, str], dict[str, str]]:
    assignments: dict[str, str] = {}
    roles: dict[str, str] = {}

    if artifacts["predictions"] is not None:
        for line in artifacts["predictions"].read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            sid = str(item["segment_id"])
            if item.get("player_id") is not None:
                assignments[sid] = str(item["player_id"])
            if item.get("role"):
                roles[sid] = str(item["role"])

    has_decisions = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dual_stream_decisions'"
        ).fetchone()
        is not None
    )
    if not assignments and has_decisions:
        rev_row = conn.execute("SELECT revision FROM matches WHERE match_id=?", (game,)).fetchone()
        rev = int(rev_row[0]) if rev_row else 999999
        for sid, payload in conn.execute(
            "SELECT d.segment_id, d.json FROM dual_stream_decisions d "
            "WHERE d.match_id=? AND d.revision=(SELECT MAX(q.revision) FROM dual_stream_decisions q "
            "WHERE q.match_id=d.match_id AND q.segment_id=d.segment_id AND q.revision<=?)",
            (game, rev),
        ):
            dec = json.loads(payload)
            pid = dec.get("target_player_id")
            if not pid and dec.get("outcome") == "created_new":
                pid = (dec.get("evidence") or {}).get("new_player_id")
            if pid:
                assignments[str(sid)] = str(pid)

    has_meta = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dual_stream_segment_metadata'"
        ).fetchone()
        is not None
    )
    if not roles and has_meta:
        for sid, role in conn.execute(
            "SELECT m.segment_id, m.role FROM dual_stream_segment_metadata m "
            "WHERE m.match_id=? AND m.revision=(SELECT MAX(q.revision) "
            "FROM dual_stream_segment_metadata q WHERE q.match_id=m.match_id "
            "AND q.segment_id=m.segment_id)",
            (game,),
        ):
            if role:
                roles[str(sid)] = str(role)

    if not roles and artifacts["role_team"] is not None:
        rt = json.loads(artifacts["role_team"].read_text(encoding="utf-8"))
        for sid, role in (rt.get("roles") or {}).items():
            roles[str(sid)] = str(role)

    return assignments, roles


def prepare_mupnit_suite(
    *,
    clip_plan_path: Path,
    runs: dict[str, Path],
    out_dir: Path,
    inputs_root: Path | None = None,
    geometry_dir: Path | None = None,
    acquisition_index: Path | None = None,
    truth_receipts_json: Path | None = None,
    games: tuple[str, ...] | None = None,
    enable_audit_hook: bool = True,
) -> str:
    """Freeze MuPNIT machine geometry and predictions before any truth is opened."""
    if enable_audit_hook:
        sys.addaudithook(deny_truth)
    out_dir.mkdir(parents=True, exist_ok=False)

    plan = _load_clip_plan(clip_plan_path)
    selected_games = sorted(games) if games else sorted({str(item["game"]) for item in plan})
    filtered_plan = [item for item in plan if str(item["game"]) in selected_games]
    truth_receipts = _load_truth_receipts(acquisition_index, truth_receipts_json)
    required_seqs = {str(item["sequence"]) for item in filtered_plan}
    if truth_receipts and not (required_seqs <= set(truth_receipts)):
        missing = sorted(required_seqs - set(truth_receipts))
        raise ValueError(f"Missing truth checksum receipts for sequences: {missing}")

    raw_by_game: dict[str, list[dict[str, Any]]] = {}
    for game in selected_games:
        raw_by_game[game] = _load_raw_geometry(
            game,
            [p for p in filtered_plan if str(p["game"]) == game],
            inputs_root=inputs_root,
            geometry_dir=geometry_dir,
        )

    files: dict[str, str] = {}
    for run_name, run_dir in runs.items():
        for game in selected_games:
            artifacts = _resolve_game_artifacts(run_dir, game)
            base = artifacts["base"]
            assert base is not None and artifacts["db"] is not None
            if artifacts["hashes"] is not None:
                verify_files(base, json.loads(artifacts["hashes"].read_text(encoding="utf-8")))

            rows = [{**r, "profiles": [], "segments": []} for r in raw_by_game[game]]
            lookup: dict[tuple[str, int, tuple[float, ...]], list[int]] = defaultdict(list)
            for idx, row in enumerate(rows):
                lookup[(row["clip"], row["frame_idx"], tuple(row["bbox"]))].append(idx)

            uri = artifacts["db"].resolve().as_uri() + "?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                assignments, roles_by_seg = _read_assignments_and_roles(conn, game, artifacts)
                roles_by_profile: dict[str, set[str]] = defaultdict(set)
                for sid, pid in assignments.items():
                    roles_by_profile[pid].add(roles_by_seg.get(sid, "unknown"))
                referee_only = {p for p, vals in roles_by_profile.items() if vals == {"referee"}}

                for sid, encoded in conn.execute(
                    "SELECT segment_id, segment_json FROM dual_stream_segments WHERE match_id=?",
                    (game,),
                ):
                    pid = assignments.get(str(sid))
                    if pid is None:
                        continue
                    segment = json.loads(encoded)
                    for obs in segment["observations"]:
                        key = (
                            str(obs["video_id"]),
                            int(obs["frame_idx"]),
                            tuple(float(v) for v in obs["bbox_xyxy"]),
                        )
                        matches = lookup[key]
                        exact = [
                            i for i in matches if rows[i]["track_id"] == str(obs["local_track_id"])
                        ]
                        if exact:
                            matches = exact
                        if len(matches) != 1:
                            raise ValueError(
                                f"Ambiguous or missing raw geometry: {run_name}/{game} {sid}:{obs['frame_idx']}"
                            )
                        row = rows[matches[0]]
                        row["profiles"].append(pid)
                        row["segments"].append(str(sid))

            jsonl_path = out_dir / f"{run_name}-{game}.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as stream:
                for row in rows:
                    row["profiles"] = sorted(set(row["profiles"]))
                    row["player_profiles"] = [p for p in row["profiles"] if p not in referee_only]
                    stream.write(json.dumps(row) + "\n")
            files[jsonl_path.name] = file_sha(jsonl_path)

            meta_payload: dict[str, Any] = {
                "run": run_name,
                "game": game,
                "database": str(artifacts["db"]),
                "database_sha256": file_sha(artifacts["db"]),
                "referee_only_profiles": sorted(referee_only),
                "summary": (
                    json.loads(artifacts["summary"].read_text(encoding="utf-8"))
                    if artifacts["summary"] is not None
                    else {}
                ),
                "machine_checks": (
                    json.loads(artifacts["machine_checks"].read_text(encoding="utf-8"))
                    if artifacts["machine_checks"] is not None
                    else None
                ),
            }
            meta_path = out_dir / f"{run_name}-{game}-metadata.json"
            meta_path.write_text(
                json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            files[meta_path.name] = file_sha(meta_path)

    plan_out = out_dir / "clip-plan.json"
    plan_out.write_text(
        json.dumps(filtered_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    files["clip-plan.json"] = file_sha(plan_out)

    repo_root = Path(__file__).resolve().parents[2]
    freeze = {
        "schema": "mupnit-suite-freeze-v1",
        "files": files,
        "runs": sorted(runs),
        "games": selected_games,
        "labels_read": False,
        "truth_receipts": truth_receipts,
        "scoring_source_sha256": {
            p.relative_to(repo_root).as_posix(): file_sha(p)
            for p in (Path(__file__), repo_root / "app" / "evaluation" / "mupnit.py")
        },
    }
    freeze_path = out_dir / "machine-freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return file_sha(freeze_path)


def _aggregate_five_games(
    metrics: dict[str, dict[str, Any]],
    runs: list[str],
    games: list[str],
) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for run in runs:
        for threshold in (0.5, 0.7):
            for policy in ("all_profiles", "exclude_referee_only_profiles"):
                items = [
                    metrics[f"{run}/{game}/{threshold}/{policy}"]
                    for game in games
                    if f"{run}/{game}/{threshold}/{policy}" in metrics
                ]
                if not items:
                    continue
                truth_obs = sum(int(m["truth_observations"]) for m in items)
                matched_archive = sum(int(m["matched_archive_observations"]) for m in items)
                one_to_one = sum(int(m["one_to_one_correct_observations"]) for m in items)
                out_obs = sum(int(m["output_assignment_observations"]) for m in items)
                gt_matched_out = sum(int(m["gt_matched_assignment_observations"]) for m in items)
                contamination = sum(int(m["majority_contaminating_observations"]) for m in items)
                strict_mixed = sum(int(m["strict_mixed_profiles"]) for m in items)
                gt_profiles = sum(int(m["gt_supported_profiles"]) for m in items)
                gt_ids = sum(int(m["gt_identities"]) for m in items)
                frag_ids = sum(int(m["fragmented_gt_identities"]) for m in items)
                extra_profiles = sum(int(m["extra_profiles_for_known_identities"]) for m in items)
                agg[f"{run}/pooled/{threshold}/{policy}"] = {
                    "games": len(items),
                    "truth_observations": truth_obs,
                    "matched_archive_observations": matched_archive,
                    "archive_coverage": matched_archive / truth_obs if truth_obs else None,
                    "one_to_one_correct_observations": one_to_one,
                    "correct_archive_coverage": one_to_one / truth_obs if truth_obs else None,
                    "archive_precision": one_to_one / out_obs if out_obs else None,
                    "majority_contamination_rate": (
                        contamination / gt_matched_out if gt_matched_out else None
                    ),
                    "strict_mixed_profiles": strict_mixed,
                    "gt_supported_profiles": gt_profiles,
                    "strict_mixed_profile_rate": (
                        strict_mixed / gt_profiles if gt_profiles else None
                    ),
                    "gt_identities": gt_ids,
                    "fragmented_gt_identities": frag_ids,
                    "extra_profiles_for_known_identities": extra_profiles,
                }
    return agg


def score_mupnit_suite(
    *,
    prepared_dir: Path,
    expected_freeze_sha256: str,
    vault_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Verify freeze pin and truth receipts, then score every run and game."""
    freeze_path = prepared_dir / "machine-freeze.json"
    if file_sha(freeze_path) != expected_freeze_sha256:
        raise ValueError("External machine freeze hash mismatch")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    verify_files(prepared_dir, freeze["files"])
    repo_root = Path(__file__).resolve().parents[2]
    verify_files(repo_root, freeze["scoring_source_sha256"])
    if freeze.get("schema") != "mupnit-suite-freeze-v1" or freeze.get("labels_read") is not False:
        raise ValueError("Invalid machine freeze")

    plan = json.loads((prepared_dir / "clip-plan.json").read_text(encoding="utf-8"))
    truth_receipts = freeze.get("truth_receipts") or {}
    sequences = sorted({str(item["sequence"]) for item in plan})
    for seq in sequences:
        gt_file = vault_dir / seq / "gt.txt"
        if truth_receipts and file_sha(gt_file) != truth_receipts.get(seq):
            raise ValueError(f"Human truth differs from checksum receipt for sequence {seq}")

    gt = {seq: read_gt(vault_dir / seq / "gt.txt") for seq in sequences}
    out_dir.mkdir(parents=True, exist_ok=False)
    truth_sources = {seq: file_sha(vault_dir / seq / "gt.txt") for seq in gt}

    runs: list[str] = list(freeze["runs"])
    games: list[str] = list(freeze["games"])
    metrics: dict[str, dict[str, Any]] = {}
    hard_conflicts: dict[str, Any] = {}

    for game in games:
        run_rows = {
            run: [
                json.loads(line)
                for line in (prepared_dir / f"{run}-{game}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            for run in runs
        }
        for run in runs:
            meta = json.loads(
                (prepared_dir / f"{run}-{game}-metadata.json").read_text(encoding="utf-8")
            )
            hard_conflicts[f"{run}/{game}"] = meta.get("machine_checks")

        geometry = [
            {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")} for r in run_rows[runs[0]]
        ]
        for run in runs[1:]:
            other = [
                {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")} for r in run_rows[run]
            ]
            if other != geometry:
                raise ValueError(f"Runs do not share exact machine geometry for game {game}")

        counts: Counter[str] = Counter()
        by_frame_gt: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for item in [p for p in plan if str(p["game"]) == game]:
            for row in gt[str(item["sequence"])]:
                if (
                    int(item["source_start"])
                    <= row["frame_idx"]
                    < int(item["source_start"]) + int(item["frame_count"])
                ):
                    by_frame_gt[
                        (str(item["clip"]), row["frame_idx"] - int(item["source_start"]))
                    ].append(row)
                    counts[row["gt"]] += 1

        by_frame_machine: dict[tuple[str, int], list[int]] = defaultdict(list)
        for idx, row in enumerate(geometry):
            by_frame_machine[(row["clip"], int(row["frame_idx"]))].append(idx)

        for threshold in (0.5, 0.7):
            raw_labels: dict[int, str] = {}
            for key, indexes in by_frame_machine.items():
                truth = by_frame_gt[key]
                matches = match_boxes(
                    [geometry[i]["bbox"] for i in indexes], [g["bbox"] for g in truth], threshold
                )
                for p, t, _iou in matches:
                    raw_labels[indexes[p]] = truth[t]["gt"]

            for run in runs:
                for policy, field in (
                    ("all_profiles", "profiles"),
                    ("exclude_referee_only_profiles", "player_profiles"),
                ):
                    archive_labels: dict[int, str] = {}
                    for key, indexes in by_frame_machine.items():
                        active = [i for i in indexes if run_rows[run][i][field]]
                        truth = by_frame_gt[key]
                        matches = match_boxes(
                            [geometry[i]["bbox"] for i in active],
                            [g["bbox"] for g in truth],
                            threshold,
                        )
                        for p, t, _iou in matches:
                            archive_labels[active[p]] = truth[t]["gt"]
                    score_rows = [
                        {"gt": archive_labels.get(i), "profiles": r[field]}
                        for i, r in enumerate(run_rows[run])
                        if r[field]
                    ]
                    m = score_clusters(score_rows, dict(counts))
                    m.update(
                        raw_detection_observations=len(geometry),
                        raw_gt_matched_observations=len(raw_labels),
                        raw_detection_coverage=(
                            len(raw_labels) / sum(counts.values()) if counts else None
                        ),
                    )
                    metrics[f"{run}/{game}/{threshold}/{policy}"] = m

    pooled = _aggregate_five_games(metrics, runs, games)
    result = {
        "schema": "mupnit-suite-score-v1",
        "machine_freeze_sha256": expected_freeze_sha256,
        "truth_sha256": truth_sources,
        "runs": runs,
        "games": games,
        "hard_conflicts": hard_conflicts,
        "metrics": metrics,
        "pooled": pooled,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hashes = {p.name: file_sha(p) for p in sorted(out_dir.iterdir()) if p.is_file()}
    (out_dir / "artifact-hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
