"""Score frozen-gallery replay arms against MuPNIT behind the two-stage firewall.

``prepare`` remaps replay-arm profile assignments onto the exact machine geometry
of the original MuPNIT campaign (hash-pinned by PREPARED.pin) without opening any
human truth. ``score`` runs in a separate process, verifies the new freeze, and
only then opens the truth vault. Geometry is never recomputed from video.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.evaluation.mupnit import file_sha, match_boxes, read_gt, score_clusters, verify_files

GEOMETRY_MODEL = "vit_parseq"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text())


def deny_truth(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not args or isinstance(args[0], int):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if any(
        part in path.parts
        for part in ("truth-vault", "evaluation-vault", "target", "gt", "annotations")
    ):
        raise PermissionError("Truth must remain closed until machine preparation freezes")


def prepare(root: Path, arms_root: Path, destination: Path):
    sys.addaudithook(deny_truth)
    destination.mkdir(parents=True, exist_ok=False)
    prepared = root / "prepared"
    pinned = (root / "PREPARED.pin").read_text().strip()
    if file_sha(prepared / "machine-freeze.json") != pinned:
        raise ValueError("Original machine freeze does not match PREPARED.pin")
    original = read(prepared / "machine-freeze.json")
    verify_files(prepared, original["files"])
    plan = read(prepared / "clip-plan.json")
    games = sorted({item["game"] for item in plan})
    truth_receipts = original["truth_receipts"]
    for line in (root / "remote-records" / "acquisition-index.jsonl").read_text().splitlines():
        receipt = json.loads(line)
        if receipt["kind"] == "gt":
            sequence = Path(receipt["path"]).parts[-2]
            if truth_receipts.get(sequence) != receipt["sha256"]:
                raise ValueError("Truth receipt disagrees with acquisition index")

    geometry = {}
    for game in games:
        rows = [
            json.loads(line)
            for line in (prepared / f"{GEOMETRY_MODEL}-{game}.jsonl").read_text().splitlines()
        ]
        geometry[game] = [
            {k: row[k] for k in ("clip", "frame_idx", "track_id", "bbox")} for row in rows
        ]

    arms = sorted(p.name for p in arms_root.iterdir() if p.is_dir())
    if not arms:
        raise ValueError("No replay arms found")
    files = {}
    for arm in arms:
        for game in games:
            run = arms_root / arm / game
            verify_files(run, read(run / "artifact-hashes.json"))
            predictions = [
                json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()
            ]
            assigned = {p["segment_id"]: p for p in predictions if p["player_id"] is not None}
            roles = defaultdict(set)
            for p in assigned.values():
                roles[p["player_id"]].add(p["role"])
            referee_only = {p for p, values in roles.items() if values == {"referee"}}
            rows = [{**r, "profiles": [], "segments": []} for r in geometry[game]]
            lookup = defaultdict(list)
            for index, row in enumerate(rows):
                lookup[row["clip"], row["frame_idx"], tuple(row["bbox"])].append(index)
            conn = sqlite3.connect(
                f"file:{run / 'player-library.sqlite3'}?mode=ro&immutable=1", uri=True
            )
            try:
                for sid, encoded in conn.execute(
                    "SELECT segment_id, segment_json FROM dual_stream_segments WHERE match_id=?",
                    (game,),
                ):
                    if sid not in assigned:
                        continue
                    segment = json.loads(encoded)
                    for obs in segment["observations"]:
                        matches = lookup[
                            str(obs["video_id"]), obs["frame_idx"], tuple(obs["bbox_xyxy"])
                        ]
                        exact = [
                            i for i in matches if rows[i]["track_id"] == str(obs["local_track_id"])
                        ]
                        if exact:
                            matches = exact
                        if len(matches) != 1:
                            raise ValueError(
                                f"Ambiguous or missing predicted raw geometry: {sid}:{obs['frame_idx']}"
                            )
                        row = rows[matches[0]]
                        row["profiles"].append(assigned[sid]["player_id"])
                        row["segments"].append(sid)
            finally:
                conn.close()
            path = destination / f"{arm}-{game}.jsonl"
            with path.open("x") as stream:
                for row in rows:
                    row["profiles"] = sorted(set(row["profiles"]))
                    row["player_profiles"] = [p for p in row["profiles"] if p not in referee_only]
                    stream.write(json.dumps(row) + "\n")
            write(
                destination / f"{arm}-{game}-metadata.json",
                {
                    "referee_only_profiles": sorted(referee_only),
                    "summary": read(run / "summary.json"),
                    "config_sha256": file_sha(run / "config.json"),
                },
            )
            files[path.name] = file_sha(path)
            files[f"{arm}-{game}-metadata.json"] = file_sha(
                destination / f"{arm}-{game}-metadata.json"
            )
    write(destination / "clip-plan.json", plan)
    files["clip-plan.json"] = file_sha(destination / "clip-plan.json")
    freeze = {
        "schema": "mupnit-replay-machine-freeze-v1",
        "files": files,
        "arms": arms,
        "games": games,
        "labels_read": False,
        "truth_receipts": truth_receipts,
        "geometry_source_machine_freeze_sha256": pinned,
        "scoring_source_sha256": {
            str(path.resolve().relative_to(Path(__file__).resolve().parents[1])): file_sha(path)
            for path in (
                Path(__file__),
                Path(__file__).parents[1] / "app/evaluation/mupnit.py",
                Path(__file__).parents[1] / "scripts/replay_frozen_gallery.py",
            )
        },
        "rules": {
            "iou_primary": 0.5,
            "iou_sensitivity": 0.7,
            "mapping": "one-to-one profile to human identity, once per entire game",
            "mixed_profile": "at least two human IDs after one-to-one frame geometry",
            "scope": "all test sequences, long sequences split every 300 frames, short clips intact",
        },
    }
    write(destination / "machine-freeze.json", freeze)
    print(file_sha(destination / "machine-freeze.json"), flush=True)


def _aggregate(metrics: dict) -> dict:
    """Sum observation counters across games and recompute rates, as in the campaign."""
    totals = Counter()
    for value in metrics.values():
        for key, item in value.items():
            if isinstance(item, int):
                totals[key] += item
    out = dict(totals)
    out["raw_detection_coverage"] = (
        totals["raw_gt_matched_observations"] / totals["truth_observations"]
    )
    out["archive_coverage"] = totals["matched_archive_observations"] / totals["truth_observations"]
    out["correct_archive_coverage"] = (
        totals["one_to_one_correct_observations"] / totals["truth_observations"]
    )
    out["archive_precision"] = (
        totals["one_to_one_correct_observations"] / totals["output_assignment_observations"]
    )
    out["majority_contamination_rate"] = (
        totals["majority_contaminating_observations"] / totals["gt_matched_assignment_observations"]
    )
    out["strict_mixed_profile_rate"] = (
        totals["strict_mixed_profiles"] / totals["gt_supported_profiles"]
    )
    out["false_merge_pair_rate"] = totals["false_merge_pairs"] / totals["within_profile_pairs"]
    return out


def score(prepared: Path, expected: str, vault: Path, output: Path):
    freeze_path = prepared / "machine-freeze.json"
    if file_sha(freeze_path) != expected:
        raise ValueError("External machine freeze hash mismatch")
    freeze = read(freeze_path)
    verify_files(prepared, freeze["files"])
    verify_files(Path(__file__).resolve().parents[1], freeze["scoring_source_sha256"])
    if freeze["schema"] != "mupnit-replay-machine-freeze-v1" or freeze["labels_read"] is not False:
        raise ValueError("Invalid machine freeze")
    plan = read(prepared / "clip-plan.json")
    for sequence in {item["sequence"] for item in plan}:
        if file_sha(vault / sequence / "gt.txt") != freeze["truth_receipts"][sequence]:
            raise ValueError("Human truth differs from original acquisition checksum")
    # This is the first point at which human IDs are opened.
    gt = {
        sequence: read_gt(vault / sequence / "gt.txt")
        for sequence in sorted({item["sequence"] for item in plan})
    }
    output.mkdir(parents=True, exist_ok=False)
    truth_sources = {seq: file_sha(vault / seq / "gt.txt") for seq in gt}
    result = {"machine_freeze_sha256": expected, "truth_sha256": truth_sources, "metrics": {}}
    arms = freeze["arms"]
    for game in freeze["games"]:
        arm_rows = {
            arm: [
                json.loads(line)
                for line in (prepared / f"{arm}-{game}.jsonl").read_text().splitlines()
            ]
            for arm in arms
        }
        geometry = [
            {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")} for r in arm_rows[arms[0]]
        ]
        for arm in arms[1:]:
            if [
                {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")} for r in arm_rows[arm]
            ] != geometry:
                raise ValueError("Arms do not share exact machine geometry")
        counts = Counter()
        by_frame_gt = defaultdict(list)
        for item in [p for p in plan if p["game"] == game]:
            for row in gt[item["sequence"]]:
                if (
                    item["source_start"]
                    <= row["frame_idx"]
                    < item["source_start"] + item["frame_count"]
                ):
                    by_frame_gt[item["clip"], row["frame_idx"] - item["source_start"]].append(row)
                    counts[row["gt"]] += 1
        by_frame_machine = defaultdict(list)
        for i, row in enumerate(geometry):
            by_frame_machine[row["clip"], row["frame_idx"]].append(i)
        for threshold in (0.5, 0.7):
            labels, ious = {}, {}
            for key, indexes in by_frame_machine.items():
                truth = by_frame_gt[key]
                matches = match_boxes(
                    [geometry[i]["bbox"] for i in indexes], [g["bbox"] for g in truth], threshold
                )
                for p, t, iou in matches:
                    labels[indexes[p]], ious[indexes[p]] = truth[t]["gt"], iou
            path = output / f"correspondence-{game}-{threshold}.jsonl"
            with path.open("x") as stream:
                for i, row in enumerate(geometry):
                    stream.write(
                        json.dumps({**row, "gt": labels.get(i), "iou": ious.get(i)}) + "\n"
                    )
            for arm in arms:
                for policy, field in [
                    ("all_profiles", "profiles"),
                    ("exclude_referee_only_profiles", "player_profiles"),
                ]:
                    archive_labels, archive_ious = {}, {}
                    for key, indexes in by_frame_machine.items():
                        active = [i for i in indexes if arm_rows[arm][i][field]]
                        truth = by_frame_gt[key]
                        matches = match_boxes(
                            [geometry[i]["bbox"] for i in active],
                            [g["bbox"] for g in truth],
                            threshold,
                        )
                        for p, t, iou in matches:
                            archive_labels[active[p]] = truth[t]["gt"]
                            archive_ious[active[p]] = iou
                    rows = [
                        {"gt": archive_labels.get(i), "profiles": r[field]}
                        for i, r in enumerate(arm_rows[arm])
                        if r[field]
                    ]
                    metrics = score_clusters(rows, dict(counts))
                    metrics.update(
                        raw_detection_observations=len(geometry),
                        raw_gt_matched_observations=len(labels),
                        raw_detection_coverage=len(labels) / sum(counts.values()),
                    )
                    result["metrics"][f"{arm}/{game}/{threshold}/{policy}"] = metrics
                    if threshold == 0.5 and policy == "all_profiles":
                        mapping = metrics["profile_to_gt_one_to_one"]
                        errors = []
                        for i, row in enumerate(arm_rows[arm]):
                            label = archive_labels.get(i)
                            for profile in row[field]:
                                if label is None or mapping.get(profile) != label:
                                    errors.append(
                                        {
                                            **geometry[i],
                                            "gt": label,
                                            "profile": profile,
                                            "mapped_gt": mapping.get(profile),
                                            "segments": row["segments"],
                                        }
                                    )
                        ledger = output / f"errors-{arm}-{game}.jsonl"
                        with ledger.open("x") as stream:
                            for error in errors:
                                stream.write(json.dumps(error) + "\n")
            print(
                json.dumps(
                    {
                        "stage": "scored",
                        "game": game,
                        "iou": threshold,
                        "truth_observations": sum(counts.values()),
                    }
                ),
                flush=True,
            )
    result["aggregate"] = {}
    for arm in arms:
        for threshold in (0.5, 0.7):
            for policy in ("all_profiles", "exclude_referee_only_profiles"):
                per_game = {
                    game: result["metrics"][f"{arm}/{game}/{threshold}/{policy}"]
                    for game in freeze["games"]
                }
                result["aggregate"][f"{arm}/{threshold}/{policy}"] = _aggregate(per_game)
    write(output / "summary.json", result)
    write(
        output / "artifact-hashes.json",
        {p.name: file_sha(p) for p in output.iterdir() if p.is_file()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", type=Path, required=True, help="Original MuPNIT campaign run root")
    p.add_argument("--arms", type=Path, required=True, help="Directory of arm/game replay outputs")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--vault", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.arms, args.out)
    else:
        score(args.prepared, args.freeze_sha256, args.vault, args.out)


if __name__ == "__main__":
    main()
