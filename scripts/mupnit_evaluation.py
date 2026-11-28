"""Prepare frozen machine geometry, then score it against MuPNIT in a new process."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.evaluation.mupnit import file_sha, match_boxes, read_gt, score_clusters, verify_files

MODELS = ("osnet_easyocr", "vit_easyocr", "vit_parseq")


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
    if any(part in path.parts for part in ("evaluation-vault", "target", "gt", "annotations")):
        raise PermissionError("Truth must remain closed until machine preparation freezes")


def prepare(root, outputs, destination):
    sys.addaudithook(deny_truth)
    destination.mkdir(parents=True, exist_ok=False)
    plan = read(root / "clip-plan.json")
    truth_receipts = {}
    for line in (root / "acquisition-index.jsonl").read_text().splitlines():
        receipt = json.loads(line)
        if receipt["kind"] == "gt":
            truth_receipts[Path(receipt["path"]).parts[-2]] = receipt["sha256"]
    if not {item["sequence"] for item in plan} <= truth_receipts.keys():
        raise ValueError("Missing original human-truth checksum receipt")
    games = sorted({item["game"] for item in plan})
    files = {}
    raw = {}
    for game in games:
        inputs = root / "inputs" / game
        verify_files(inputs, read(inputs / "machine-freeze.json"))
        rows = []
        for item in [p for p in plan if p["game"] == game]:
            path = inputs / "track" / item["clip"] / "tracks.jsonl"
            for line in path.read_text().splitlines():
                row = json.loads(line)
                rows.append(
                    {
                        "clip": item["clip"],
                        "frame_idx": row["frame_idx"],
                        "track_id": str(row["track_id"]),
                        "bbox": row["bbox_xyxy"],
                    }
                )
        raw[game] = rows
    for model in MODELS:
        for game in games:
            run = outputs / model / game
            frozen = read(run / "FROZEN.json")
            gallery = run / "gallery"
            if file_sha(gallery / "artifact-hashes.json") != frozen["gallery_manifest_sha256"]:
                raise ValueError("Changed gallery receipt")
            if (
                file_sha(root / "inputs" / game / "machine-freeze.json")
                != frozen["machine_manifest_sha256"]
            ):
                raise ValueError("Different common machine inputs")
            verify_files(gallery, read(gallery / "artifact-hashes.json"))
            predictions = [
                json.loads(line)
                for line in (gallery / "predictions.jsonl").read_text().splitlines()
            ]
            assigned = {p["segment_id"]: p for p in predictions if p["player_id"] is not None}
            roles = defaultdict(set)
            for p in assigned.values():
                roles[p["player_id"]].add(p["role"])
            referee_only = {p for p, values in roles.items() if values == {"referee"}}
            rows = [{**r, "profiles": [], "segments": []} for r in raw[game]]
            lookup = defaultdict(list)
            for index, row in enumerate(rows):
                lookup[row["clip"], row["frame_idx"], tuple(row["bbox"])].append(index)
            conn = sqlite3.connect(
                f"file:{gallery / 'player-library.sqlite3'}?mode=ro&immutable=1", uri=True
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
            path = destination / f"{model}-{game}.jsonl"
            with path.open("x") as stream:
                for row in rows:
                    row["profiles"] = sorted(set(row["profiles"]))
                    row["player_profiles"] = [p for p in row["profiles"] if p not in referee_only]
                    stream.write(json.dumps(row) + "\n")
            write(
                destination / f"{model}-{game}-metadata.json",
                {
                    "frozen": frozen,
                    "referee_only_profiles": sorted(referee_only),
                    "summary": read(gallery / "summary.json"),
                },
            )
            files[str(path.relative_to(destination))] = file_sha(path)
            meta = destination / f"{model}-{game}-metadata.json"
            files[meta.name] = file_sha(meta)
    write(destination / "clip-plan.json", plan)
    files["clip-plan.json"] = file_sha(destination / "clip-plan.json")
    freeze = {
        "schema": "mupnit-machine-freeze-v1",
        "files": files,
        "models": MODELS,
        "games": games,
        "labels_read": False,
        "truth_receipts": truth_receipts,
        "scoring_source_sha256": {
            str(path.resolve().relative_to(Path(__file__).resolve().parents[1])): file_sha(path)
            for path in (Path(__file__), Path(__file__).parents[1] / "app/evaluation/mupnit.py")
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


def score(prepared, expected, vault, output):
    freeze_path = prepared / "machine-freeze.json"
    if file_sha(freeze_path) != expected:
        raise ValueError("External machine freeze hash mismatch")
    freeze = read(freeze_path)
    verify_files(prepared, freeze["files"])
    verify_files(Path(__file__).resolve().parents[1], freeze["scoring_source_sha256"])
    if freeze["schema"] != "mupnit-machine-freeze-v1" or freeze["labels_read"] is not False:
        raise ValueError("Invalid machine freeze")
    plan = read(prepared / "clip-plan.json")
    for sequence in {item["sequence"] for item in plan}:
        if file_sha(vault / sequence / "gt.txt") != freeze["truth_receipts"][sequence]:
            raise ValueError("Human truth differs from original acquisition checksum")
    # This is the first point in the campaign at which human IDs are opened.
    gt = {
        sequence: read_gt(vault / sequence / "gt.txt")
        for sequence in sorted({item["sequence"] for item in plan})
    }
    output.mkdir(parents=True, exist_ok=False)
    truth_sources = {seq: file_sha(vault / seq / "gt.txt") for seq in gt}
    result = {"machine_freeze_sha256": expected, "truth_sha256": truth_sources, "metrics": {}}
    for game in freeze["games"]:
        model_rows = {
            model: [
                json.loads(line)
                for line in (prepared / f"{model}-{game}.jsonl").read_text().splitlines()
            ]
            for model in MODELS
        }
        geometry = [
            {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")}
            for r in model_rows[MODELS[0]]
        ]
        for model in MODELS[1:]:
            if [
                {k: r[k] for k in ("clip", "frame_idx", "track_id", "bbox")}
                for r in model_rows[model]
            ] != geometry:
                raise ValueError("Models do not share exact machine geometry")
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
            for model in MODELS:
                for policy, field in [
                    ("all_profiles", "profiles"),
                    ("exclude_referee_only_profiles", "player_profiles"),
                ]:
                    # Score the actual archive outputs. Unassigned duplicate detections
                    # must not consume GT matches and conceal valid archive observations.
                    archive_labels, archive_ious = {}, {}
                    for key, indexes in by_frame_machine.items():
                        active = [i for i in indexes if model_rows[model][i][field]]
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
                        for i, r in enumerate(model_rows[model])
                        if r[field]
                    ]
                    metrics = score_clusters(rows, dict(counts))
                    metrics.update(
                        raw_detection_observations=len(geometry),
                        raw_gt_matched_observations=len(labels),
                        raw_detection_coverage=len(labels) / sum(counts.values()),
                    )
                    result["metrics"][f"{model}/{game}/{threshold}/{policy}"] = metrics
                    # Observation error ledger uses the single whole-game mapping, never a per-frame best match.
                    if threshold == 0.5 and policy == "all_profiles":
                        mapping = metrics["profile_to_gt_one_to_one"]
                        errors = []
                        for i, row in enumerate(model_rows[model]):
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
                        ledger = output / f"errors-{model}-{game}.jsonl"
                        with ledger.open("x") as stream:
                            for error in errors:
                                stream.write(json.dumps(error) + "\n")
                        correspondence = output / f"archive-correspondence-{model}-{game}.jsonl"
                        with correspondence.open("x") as stream:
                            for i, row in enumerate(model_rows[model]):
                                if row[field]:
                                    stream.write(
                                        json.dumps(
                                            {
                                                **geometry[i],
                                                "profiles": row[field],
                                                "segments": row["segments"],
                                                "gt": archive_labels.get(i),
                                                "iou": archive_ious.get(i),
                                            }
                                        )
                                        + "\n"
                                    )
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
    write(output / "summary.json", result)
    write(
        output / "artifact-hashes.json",
        {p.name: file_sha(p) for p in output.iterdir() if p.is_file()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--vault", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.outputs, args.out)
    else:
        score(args.prepared, args.freeze_sha256, args.vault, args.out)


if __name__ == "__main__":
    main()
