"""Build a stratified blind visual-audit sample for L2 accepted segments.

Reads only the frozen run database, the run video mapping and original videos.
It never reads annotations.csv or target/.  The script writes a fixed sample
plan first, then contact sheets for each sampled segment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.evaluation.blind_audit import (  # noqa: E402
    build_paired_audit_plan,
    load_run_matched_segments,
    select_observation_positions,
)

CLIP_QUOTAS = {
    "3": 4,
    "6": 3,
    "11": 6,
    "20": 3,
    "30": 4,
    "37": 4,
    "43": 6,
    "50": 5,
    "63": 2,
    "68": 3,
}
SEED = 20261202
FRAME_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _load(
    path: Path, match_id: str = "20250501_LAL_MIN"
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    connection = sqlite3.connect(path)
    decisions = {
        segment_id: json.loads(payload)
        for segment_id, payload in connection.execute(
            "select segment_id, json from dual_stream_decisions where match_id=?", (match_id,)
        )
    }
    segments = {
        segment_id: json.loads(payload)
        for segment_id, payload in connection.execute(
            "select segment_id, segment_json from dual_stream_segments where match_id=?",
            (match_id,),
        )
    }
    profiles = {
        player_id: json.loads(payload)
        for player_id, payload in connection.execute(
            "select player_id, json from dual_stream_profiles where match_id=?", (match_id,)
        )
    }
    connection.close()
    return decisions, segments, profiles


def _row(
    segment_id: str, decision: dict[str, Any], segment: dict[str, Any], profiles: dict[str, Any]
) -> dict[str, Any]:
    player_id = decision.get("target_player_id")
    profile = profiles.get(player_id, {})
    start = float(segment.get("start_time_s", 0.0))
    end = float(segment.get("end_time_s", start))
    return {
        "segment_id": segment_id,
        "clip": segment_id.split("_")[0],
        "track": int(segment.get("local_track_id", segment_id.split("_")[1])),
        "player_id": player_id,
        "player_name": profile.get("display_name"),
        "jersey_number": profile.get("confirmed_jersey_number"),
        "start_s": start,
        "end_s": end,
        "duration_s": round(end - start, 3),
        "n_obs": int(segment.get("observation_count", len(segment.get("observations", [])))),
    }


def _choose(rows: list[dict[str, Any]], quota: int, rng: random.Random) -> list[dict[str, Any]]:
    if quota <= 0 or not rows:
        return []
    if quota >= len(rows):
        return sorted(rows, key=lambda row: row["segment_id"])
    ordered = sorted(rows, key=lambda row: (-row["duration_s"], row["segment_id"]))
    chosen: list[dict[str, Any]] = [ordered[0]]
    used_players = {ordered[0]["player_id"]}
    # Cover distinct profiles before filling by duration/random.
    for row in ordered[1:]:
        if len(chosen) >= quota:
            break
        if row["player_id"] not in used_players:
            chosen.append(row)
            used_players.add(row["player_id"])
    remaining = [
        row for row in rows if row["segment_id"] not in {item["segment_id"] for item in chosen}
    ]
    rng.shuffle(remaining)
    for row in remaining:
        if len(chosen) >= quota:
            break
        chosen.append(row)
    return sorted(chosen, key=lambda row: row["segment_id"])


def build_plan(
    database: Path,
    video_paths: dict[str, str],
    *,
    arm: str,
    quotas: dict[str, int],
) -> list[dict[str, Any]]:
    decisions, segments, profiles = _load(database)
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment_id, decision in decisions.items():
        if decision.get("outcome") != "matched_existing":
            continue
        segment = segments.get(segment_id)
        if segment is None:
            continue
        by_clip[segment_id.split("_")[0]].append(_row(segment_id, decision, segment, profiles))
    rng = random.Random(SEED)
    plan: list[dict[str, Any]] = []
    for clip in sorted(quotas, key=int):
        chosen = _choose(by_clip.get(clip, []), quotas[clip], rng)
        for row in chosen:
            row = dict(row)
            row["arm"] = arm
            row["video_path"] = video_paths[clip]
            row["selection"] = "longest+distinct_player+seeded_fill"
            plan.append(row)
    return plan


def _read_frame(capture: cv2.VideoCapture, frame_idx: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = capture.read()
    return frame if ok else None


def _tile(
    frame: np.ndarray, bbox: list[float], label: str, width: int = 640, height: int = 360
) -> np.ndarray:
    canvas = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = bbox
    pad_x = max(4.0, (x2 - x1) * 0.06)
    pad_y = max(4.0, (y2 - y1) * 0.04)
    x1, y1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
    x2, y2 = int(min(frame.shape[1] - 1, x2 + pad_x)), int(min(frame.shape[0] - 1, y2 + pad_y))
    sx, sy = width / frame.shape[1], height / frame.shape[0]
    cv2.rectangle(
        canvas, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (0, 0, 255), 3
    )
    cv2.rectangle(canvas, (0, 0), (width, 30), (0, 0, 0), -1)
    cv2.putText(
        canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA
    )
    return canvas


def render_sheet(
    row: dict[str, Any],
    output: Path,
    *,
    boundary_dense: bool = True,
    header_override: str | None = None,
) -> None:
    # Samples the segment's own observation list, so every bbox is the exact
    # track observation that produced the decision.
    decisions, segments, _ = _load(Path(row["database"]))
    segment = segments[row["segment_id"]]
    observations = sorted(segment["observations"], key=lambda item: int(item["frame_idx"]))
    if not observations:
        raise ValueError(f"{row['segment_id']} has no observations")
    positions = select_observation_positions(len(observations), boundary_dense=boundary_dense)
    capture = cv2.VideoCapture(row["video_path"])
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {row['video_path']}")
    tiles = []
    for position in positions:
        observation = observations[position]
        frame = _read_frame(capture, int(observation["frame_idx"]))
        if frame is None:
            continue
        label = (
            f"f{int(observation['frame_idx'])} t={float(observation.get('timestamp_s', 0)):.2f}s"
        )
        tiles.append(_tile(frame, [float(v) for v in observation["bbox_xyxy"]], label))
    capture.release()
    if not tiles:
        raise RuntimeError(f"no frames rendered for {row['segment_id']}")
    cols = 3
    n_rows = 4 if len(tiles) > 6 else 2
    target_tiles = cols * n_rows
    while len(tiles) < target_tiles:
        tiles.append(tiles[-1].copy())
    sheet = np.zeros((40 + n_rows * 360, cols * 640, 3), dtype=np.uint8)
    header = header_override or (
        f"{row['segment_id']} | {row['player_name']} #{row['jersey_number']} | {row['duration_s']:.1f}s | n={row['n_obs']}"
    )
    cv2.putText(
        sheet, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA
    )
    for index, tile in enumerate(tiles[:target_tiles]):
        y = 40 + (index // cols) * 360
        x = (index % cols) * 640
        sheet[y : y + 360, x : x + 640] = tile
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--arm-b-database", type=Path, default=None)
    parser.add_argument("--run-config", type=Path, default=None)
    parser.add_argument("--videos-dir", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, default=None)
    parser.add_argument("--arm-b-evidence-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", default="l2g")
    parser.add_argument("--arm-b", default="candidate")
    parser.add_argument("--target-n", type=int, default=80)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--uniform-6", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    video_paths: dict[str, str] = {}
    if args.run_config is not None:
        config = json.loads(args.run_config.read_text(encoding="utf-8"))
        video_paths = {str(key): str(value) for key, value in config.get("video_paths", {}).items()}
    if not video_paths and args.videos_dir is not None:
        video_paths = {p.stem: str(p) for p in sorted(args.videos_dir.glob("*.mp4"))}

    boundary_dense = not args.uniform_6
    args.out.mkdir(parents=True, exist_ok=True)

    if args.arm_b_database is not None:
        rows_a = load_run_matched_segments(args.database, evidence_dir=args.evidence_dir)
        rows_b = load_run_matched_segments(
            args.arm_b_database, evidence_dir=args.arm_b_evidence_dir
        )
        blind_plan, blinding_key = build_paired_audit_plan(
            rows_a,
            rows_b,
            arm_a=args.arm,
            arm_b=args.arm_b,
            target_n=args.target_n,
            seed=args.seed,
        )
        canonical = json.dumps(blind_plan, ensure_ascii=False, sort_keys=True, indent=2)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        (args.out / "paired-sample-plan.json").write_text(canonical + "\n", encoding="utf-8")
        (args.out / "paired-sample-plan.sha256").write_text(digest + "\n", encoding="utf-8")
        (args.out / "blinding-key.json").write_text(
            json.dumps(blinding_key, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "mode": "paired",
                    "pairs": len(blind_plan),
                    "dual_rater_pairs": sum(1 for item in blind_plan if item["dual_rater"]),
                    "sha256": digest,
                },
                ensure_ascii=False,
            )
        )
        if args.render:
            for item, key_row in zip(blind_plan, blinding_key, strict=True):
                clip = item["clip"]
                vpath = video_paths[clip]
                for slot_idx in (1, 2):
                    slot_arm = key_row[f"slot_{slot_idx}_arm"]
                    db = args.database if slot_arm == args.arm else args.arm_b_database
                    slot_info = item[f"slot_{slot_idx}"]
                    render_row = {
                        "database": str(db),
                        "video_path": vpath,
                        "segment_id": slot_info["segment_id"],
                        "player_name": slot_info["player_name"],
                        "jersey_number": slot_info["jersey_number"],
                        "duration_s": slot_info["duration_s"],
                        "n_obs": 0,
                    }
                    header = (
                        f"{item['pair_id']} slot_{slot_idx} | {slot_info['segment_id']} | "
                        f"{slot_info['player_name']} #{slot_info['jersey_number']} | "
                        f"{slot_info['duration_s']:.1f}s"
                    )
                    render_sheet(
                        render_row,
                        args.out / f"{item['pair_id']}_slot{slot_idx}.jpg",
                        boundary_dense=boundary_dense,
                        header_override=header,
                    )
        return

    plan = build_plan(args.database, video_paths, arm=args.arm, quotas=CLIP_QUOTAS)
    for row in plan:
        row["database"] = str(args.database)
        row["sheet"] = str(args.out / f"{args.arm}_{row['segment_id']}.jpg")
    canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    (args.out / f"{args.arm}-sample-plan.json").write_text(canonical + "\n")
    (args.out / f"{args.arm}-sample-plan.sha256").write_text(digest + "\n")
    print(
        json.dumps({"arm": args.arm, "segments": len(plan), "sha256": digest}, ensure_ascii=False)
    )
    if args.render:
        for index, row in enumerate(plan, 1):
            render_sheet(row, Path(row["sheet"]), boundary_dense=boundary_dense)
            print(f"[{index}/{len(plan)}] {row['segment_id']}", flush=True)


if __name__ == "__main__":
    main()
