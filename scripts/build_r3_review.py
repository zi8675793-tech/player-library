"""Cut side-by-side crop strips for R3-trigger review (read-only).

Reads review-plan.json (frames pre-selected from the frozen shadow scan), decodes
each clip once, and writes one annotated strip per triggered track plus contact
sheets for triage. No model inference, no gallery writes, no labels.

Usage:
    python scripts/build_r3_review.py --plan review-plan.json \
        --tracks-root /root/autodl-tmp/data_lal_min/track --out-dir /tmp/r3-review
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CROP_HEIGHT = 260
HEADER = 46
FOOTER = 40
MARGIN = 0.12
A_COLOR = (40, 40, 220)  # BGR red-ish for pair[0]
B_COLOR = (220, 90, 30)  # BGR blue-ish for pair[1]
N_COLOR = (70, 70, 70)


def load_rows(path: Path) -> dict[int, dict[int, dict[str, Any]]]:
    grouped: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped[int(row["track_id"])][int(row["frame_idx"])] = row
    return grouped


def decode_crops(
    video: Path, wanted: dict[int, list[tuple[int, tuple[float, ...]]]]
) -> dict[int, np.ndarray]:
    crops: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    last = max(wanted) if wanted else -1
    index = 0
    try:
        while index <= last:
            if not capture.grab():
                break
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                for frame_no, bbox in wanted[index]:
                    x1, y1, x2, y2 = bbox
                    pad_x = (x2 - x1) * MARGIN
                    pad_y = (y2 - y1) * MARGIN
                    left = max(0, math.floor(x1 - pad_x))
                    top = max(0, math.floor(y1 - pad_y))
                    right = min(width, math.ceil(x2 + pad_x))
                    bottom = min(height, math.ceil(y2 + pad_y))
                    if left < right and top < bottom:
                        crops[frame_no] = frame[top:bottom, left:right].copy()
            index += 1
    finally:
        capture.release()
    return crops


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    ratio = height / image.shape[0]
    return cv2.resize(
        image, (max(1, int(round(image.shape[1] * ratio))), height), interpolation=cv2.INTER_AREA
    )


def compose_strip(crops: dict[int, np.ndarray], entry: dict[str, Any]) -> np.ndarray:
    pair = entry["pair"]
    tiles = []
    for item in entry["frames"]:
        frame_no = item["frame"]
        crop = crops.get(frame_no)
        if crop is None:
            tile = np.full((CROP_HEIGHT, 90, 3), 235, dtype=np.uint8)
            cv2.putText(
                tile, "no row", (6, CROP_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, N_COLOR, 1
            )
        else:
            tile = resize_to_height(crop, CROP_HEIGHT)
        tile = cv2.copyMakeBorder(tile, 0, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        canvas = np.full((HEADER + CROP_HEIGHT, tile.shape[1], 3), 255, dtype=np.uint8)
        canvas[HEADER:, :] = tile
        number, conf = item.get("number"), item.get("conf")
        color = N_COLOR
        if number is not None:
            color = A_COLOR if number == pair[0] else (B_COLOR if number == pair[1] else N_COLOR)
        label = f"f{frame_no}"
        cv2.putText(canvas, label, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
        if number is not None:
            cv2.putText(
                canvas, f"{number}@{conf:.2f}", (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1
            )
        tiles.append(canvas)
    strip = np.hstack(tiles)
    sheet = np.full((strip.shape[0] + FOOTER, strip.shape[1], 3), 255, dtype=np.uint8)
    sheet[: strip.shape[0]] = strip
    header = (
        f"clip {entry['clip']}  track {entry['track']}  pair {pair[0]}/{pair[1]}  "
        f"flips {entry['transitions']}  d_cross {entry['d_cross']}"
    )
    cv2.putText(
        sheet, header, (6, strip.shape[0] + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 1
    )
    return sheet


def contact_sheet(strips: list[np.ndarray], path: Path) -> None:
    width = max(s.shape[1] for s in strips)
    if width > 1900:
        resized = []
        for strip in strips:
            ratio = 1900 / strip.shape[1]
            resized.append(
                cv2.resize(
                    strip,
                    (1900, int(round(strip.shape[0] * ratio))),
                    interpolation=cv2.INTER_AREA,
                )
            )
        strips = resized
        width = 1900
    padded = []
    for strip in strips:
        if strip.shape[1] < width:
            strip = cv2.copyMakeBorder(
                strip, 0, 0, 0, width - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
        padded.append(strip)
        padded.append(np.full((8, width, 3), 0, dtype=np.uint8))
    cv2.imwrite(str(path), np.vstack(padded), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--tracks-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-sheet", type=int, default=5)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = plan["tracks"]
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_clip[str(entry["clip"])].append(entry)

    strips_dir = args.out_dir / "strips"
    sheets_dir = args.out_dir / "sheets"
    strips_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for clip, clip_entries in sorted(by_clip.items()):
        rows_by_track = load_rows(args.tracks_root / clip / "tracks.jsonl")
        meta = json.loads((args.tracks_root / clip / "video_meta.json").read_text(encoding="utf-8"))
        wanted: dict[int, list[tuple[int, tuple[float, ...]]]] = defaultdict(list)
        per_entry_frames: dict[int, list[dict[str, Any]]] = {}
        for entry in clip_entries:
            frames = []
            for item in entry["frames"]:
                row = rows_by_track.get(entry["track"], {}).get(item["frame"])
                if row is None:
                    continue
                wanted[item["frame"]].append(
                    (item["frame"], tuple(float(v) for v in row["bbox_xyxy"]))
                )
                frames.append(item["frame"])
            per_entry_frames[entry["track"]] = frames
        crops = decode_crops(Path(meta["input_path"]), wanted)
        for entry in clip_entries:
            crops_for_entry = {f: crops[f] for f in per_entry_frames[entry["track"]] if f in crops}
            strip = compose_strip(crops_for_entry, entry)
            out = strips_dir / f"clip{clip}-t{entry['track']}.jpg"
            cv2.imwrite(str(out), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            manifest.append(
                {
                    "clip": clip,
                    "track": entry["track"],
                    "pair": entry["pair"],
                    "strip": str(out),
                    "frames": per_entry_frames[entry["track"]],
                    "found": sorted(crops_for_entry),
                    "video": meta["input_path"],
                }
            )
            print(f"strip clip {clip} track {entry['track']}", flush=True)

    for start in range(0, len(manifest), args.per_sheet):
        chunk = manifest[start : start + args.per_sheet]
        strips = [cv2.imread(item["strip"]) for item in chunk]
        contact_sheet(strips, sheets_dir / f"sheet-{start // args.per_sheet:02d}.jpg")

    (args.out_dir / "manifest.json").write_text(
        json.dumps({"strips": manifest}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"done: {len(manifest)} strips, {math.ceil(len(manifest) / args.per_sheet)} sheets")


if __name__ == "__main__":
    main()
