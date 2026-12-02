#!/usr/bin/env python
"""Render a contact sheet around a boundary frame for visual label review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_tracks(path: Path) -> dict[int, list[dict]]:
    tracks: dict[int, list[dict]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tracks.setdefault(int(row["track_id"]), []).append(row)
    for rows in tracks.values():
        rows.sort(key=lambda row: row["frame_idx"])
    return tracks


def nearest(rows: list[dict], frame: int) -> dict | None:
    if not rows:
        return None
    return min(rows, key=lambda row: abs(int(row["frame_idx"]) - frame))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--tracks", required=True)
    parser.add_argument("--track", type=int, required=True)
    parser.add_argument("--boundary", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--window", type=int, default=24)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    tracks = load_tracks(Path(args.tracks))
    rows = tracks.get(args.track, [])
    offsets = [-24, -18, -12, -8, -4, -2, -1, 0, 1, 2, 4, 8, 12, 18, 24]
    tiles = []
    for offset in offsets:
        frame = args.boundary + offset
        if frame < 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            continue
        row = nearest(rows, frame)
        if row is not None:
            bbox = [int(round(value)) for value in row["bbox_xyxy"]]
            cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 3)
            cv2.putText(
                image,
                f"f{frame} T{args.track}",
                (bbox[0], max(24, bbox[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                image,
                f"f{frame} no track",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        h, w = image.shape[:2]
        image = cv2.resize(image, (480, int(480 * h / w)))
        tiles.append(image)
    cap.release()
    if not tiles:
        raise SystemExit("no frames decoded")
    cols = 5
    rows_count = (len(tiles) + cols - 1) // cols
    tile_h, tile_w = tiles[0].shape[:2]
    sheet = np.zeros((rows_count * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        y, x = divmod(index, cols)
        sheet[y * tile_h : (y + 1) * tile_h, x * tile_w : (x + 1) * tile_w] = tile
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(json.dumps({"out": args.out, "tiles": len(tiles)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
