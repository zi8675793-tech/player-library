"""Extract a few evenly spaced crops per track from a MOT-style clip folder.

Used to build blind labeling sheets for a game that only ships videos plus
``tracks.jsonl``.  Frames are read sequentially once per clip, so this stays
linear instead of seeking per crop.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2


def load_tracks(path: Path) -> dict[int, list[dict]]:
    tracks: dict[int, list[dict]] = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tracks[int(row["track_id"])].append(row)
    for rows in tracks.values():
        rows.sort(key=lambda row: row["frame_idx"])
    return tracks


def pick(rows: list[dict], count: int) -> list[dict]:
    if len(rows) <= count:
        return rows
    step = (len(rows) - 1) / (count - 1)
    return [rows[round(i * step)] for i in range(count)]


def crop(image, box, pad: float = 0.08):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - pad * w, x2 + pad * w
    y1, y2 = y1 - pad * h, y2 + pad * h
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))
    if x2 - x1 < 16 or y2 - y1 < 32:
        return None
    return image[y1:y2, x1:x2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--min-observations", type=int, default=4)
    parser.add_argument("--min-det", type=float, default=0.5)
    args = parser.parse_args()

    manifest = {}
    for clip_dir in sorted(args.tracks_root.iterdir(), key=lambda p: p.name):
        tracks_path = clip_dir / "tracks.jsonl"
        video_path = args.video_root / f"{clip_dir.name}.mp4"
        if not tracks_path.is_file() or not video_path.is_file():
            continue
        tracks = load_tracks(tracks_path)
        wanted: dict[int, list[tuple[int, int, list[float]]]] = {}
        for tid, rows in tracks.items():
            usable = [r for r in rows if float(r.get("det_score") or 0) >= args.min_det]
            if len(usable) < args.min_observations:
                continue
            for row in pick(usable, args.frames):
                wanted.setdefault(int(row["frame_idx"]), []).append(
                    (tid, int(row["frame_idx"]), list(row["bbox_xyxy"]))
                )
        if not wanted:
            continue

        out_dir = args.out / clip_dir.name / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise SystemExit(f"cannot open {video_path}")
        written = defaultdict(int)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for tid, frame_idx, box in wanted.get(index, ()):
                patch = crop(frame, box)
                if patch is None:
                    continue
                path = out_dir / f"T{tid:05d}-F{frame_idx:06d}.png"
                cv2.imwrite(str(path), patch)
                written[tid] += 1
            index += 1
        capture.release()
        kept = {tid: n for tid, n in written.items() if n >= args.min_observations}
        manifest[clip_dir.name] = {"tracks": len(kept), "crops": sum(kept.values())}
        print(f"{clip_dir.name}: {len(kept)} tracks, {sum(kept.values())} crops", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
