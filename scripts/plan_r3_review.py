"""Build a frame plan for visually reviewing R3-triggered tracks.

Reads the frozen R3 shadow-scan artifacts (analysis.json + clip-<id>.json) and
picks up to 8 already-sampled frames per triggered track: track start/end plus
the strongest read of each number in the oscillating pair. No video is decoded
here and no labels are read; the plan is only a list of (frame -> bbox) to cut.

Usage:
    python scripts/plan_r3_review.py --run-dir var/r3-shadow-scan/run-... \
        --out var/r3-shadow-scan/run-.../review-plan.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

MAX_FRAMES = 8


def pick_frames(track: dict[str, Any], pair: list[int]) -> list[dict[str, Any]]:
    reads = [r for r in track.get("reads", []) if r.get("number") is not None]
    by_number: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for read in reads:
        by_number[int(read["number"])].append(read)

    chosen: dict[int, dict[str, Any]] = {}

    def add(frame: int, number: int | None, conf: float | None) -> None:
        if frame not in chosen:
            chosen[frame] = {"frame": int(frame), "number": number, "conf": conf}

    add(int(track["start_frame"]), None, None)
    add(int(track["end_frame"]), None, None)
    for number in pair:
        for read in by_number.get(int(number), []):
            add(int(read["frame"]), int(number), round(float(read["confidence"]), 3))
    # Keep the two strongest reads per number if the track is dense.
    for number in pair:
        group = sorted(by_number.get(int(number), []), key=lambda r: -float(r["confidence"]))
        for read in group[:2]:
            chosen[int(read["frame"])] = {
                "frame": int(read["frame"]),
                "number": int(number),
                "conf": round(float(read["confidence"]), 3),
            }
    frames = sorted(chosen)
    if len(frames) > MAX_FRAMES:
        # Always keep both numbers represented; thin out the rest evenly.
        keep = {frames[0], frames[-1]}
        for number in pair:
            group = sorted(by_number.get(int(number), []), key=lambda r: -float(r["confidence"]))
            keep.update(int(r["frame"]) for r in group[:2])
        rest = [f for f in frames if f not in keep]
        budget = MAX_FRAMES - len(keep)
        if budget > 0 and rest:
            step = max(1, len(rest) // budget)
            keep.update(rest[::step][:budget])
        frames = sorted(keep)[:MAX_FRAMES]
    return [chosen[f] for f in frames]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    analysis = json.loads((args.run_dir / "analysis.json").read_text(encoding="utf-8"))
    triggers: list[dict[str, Any]] = analysis["triggers"]
    clip_cache: dict[str, dict[str, Any]] = {}
    entries = []
    for trigger in triggers:
        clip = str(trigger["clip"])
        if clip not in clip_cache:
            clip_cache[clip] = json.loads(
                (args.run_dir / f"clip-{clip}.json").read_text(encoding="utf-8")
            )
        tracks = {int(t["track_id"]): t for t in clip_cache[clip]["tracks"]}
        track = tracks[int(trigger["track"])]
        pair = [int(v) for v in trigger["pair"]]
        entries.append(
            {
                "clip": clip,
                "track": int(trigger["track"]),
                "pair": pair,
                "transitions": int(trigger["transitions"]),
                "d_cross": round(float(trigger["d_cross"]), 4),
                "span": int(track["span_frames"]),
                "frames": pick_frames(track, pair),
            }
        )
    payload = {"run_dir": str(args.run_dir), "tracks": entries}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(entries)} tracks, {sum(len(e['frames']) for e in entries)} frames")


if __name__ == "__main__":
    main()
