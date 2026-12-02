"""Compare PARSeq FP16 and FP32 on frozen jersey crops.

Item 4 of the remediation plan needs the FP16/FP32 question answered before any
naming-threshold work: production runs CUDA FP16, so every offline number has to
be shown not to come from precision loss. This tool runs the same checkpoint in
both precisions over a frozen crop set and reports per-image differences and
per-track vote decisions (production aggregation defaults).

Read-only: it never writes gallery state and never reads labels.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.jersey_number import (
    JerseyNumberPrediction,
    PARSeqJerseyExtractor,
    _aggregate_track_predictions,
)

CROP_RE = re.compile(r"^T(\d{5})-F(\d{6})\.png$")


def parse_crop_path(path: Path) -> tuple[str, int, int] | None:
    match = CROP_RE.match(path.name)
    if match is None:
        return None
    clip = path.parent.parent.name
    return clip, int(match.group(1)), int(match.group(2))


def summarize_pairs(
    pairs: Sequence[tuple[JerseyNumberPrediction, JerseyNumberPrediction]],
) -> dict[str, Any]:
    """Per-image FP16-vs-FP32 comparison. FP32 is treated as the reference."""
    conf_deltas = [abs(a.confidence - b.confidence) for a, b in pairs]
    numbers = sum(1 for a, b in pairs if a.number != b.number)
    legible = sum(1 for a, b in pairs if a.legible != b.legible)
    raw = sum(1 for a, b in pairs if (a.raw_text or "") != (b.raw_text or ""))
    both_none = sum(1 for a, b in pairs if a.number is None and b.number is None)
    changed_to_number = sum(1 for a, b in pairs if a.number != b.number and b.number is not None)
    changed_to_none = sum(1 for a, b in pairs if a.number != b.number and b.number is None)
    ordered = sorted(conf_deltas)
    return {
        "images": len(pairs),
        "number_mismatch": numbers,
        "number_mismatch_rate": numbers / len(pairs) if pairs else 0.0,
        "mismatch_fp32_number_fp16_none": changed_to_none,
        "mismatch_fp32_none_fp16_number": changed_to_number,
        "both_none": both_none,
        "legible_mismatch": legible,
        "raw_text_mismatch": raw,
        "confidence_max_abs_delta": max(conf_deltas) if conf_deltas else 0.0,
        "confidence_mean_abs_delta": float(np.mean(conf_deltas)) if conf_deltas else 0.0,
        "confidence_p99_abs_delta": ordered[int(0.99 * (len(ordered) - 1))] if ordered else 0.0,
    }


def aggregate_tracks(
    grouped: dict[tuple[str, int], list[tuple[int, JerseyNumberPrediction]]],
    *,
    min_support_frames: int,
    min_track_confidence: float,
    min_vote_margin: float,
) -> dict[tuple[str, int], JerseyNumberPrediction]:
    out: dict[tuple[str, int], JerseyNumberPrediction] = {}
    for key, frames in grouped.items():
        ordered = [pred for _, pred in sorted(frames, key=lambda item: item[0])]
        out[key] = _aggregate_track_predictions(
            ordered,
            min_support_frames=min_support_frames,
            min_track_confidence=min_track_confidence,
            min_vote_margin=min_vote_margin,
        )
    return out


def shard_keys(keys: list[tuple[str, int]], index: int, count: int) -> list[tuple[str, int]]:
    """Deterministic interleaved shard so parallel workers see the same population."""
    if count < 1 or not 0 <= index < count:
        raise ValueError("invalid shard")
    return keys[index::count] if count > 1 else keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops-root", type=Path, action="append", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--max-tracks", type=int, default=0, help="0 = all")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--min-support-frames", type=int, default=2)
    parser.add_argument("--min-track-confidence", type=float, default=0.78)
    parser.add_argument("--min-vote-margin", type=float, default=0.15)
    args = parser.parse_args()

    items: list[tuple[tuple[str, int], int, Path]] = []
    for root in args.crops_root:
        for path in sorted(root.rglob("*.png")):
            parsed = parse_crop_path(path)
            if parsed is not None:
                clip, track, frame = parsed
                items.append(((clip, track), frame, path))
    if not items:
        raise SystemExit("no crops found")

    by_track: dict[tuple[str, int], list[tuple[int, Path]]] = defaultdict(list)
    for key, frame, path in items:
        by_track[key].append((frame, path))
    keys = sorted(by_track)
    if args.max_tracks:
        step = max(1, math.ceil(len(keys) / args.max_tracks))
        keys = keys[::step]
    keys = shard_keys(keys, args.shard_index, args.shard_count)
    selected = [(key, frame, path) for key in keys for frame, path in sorted(by_track[key])]

    fp32 = PARSeqJerseyExtractor(
        weights_path=args.weights, device=args.device, use_fp16=False, batch_size=args.batch_size
    )
    fp16 = PARSeqJerseyExtractor(
        weights_path=args.weights, device=args.device, use_fp16=True, batch_size=args.batch_size
    )
    pred32: list[JerseyNumberPrediction] = []
    pred16: list[JerseyNumberPrediction] = []
    for start in range(0, len(selected), args.chunk_size):
        chunk = selected[start : start + args.chunk_size]
        images: list[np.ndarray] = []
        for _key, _frame, path in chunk:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"cannot read {path}")
            images.append(
                np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
            )
        pred32.extend(fp32.extract_batch(images, batch_size=args.batch_size))
        pred16.extend(fp16.extract_batch(images, batch_size=args.batch_size))
        print(f"  {start + len(chunk)}/{len(selected)}", flush=True)

    summary = summarize_pairs(list(zip(pred32, pred16)))
    grouped32: dict[tuple[str, int], list[tuple[int, JerseyNumberPrediction]]] = defaultdict(list)
    grouped16: dict[tuple[str, int], list[tuple[int, JerseyNumberPrediction]]] = defaultdict(list)
    for (key, frame, _path), p32, p16 in zip(selected, pred32, pred16):
        grouped32[key].append((frame, p32))
        grouped16[key].append((frame, p16))
    tracks32 = aggregate_tracks(
        grouped32,
        min_support_frames=args.min_support_frames,
        min_track_confidence=args.min_track_confidence,
        min_vote_margin=args.min_vote_margin,
    )
    tracks16 = aggregate_tracks(
        grouped16,
        min_support_frames=args.min_support_frames,
        min_track_confidence=args.min_track_confidence,
        min_vote_margin=args.min_vote_margin,
    )

    flips = [
        {
            "clip": clip,
            "track": track,
            "fp32": tracks32[clip, track].number,
            "fp32_conf": round(tracks32[clip, track].confidence, 4),
            "fp16": tracks16[clip, track].number,
            "fp16_conf": round(tracks16[clip, track].confidence, 4),
        }
        for clip, track in sorted(tracks32)
        if tracks32[clip, track].number != tracks16[clip, track].number
    ]
    per_clip: dict[str, dict[str, int]] = defaultdict(lambda: {"tracks": 0, "flips": 0})
    for clip, track in tracks32:
        per_clip[clip]["tracks"] += 1
    for flip in flips:
        per_clip[flip["clip"]]["flips"] += 1

    image_mismatches = [
        {
            "clip": key[0],
            "track": key[1],
            "frame": frame,
            "path": str(path),
            "fp32": [p32.number, round(p32.confidence, 4), p32.raw_text],
            "fp16": [p16.number, round(p16.confidence, 4), p16.raw_text],
        }
        for (key, frame, path), p32, p16 in zip(selected, pred32, pred16)
        if p32.number != p16.number
    ]

    payload = {
        "device": args.device,
        "weights": str(args.weights),
        "shard": [args.shard_index, args.shard_count],
        "crops_roots": [str(r) for r in args.crops_root],
        "tracks": len(tracks32),
        "summary": summary,
        "track_number_flips": len(flips),
        "track_number_flip_rate": len(flips) / len(tracks32) if tracks32 else 0.0,
        "flips": flips[:200],
        "per_clip": dict(sorted(per_clip.items())),
        "image_mismatches": image_mismatches[:200],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tracks": len(tracks32), **summary, "track_flips": len(flips)}))


if __name__ == "__main__":
    main()
