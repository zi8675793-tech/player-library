#!/usr/bin/env python
"""Offline evaluation of number-timeline candidates against the frozen L2 gate.

This script does not touch the production splitter.  It reads the frozen crops,
runs an OCR backend on each track, proposes stable number changes, and optionally
keeps only those with a minimum appearance distance at the boundary.  The default
backend is PARSeq; ``--ocr-backend ebqwen`` reproduces the production reader.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/eval_number_timeline_candidates.py \
        --manifest var/gta-calibration/run-20261129T073000Z/manifest.json \
        --games-root var/l2-20261201/recall-audit/frozen/games \
        --out var/l2-20261201/recall-audit/timeline-eval
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app.features.appearance import AppearanceExtractor
from app.features.jersey_number import JerseyNumberExtractor, PARSeqJerseyExtractor
from app.features.number_timeline import NumberReading, detect_number_switches

_DIGITS = re.compile(r"[0-9]{1,2}")


def _crop_files(games_root: Path, game: str, video: int, track: int) -> list[Path]:
    return sorted(
        (games_root / game / "crops" / str(video) / "samples").glob(f"T{track:05d}-F*.png")
    )


def _frame_of(path: Path) -> int:
    return int(path.stem.split("-F")[-1])


def _readings(
    files: list[Path], extractor: JerseyNumberExtractor, cache_path: Path
) -> list[NumberReading]:
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        images = [np.array(Image.open(path).convert("RGB")) for path in files]
        predictions = extractor.extract_batch(images, batch_size=16)
        payload = []
        for path, prediction in zip(files, predictions, strict=True):
            token = prediction.raw_text or (
                str(prediction.number) if prediction.number is not None else None
            )
            payload.append(
                {
                    "frame": _frame_of(path),
                    "number": int(token) if token and _DIGITS.fullmatch(token) else None,
                    "confidence": float(prediction.confidence),
                    "raw_text": token,
                }
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return [
        NumberReading(
            frame=int(item["frame"]),
            number=item["number"],
            confidence=max(float(item["confidence"]), 0.02),
            raw_text=item.get("raw_text"),
        )
        for item in payload
    ]


def _appearance_distance(
    files: list[Path], boundary_start: int, boundary_end: int, extractor: AppearanceExtractor
) -> float | None:
    left = [path for path in files if _frame_of(path) <= boundary_start][-3:]
    right = [path for path in files if _frame_of(path) >= boundary_end][:3]
    if not left or not right:
        return None
    left_vectors = [
        extractor.extract(np.array(Image.open(path).convert("RGB"))).vector for path in left
    ]
    right_vectors = [
        extractor.extract(np.array(Image.open(path).convert("RGB"))).vector for path in right
    ]
    distances = [1.0 - float(a @ b) for a in left_vectors for b in right_vectors]
    return float(np.mean(distances))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--games-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--min-span", type=int, default=12)
    parser.add_argument("--min-side-confidence", type=float, default=0.15)
    parser.add_argument("--min-appearance", type=float, default=0.0)
    parser.add_argument("--boundary-margin", type=int, default=15)
    parser.add_argument("--ocr-backend", choices=("parseq", "ebqwen"), default="parseq")
    parser.add_argument("--ebqwen-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--segment",
        action="append",
        default=None,
        help="Only evaluate these segment ids (repeatable), e.g. 17_9_0.",
    )
    parser.add_argument("--label", choices=("all", "positive", "negative"), default="all")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    games_root = Path(args.games_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache) if args.cache else out / "ocr-cache"

    if args.ocr_backend == "ebqwen":
        if not args.ebqwen_dir:
            parser.error("--ebqwen-dir is required for --ocr-backend ebqwen")
        from app.features.ebqwen_jersey import EBQwenJerseyExtractor

        jersey: JerseyNumberExtractor = EBQwenJerseyExtractor(
            directory=Path(args.ebqwen_dir), device=args.device or "cuda"
        )
    else:
        jersey = PARSeqJerseyExtractor(
            device=args.device or "cpu", min_ocr_confidence=0.01, use_fp16=False
        )
    appearance = AppearanceExtractor()
    rows: list[dict] = []

    for label, items in (("positive", manifest["positives"]), ("negative", manifest["negatives"])):
        if args.label != "all" and label != args.label:
            continue
        for item in items:
            if args.segment and item["segment_id"] not in set(args.segment):
                continue
            video = int(item["video"])
            track = int(item["track"])
            start = int(item["start"])
            end = int(item["end"])
            files = _crop_files(games_root, item["game"], video, track)
            row = {
                "label": label,
                "game": item["game"],
                "segment_id": item["segment_id"],
                "start": start,
                "end": end,
                "crop_count": len(files),
                "candidates": [],
                "interior_candidates": 0,
            }
            if not files:
                rows.append(row)
                continue
            readings = _readings(files, jersey, cache_root / f"{item['game']}_{video}_{track}.json")
            switches = detect_number_switches(
                readings,
                min_support=args.min_support,
                min_span_frames=args.min_span,
                min_side_confidence=args.min_side_confidence,
            )
            for switch in switches:
                distance = _appearance_distance(
                    files, switch.transition_start, switch.transition_end, appearance
                )
                kept = distance is None or distance >= args.min_appearance
                interior = (
                    switch.transition_start >= start + args.boundary_margin
                    and switch.transition_end <= end - args.boundary_margin
                )
                row["candidates"].append(
                    {
                        "left": switch.left_number,
                        "right": switch.right_number,
                        "start": switch.transition_start,
                        "end": switch.transition_end,
                        "support": switch.support,
                        "left_support": switch.left_support,
                        "right_support": switch.right_support,
                        "appearance_distance": None if distance is None else round(distance, 4),
                        "kept": kept,
                        "interior": interior,
                    }
                )
                if kept and interior:
                    row["interior_candidates"] += 1
            rows.append(row)
            print(
                json.dumps(
                    {
                        "case": item["segment_id"],
                        "label": label,
                        "candidates": len(row["candidates"]),
                        "interior": row["interior_candidates"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    positives = [row for row in rows if row["label"] == "positive"]
    negatives = [row for row in rows if row["label"] == "negative"]
    tp = sum(row["interior_candidates"] > 0 for row in positives)
    fp = sum(row["interior_candidates"] > 0 for row in negatives)
    summary = {
        "policy": {
            "ocr_backend": args.ocr_backend,
            "min_support": args.min_support,
            "min_span": args.min_span,
            "min_side_confidence": args.min_side_confidence,
            "min_appearance": args.min_appearance,
            "boundary_margin": args.boundary_margin,
        },
        "positive_n": len(positives),
        "negative_n": len(negatives),
        "tp": tp,
        "fp": fp,
        "recall": tp / len(positives) if positives else 0.0,
        "fpr": fp / len(negatives) if negatives else 0.0,
        "misses": [row for row in positives if row["interior_candidates"] == 0],
        "false_positives": [row for row in negatives if row["interior_candidates"] > 0],
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "stage": "complete",
                "tp": tp,
                "fp": fp,
                "positive_n": len(positives),
                "negative_n": len(negatives),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
