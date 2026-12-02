#!/usr/bin/env python
"""Offline scan of *actual* L2 split candidates on the frozen 16/51 cases.

Unlike ``scan_l2_appearance_thresholds.py`` (raw adjacent-window maximum), this
runs ``detect_track_change_points`` on each reviewed segment and scores only
change points that pass its margin/step/compact triggers. That is the same
candidate stream L2 sees before arbitration.

Evaluation-only: human verdicts are read solely to score thresholds.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.appearance import ViTAppearanceExtractor
from app.features.jersey_number import assess_image_quality
from app.features.split import detect_track_change_points


def _auc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positives) * len(negatives))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _load_crops(
    game_dir: Path, video: int, track: int, start: int, end: int
) -> tuple[list[tuple[int, np.ndarray, float]], int]:
    samples = game_dir / "crops" / str(video) / "samples"
    paths: list[tuple[int, Path]] = []
    for path in samples.glob(f"T{track:05d}-F*.png"):
        try:
            frame = int(path.stem.rsplit("-F", 1)[1])
        except (IndexError, ValueError):
            continue
        if start <= frame <= end:
            paths.append((frame, path))
    paths.sort()

    crops: list[tuple[int, np.ndarray, float]] = []
    rejected = 0
    for frame, path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            rejected += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        quality = assess_image_quality(rgb)
        if quality <= 0:
            rejected += 1
            continue
        crops.append((frame, bgr, float(quality)))
    return crops, rejected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--games-root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-crops", type=int, default=10)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    games_root = Path(args.games_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extractor = ViTAppearanceExtractor(
        weights_path=args.weights,
        device=args.device,
        use_fp16=args.device == "cuda",
    )

    cases: list[dict[str, Any]] = []
    for label, items in (("positive", manifest["positives"]), ("negative", manifest["negatives"])):
        for item in items:
            segment_id = item["segment_id"]
            video, track, start = (int(part) for part in segment_id.split("_"))
            crops, rejected = _load_crops(
                games_root / item["game"], video, track, start, int(item["end"])
            )
            change_points = detect_track_change_points(
                crops,
                min_track_duration=0,
                min_subsegment_duration=10,
                appearance_extractor=extractor,
            )
            cosines = [1.0 - float(cp.d_cross) for cp in change_points]
            margins = [float(cp.margin) for cp in change_points]
            best_cos = max(cosines, default=0.0)
            best_margin = max(margins, default=0.0)
            cases.append(
                {
                    "label": label,
                    "game": item["game"],
                    "profile": item.get("profile", ""),
                    "segment_id": segment_id,
                    "start": start,
                    "end": int(item["end"]),
                    "usable_crops": len(crops),
                    "rejected_crops": rejected,
                    "change_points": len(change_points),
                    "best_cosine": best_cos,
                    "best_margin": best_margin,
                    "reasons": " | ".join(cp.reason for cp in change_points),
                }
            )
            print(
                json.dumps(
                    {
                        "case": segment_id,
                        "label": label,
                        "usable": len(crops),
                        "cps": len(change_points),
                        "best_cosine": round(best_cos, 4),
                    }
                ),
                flush=True,
            )

    def kept(case: dict[str, Any]) -> bool:
        return case["usable_crops"] >= args.min_crops

    positives = [case for case in cases if case["label"] == "positive" and kept(case)]
    negatives = [case for case in cases if case["label"] == "negative" and kept(case)]
    pos_scores = [case["best_cosine"] for case in positives]
    neg_scores = [case["best_cosine"] for case in negatives]

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    rows = []
    for threshold in thresholds:
        tp = sum(score >= threshold for score in pos_scores)
        fp = sum(score >= threshold for score in neg_scores)
        rows.append(
            {
                "cosine_threshold": threshold,
                "tp": tp,
                "positive_n": len(positives),
                "recall": tp / len(positives) if positives else 0.0,
                "fp": fp,
                "negative_n": len(negatives),
                "fpr": fp / len(negatives) if negatives else 0.0,
            }
        )

    summary = {
        "purpose": "offline L2 candidate scan on frozen human verdicts; labels never used for inference",
        "mode": "detect_track_change_points(min_track_duration=0, min_subsegment_duration=10)",
        "min_crops": args.min_crops,
        "positive_n": len(positives),
        "negative_n": len(negatives),
        "positive_score": {
            "min": min(pos_scores) if pos_scores else None,
            "p25": _percentile(pos_scores, 0.25),
            "median": _percentile(pos_scores, 0.50),
            "p75": _percentile(pos_scores, 0.75),
            "max": max(pos_scores) if pos_scores else None,
        },
        "negative_score": {
            "min": min(neg_scores) if neg_scores else None,
            "p25": _percentile(neg_scores, 0.25),
            "median": _percentile(neg_scores, 0.50),
            "p75": _percentile(neg_scores, 0.75),
            "max": max(neg_scores) if neg_scores else None,
        },
        "auc": _auc(pos_scores, neg_scores),
        "thresholds": rows,
        "cases": cases,
    }
    (out / "scan.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0].keys()))
        writer.writeheader()
        writer.writerows(cases)
    print(
        json.dumps(
            {"stage": "complete", "out": str(out), "auc": summary["auc"]}, ensure_ascii=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
