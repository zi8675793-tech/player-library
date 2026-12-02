#!/usr/bin/env python
"""Offline-only scan of L2 same-track appearance evidence on frozen 16/51 cases.

This reads human verdicts to *evaluate* thresholds. It never feeds a verdict
back into inference. For every reviewed segment it samples the frozen crops,
computes the same 3x3 cross-window cosine used by ``split.detect_track_change_points``,
and reports the best split point inside that segment.

The output is deliberately a diagnostic: if the 16 positives and 51 clean
segments overlap completely, no appearance-only threshold can be safe.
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


def _auc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positives) * len(negatives))


def _window_scores(embeddings: np.ndarray) -> list[dict[str, float]]:
    n = len(embeddings)
    scores: list[dict[str, float]] = []
    for i in range(n - 1):
        left = embeddings[max(0, i - 2) : i + 1]
        right = embeddings[i + 1 : min(n, i + 4)]
        cross = 1.0 - left @ right.T
        d_cross = float(cross.mean())

        def inner(block: np.ndarray) -> float:
            if len(block) < 2:
                return 0.0
            dist = 1.0 - block @ block.T
            return float(dist[np.triu_indices(len(block), k=1)].mean())

        margin = d_cross - max(inner(left), inner(right))
        scores.append(
            {
                "index": float(i),
                "d_cross": d_cross,
                "cosine": 1.0 - d_cross,
                "margin": margin,
            }
        )
    return scores


def _load_segment_embeddings(
    game_dir: Path,
    video: int,
    track: int,
    start: int,
    end: int,
    extractor: ViTAppearanceExtractor,
) -> tuple[np.ndarray, list[int], int]:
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

    vectors: list[np.ndarray] = []
    frames: list[int] = []
    rejected = 0
    for frame, path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            rejected += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            embedding = extractor.extract(rgb)
        except ValueError:
            rejected += 1
            continue
        vectors.append(np.asarray(embedding.vector, dtype=np.float32))
        frames.append(frame)
    if not vectors:
        return np.zeros((0, 1), dtype=np.float32), [], rejected
    return np.vstack(vectors), frames, rejected


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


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
            game_dir = games_root / item["game"]
            embeddings, frames, rejected = _load_segment_embeddings(
                game_dir, video, track, start, int(item["end"]), extractor
            )
            usable = len(frames)
            scores = _window_scores(embeddings) if usable >= 2 else []
            best_cos = max((score["cosine"] for score in scores), default=0.0)
            best_margin = max((score["margin"] for score in scores), default=0.0)
            # A split needs both a strong cross distance and a margin over
            # within-side variation; keep the best joint point for the scan.
            joint = [score for score in scores if score["cosine"] >= 0.0 and score["margin"] >= 0.0]
            joint_best = max(
                joint,
                key=lambda score: score["cosine"] - max(0.0, 0.10 - score["margin"]),
                default={"cosine": 0.0, "margin": 0.0},
            )
            cases.append(
                {
                    "label": label,
                    "game": item["game"],
                    "profile": item.get("profile", ""),
                    "segment_id": segment_id,
                    "start": start,
                    "end": int(item["end"]),
                    "usable_crops": usable,
                    "rejected_crops": rejected,
                    "best_cosine": best_cos,
                    "best_margin": best_margin,
                    "best_margin_cosine": joint_best["cosine"],
                    "best_joint_margin": joint_best["margin"],
                }
            )
            print(
                json.dumps(
                    {
                        "case": segment_id,
                        "label": label,
                        "usable": usable,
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

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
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
        "purpose": "offline threshold diagnosis on frozen human verdicts; labels never used for inference",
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
