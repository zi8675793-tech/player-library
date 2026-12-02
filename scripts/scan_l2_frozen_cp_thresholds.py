#!/usr/bin/env python
"""Offline score the frozen full-track change points against the 16/51 verdicts.

This reads the frozen `input-<video>.json` files, takes only change points that
overlap the reviewed segment, and reports their appearance cosine. It does not
run inference and does not feed verdicts into any model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--games-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    games_root = Path(args.games_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    for label, items in (("positive", manifest["positives"]), ("negative", manifest["negatives"])):
        for item in items:
            segment_id = item["segment_id"]
            video, track, start = (int(part) for part in segment_id.split("_"))
            end = int(item["end"])
            input_path = games_root / item["game"] / f"input-{video}.json"
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            track_entry = next(
                (entry for entry in payload.get("track_splits", []) if entry["track_id"] == track),
                None,
            )
            change_points = [] if track_entry is None else track_entry.get("change_points", [])
            overlapping = [
                cp
                for cp in change_points
                if cp["transition_end"] >= start and cp["transition_start"] <= end
            ]
            scores = [1.0 - float(cp["d_cross"]) for cp in overlapping]
            best = max(scores, default=0.0)
            cases.append(
                {
                    "label": label,
                    "game": item["game"],
                    "profile": item.get("profile", ""),
                    "segment_id": segment_id,
                    "start": start,
                    "end": end,
                    "track_cp_count": len(change_points),
                    "overlapping_cp_count": len(overlapping),
                    "best_cosine": best,
                    "reasons": " | ".join(cp.get("reason", "") for cp in overlapping),
                }
            )
            print(
                json.dumps(
                    {
                        "case": segment_id,
                        "label": label,
                        "overlap_cps": len(overlapping),
                        "best_cosine": round(best, 4),
                    }
                ),
                flush=True,
            )

    positives = [case for case in cases if case["label"] == "positive"]
    negatives = [case for case in cases if case["label"] == "negative"]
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
        "purpose": "offline frozen full-track CP threshold check; labels never used for inference",
        "positive_n": len(positives),
        "negative_n": len(negatives),
        "positive_score": {
            "min": min(pos_scores) if pos_scores else None,
            "median": _percentile(pos_scores, 0.50),
            "max": max(pos_scores) if pos_scores else None,
        },
        "negative_score": {
            "min": min(neg_scores) if neg_scores else None,
            "median": _percentile(neg_scores, 0.50),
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
