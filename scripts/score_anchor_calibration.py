"""Score frozen EBQwen frame answers from video anchors against the calibration.

Prediction rows are produced first and hashed by the collection script; this scorer is
the only step that reads human jersey-number truth. The shipped calibration and gate
are applied unchanged, so the anchors are an external transfer check, not fit data.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from app.features.ocr_calibration import ScoreCalibration

_DIGITS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
_EPS = 1e-4


def digits_of(text: str | None) -> int:
    value = (text or "").strip()
    if len(value) == 1 and value in _DIGITS:
        return 1
    if len(value) == 2 and value[0] in _DIGITS[1:] and value[1] in _DIGITS:
        return 2
    return 0


def read_anchors(items: list[str]) -> dict[tuple[str, str], int | None]:
    truth = {}
    for item in items:
        dataset, path = item.split("=", 1)
        rows = json.loads(Path(path).read_text())
        for row in rows:
            filename = row.get("filename")
            frame = row.get("frame_idx")
            sample = row.get("sample_id") or f"{Path(filename or '').stem}-{frame}"
            number = str(row.get("jersey_number") or "").strip()
            truth[(dataset, sample)] = (
                int(number) if number.isdigit() and 1 <= len(number) <= 2 else None
            )
    return truth


def brier(probs: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((probs - correct) ** 2)) if len(probs) else float("nan")


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    if not len(probs):
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if mask.any():
            total += mask.mean() * abs(probs[mask].mean() - correct[mask].mean())
    return float(total)


def _rate(rows: list[dict], admitted: list[bool], correct: list[bool], is_positive: list[bool]):
    pos = sum(is_positive)
    neg = len(is_positive) - pos
    taken = [index for index, flag in enumerate(admitted) if flag]
    taken_positive = [index for index in taken if is_positive[index]]
    good = sum(1 for index in taken_positive if correct[index])
    return {
        "positives": pos,
        "negatives": neg,
        "admitted": len(taken_positive),
        "coverage": round(len(taken_positive) / pos, 4) if pos else 0.0,
        "precision": round(good / len(taken_positive), 4) if taken_positive else 0.0,
        "negative_admission": round(sum(1 for index in taken if not is_positive[index]) / neg, 4)
        if neg
        else None,
    }


def evaluate_rows(
    rows: list[dict],
    truth: dict[tuple[str, str], int | None],
    calibration: ScoreCalibration,
    *,
    roi_mode: str = "native",
    tau_raw: float = 0.85,
    tau_cal: float = 0.90,
) -> dict:
    by_dataset: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("status") != "ok" or row.get("roi_mode") != roi_mode:
            continue
        dataset, sample = row["id"].split("/", 1)
        if (dataset, sample) not in truth:
            continue
        by_dataset.setdefault(dataset, []).append({**row, "truth": truth[(dataset, sample)]})

    results = {}
    for dataset, items in sorted(by_dataset.items()):
        is_positive = [item["truth"] is not None for item in items]
        correct = [
            bool(item["truth"] is not None)
            and digits_of(item.get("text")) > 0
            and int(item["text"]) == item["truth"]
            for item in items
        ]
        probs = np.array(
            [
                calibration.probability(
                    float(item.get("score") or 0.0), digits_of(item.get("text"))
                )
                if digits_of(item.get("text"))
                else 0.0
                for item in items
            ]
        )
        valid = [
            index
            for index, item in enumerate(items)
            if item["truth"] is not None and math.isfinite(float(item.get("score") or 0.0))
        ]
        admitted_raw = [
            digits_of(item.get("text")) > 0 and float(item.get("score") or 0.0) >= tau_raw
            for item in items
        ]
        admitted_cal = [probs[index] >= tau_cal for index in range(len(items))]
        report = {
            "raw": _rate(items, admitted_raw, correct, is_positive),
            "calibrated": _rate(items, admitted_cal, correct, is_positive),
            "brier_raw": round(
                brier(
                    np.array([float(items[i]["score"]) for i in valid]),
                    np.array([correct[i] for i in valid], dtype=float),
                ),
                4,
            )
            if valid
            else None,
            "brier_calibrated": round(
                brier(probs[valid], np.array([correct[i] for i in valid], dtype=float)), 4
            )
            if valid
            else None,
            "ece_calibrated": round(
                ece(probs[valid], np.array([correct[i] for i in valid], dtype=float)), 4
            )
            if valid
            else None,
            "per_digits": {},
        }
        for digits in (1, 2):
            mask = [digits_of(item.get("text")) == digits for item in items]
            if not any(mask):
                continue
            subset = [item for item, keep in zip(items, mask) if keep]
            report["per_digits"][str(digits)] = {
                "count": len(subset),
                "raw_admitted": int(
                    sum(a and p for a, p, keep in zip(admitted_raw, is_positive, mask) if keep)
                ),
                "cal_admitted": int(
                    sum(a and p for a, p, keep in zip(admitted_cal, is_positive, mask) if keep)
                ),
                "cal_precision": round(
                    sum(
                        c
                        for c, a, p, keep in zip(correct, admitted_cal, is_positive, mask)
                        if keep and a and p
                    )
                    / max(
                        1,
                        sum(a and p for a, p, keep in zip(admitted_cal, is_positive, mask) if keep),
                    ),
                    4,
                ),
            }
        results[dataset] = report
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument(
        "--anchors", action="append", required=True, help="dataset=path/to/anchors.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roi-mode", default="native")
    parser.add_argument("--tau-raw", type=float, default=0.85)
    parser.add_argument("--tau-cal", type=float, default=0.90)
    args = parser.parse_args()

    prediction_sha = hashlib.sha256(args.raw.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in args.raw.read_text().splitlines() if line.strip()]
    calibration = ScoreCalibration.load()
    truth = read_anchors(args.anchors)
    results = evaluate_rows(
        rows,
        truth,
        calibration,
        roi_mode=args.roi_mode,
        tau_raw=args.tau_raw,
        tau_cal=args.tau_cal,
    )
    payload = {
        "raw_sha256": prediction_sha,
        "roi_mode": args.roi_mode,
        "tau_raw": args.tau_raw,
        "tau_calibrated": args.tau_cal,
        "calibration": {
            "kind": calibration.kind,
            "model_id": calibration.model_id,
            "revision": calibration.revision,
        },
        "datasets": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    for dataset, report in results.items():
        print(
            f"{dataset}: raw coverage={report['raw']['coverage']} precision={report['raw']['precision']} "
            f"neg={report['raw']['negative_admission']} | cal coverage={report['calibrated']['coverage']} "
            f"precision={report['calibrated']['precision']} neg={report['calibrated']['negative_admission']} "
            f"brier={report['brier_calibrated']} ece={report['ece_calibrated']}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
