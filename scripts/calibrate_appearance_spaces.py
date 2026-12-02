"""Label-free cosine-distance calibration across appearance feature spaces.

Positive pairs are temporally adjacent samples of the same machine track; negative
pairs are distinct tracks co-observed in the same frame with separated boxes.  No
annotation, gallery, prediction or ground-truth file is read.  Both feature spaces
are extracted from the same crops, so the comparison is paired by construction.

The script reports, per space, the negative-distance CDF at the reference
thresholds used by the production matcher/splitter.  A source space is aligned to
the reference space when its threshold is moved to the quantile that preserves the
same negative (false-merge candidate) rate.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REFERENCE_THRESHOLDS = {
    "accept_distance": 0.25,
    "high_confidence_distance": 0.18,
    "jersey_discount_raw_cap": 0.35,
    "split_cross": 0.44,
    "split_step": 0.34,
    "split_compact": 0.25,
    "split_gap": 0.32,
}


def _center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_clip_samples(root: Path, clip: str, *, max_per_track: int) -> list[dict]:
    path = root / "identity" / clip / "samples.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_track: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_track[int(row["track_id"])].append(row)
    kept: list[dict] = []
    for track_id in sorted(by_track):
        items = sorted(by_track[track_id], key=lambda r: r["frame_idx"])
        if len(items) > max_per_track:
            idx = np.linspace(0, len(items) - 1, max_per_track).round().astype(int)
            items = [items[i] for i in sorted(set(idx))]
        for row in items:
            row["clip"] = clip
            row["track"] = track_id
            kept.append(row)
    return kept


def build_pairs(
    samples: list[dict],
    *,
    max_positive_gap_frames: int,
    max_pairs_per_frame: int,
    min_negative_separation_heights: float,
    min_det_score: float,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    by_track: dict[int, list[dict]] = defaultdict(list)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in samples:
        by_track[row["track"]].append(row)
        by_frame[int(row["frame_idx"])].append(row)
    positives: list[tuple[str, str]] = []
    for track_id in sorted(by_track):
        items = sorted(by_track[track_id], key=lambda r: r["frame_idx"])
        for left, right in zip(items, items[1:], strict=False):
            if int(right["frame_idx"]) - int(left["frame_idx"]) <= max_positive_gap_frames:
                positives.append((left["sample_id"], right["sample_id"]))
    negatives: list[tuple[str, str]] = []
    for frame in sorted(by_frame):
        items = sorted(by_frame[frame], key=lambda r: r["track"])
        picked = 0
        for i, left in enumerate(items):
            if float(left.get("det_score") or 0.0) < min_det_score:
                continue
            for right in items[i + 1 :]:
                if float(right.get("det_score") or 0.0) < min_det_score:
                    continue
                if _iou(left["bbox_xyxy"], right["bbox_xyxy"]) > 0.0:
                    continue
                height = (
                    (left["bbox_xyxy"][3] - left["bbox_xyxy"][1])
                    + (right["bbox_xyxy"][3] - right["bbox_xyxy"][1])
                ) / 2.0
                (cx1, cy1), (cx2, cy2) = _center(left["bbox_xyxy"]), _center(right["bbox_xyxy"])
                if math.hypot(cx1 - cx2, cy1 - cy2) < min_negative_separation_heights * height:
                    continue
                negatives.append((left["sample_id"], right["sample_id"]))
                picked += 1
                if picked >= max_pairs_per_frame:
                    break
            if picked >= max_pairs_per_frame:
                break
    return positives, negatives


def extract_features(
    root: Path,
    samples: list[dict],
    *,
    osnet_weights: Path,
    vit_weights: Path,
    device: str,
    batch_size: int,
    use_fp16: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    import torch

    from app.features.appearance import AppearanceExtractor, ViTAppearanceExtractor
    from app.features.jersey_number import assess_image_quality, validate_rgb_image

    osnet = AppearanceExtractor(
        weights_path=osnet_weights,
        model_name="sports-osnet-x1.0-sportsmot",
        device=device,
    )
    vit = ViTAppearanceExtractor(
        weights_path=vit_weights, device=device, use_fp16=use_fp16, batch_size=batch_size
    )
    images: list[np.ndarray] = []
    ids: list[str] = []
    for row in samples:
        path = root / row["crop_path"]
        image = validate_rgb_image(np.asarray(Image.open(path).convert("RGB")))
        if assess_image_quality(image) <= 0:
            continue
        images.append(image)
        ids.append(row["sample_id"])
    osnet_vecs: list[np.ndarray] = []
    vit_vecs: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        osnet_vecs.extend(item.vector for item in osnet.extract_batch(chunk, batch_size=batch_size))
        vit_vecs.extend(item.vector for item in vit.extract_batch(chunk, batch_size=batch_size))
        if start % (batch_size * 20) == 0:
            print(f"  features {start + len(chunk)}/{len(images)}", flush=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    return (
        {sid: vec for sid, vec in zip(ids, osnet_vecs, strict=True)},
        {sid: vec for sid, vec in zip(ids, vit_vecs, strict=True)},
    )


def distances(
    pairs: list[tuple[str, str]],
    features: dict[str, np.ndarray],
    *,
    cap: int | None = None,
) -> list[float]:
    out: list[float] = []
    for left, right in pairs if cap is None else pairs[:cap]:
        a, b = features.get(left), features.get(right)
        if a is None or b is None:
            continue
        out.append(float(1.0 - np.dot(a.astype(np.float64), b.astype(np.float64))))
    return out


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p05": float(np.quantile(arr, 0.05)),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
    }


def fpr_at(values: list[float], threshold: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr <= threshold))


def threshold_at_fpr(values: list[float], fpr: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), min(max(fpr, 0.0), 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="test/ directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", default="3,6,11,20,30,37,43,50,63,68")
    parser.add_argument("--calib-clips", default="3,6,11,20,30")
    parser.add_argument("--holdout-clips", default="37,43,50,63,68")
    parser.add_argument("--osnet-weights", type=Path, required=True)
    parser.add_argument("--vit-weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--use-fp16", action="store_true")
    parser.add_argument("--max-per-track", type=int, default=8)
    parser.add_argument("--max-positive-gap-frames", type=int, default=30)
    parser.add_argument("--max-pairs-per-frame", type=int, default=8)
    parser.add_argument("--min-negative-separation-heights", type=float, default=0.8)
    parser.add_argument("--min-det-score", type=float, default=0.8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clips = [c for c in args.clips.split(",") if c]
    samples = []
    for clip in clips:
        samples.extend(load_clip_samples(args.input, clip, max_per_track=args.max_per_track))
    print(f"samples {len(samples)}", flush=True)
    positives, negatives = build_pairs(
        samples,
        max_positive_gap_frames=args.max_positive_gap_frames,
        max_pairs_per_frame=args.max_pairs_per_frame,
        min_negative_separation_heights=args.min_negative_separation_heights,
        min_det_score=args.min_det_score,
    )
    print(f"pairs positive {len(positives)} negative {len(negatives)}", flush=True)

    osnet, vit = extract_features(
        args.input,
        samples,
        osnet_weights=args.osnet_weights,
        vit_weights=args.vit_weights,
        device=args.device,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
    )

    sample_split = {
        row["sample_id"]: "calib" if row["clip"] in set(args.calib_clips.split(",")) else "holdout"
        for row in samples
    }
    records = []
    pair_records = {"positive": positives, "negative": negatives}
    for kind, pairs in pair_records.items():
        for left, right in pairs:
            a512, b512 = osnet.get(left), osnet.get(right)
            a768, b768 = vit.get(left), vit.get(right)
            if any(item is None for item in (a512, b512, a768, b768)):
                continue
            records.append(
                {
                    "kind": kind,
                    "split": sample_split[left],
                    "left": left,
                    "right": right,
                    "d512": float(1.0 - np.dot(a512.astype(np.float64), b512.astype(np.float64))),
                    "d768": float(1.0 - np.dot(a768.astype(np.float64), b768.astype(np.float64))),
                }
            )

    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    report: dict = {"reference_thresholds": REFERENCE_THRESHOLDS, "spaces": {}}
    for split in ("calib", "holdout"):
        report["spaces"][split] = {}
        for space, key in (("osnet512", "d512"), ("vit768", "d768")):
            pos = [r[key] for r in records if r["split"] == split and r["kind"] == "positive"]
            neg = [r[key] for r in records if r["split"] == split and r["kind"] == "negative"]
            entry = {
                "positive": summarize(pos),
                "negative": summarize(neg),
                "reference_fpr": {
                    name: fpr_at(neg, value) for name, value in REFERENCE_THRESHOLDS.items()
                },
            }
            report["spaces"][split][space] = entry

    # Threshold transfer: hold the OSNet negative CDF fixed, read the ViT quantile.
    transfers = {}
    calib_pos = [r["d512"] for r in records if r["split"] == "calib" and r["kind"] == "positive"]
    calib_neg = [r["d512"] for r in records if r["split"] == "calib" and r["kind"] == "negative"]
    vit_pos = [r["d768"] for r in records if r["split"] == "calib" and r["kind"] == "positive"]
    vit_neg = [r["d768"] for r in records if r["split"] == "calib" and r["kind"] == "negative"]
    for name, reference in REFERENCE_THRESHOLDS.items():
        fpr = fpr_at(calib_neg, reference)
        vit_threshold = threshold_at_fpr(vit_neg, fpr)
        transfers[name] = {
            "reference_threshold": reference,
            "reference_negative_fpr": fpr,
            "vit768_threshold": vit_threshold,
            "vit768_negative_fpr": fpr_at(vit_neg, vit_threshold)
            if vit_threshold is not None
            else None,
        }
    report["threshold_transfer"] = transfers
    report["positive_recall"] = {
        name: {
            "osnet512_at_reference": float(
                np.mean(np.asarray(calib_pos) <= item["reference_threshold"])
            )
            if calib_pos
            else None,
            "vit768_at_transferred": float(np.mean(np.asarray(vit_pos) <= item["vit768_threshold"]))
            if vit_pos and item["vit768_threshold"] is not None
            else None,
        }
        for name, item in transfers.items()
    }
    report["ratio"] = {
        "negative_p50": quantile(vit_neg, 0.5) / quantile(calib_neg, 0.5)
        if quantile(vit_neg, 0.5) and quantile(calib_neg, 0.5)
        else None,
        "negative_p99": quantile(vit_neg, 0.99) / quantile(calib_neg, 0.99)
        if quantile(vit_neg, 0.99) and quantile(calib_neg, 0.99)
        else None,
        "positive_p50": quantile(vit_pos, 0.5) / quantile(calib_pos, 0.5)
        if quantile(vit_pos, 0.5) and quantile(calib_pos, 0.5)
        else None,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["threshold_transfer"], indent=2), flush=True)
    print(json.dumps(report["ratio"], indent=2), flush=True)


if __name__ == "__main__":
    main()
