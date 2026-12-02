"""Collect un-gated EBQwen answers on labelled OCR crops for score calibration.

Reads labelled calibration sets (E-BARD torso crops and synthetic renders), never
benchmark annotations. Each image is answered twice: as-is and through the
production ``prepare_jersey_torso_roi`` pipeline, so the ROI stage's effect on
the label/score relation can be measured separately from the model.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from app.features.jersey_number import prepare_jersey_torso_roi
from app.features.models.ebqwen import EBQwenBF16, ebqwen_model_record


def _load_rows(labels_path: Path, dataset: str) -> list[dict]:
    if labels_path.suffix == ".jsonl":
        rows = [json.loads(line) for line in labels_path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(labels_path.read_text())
    loaded = []
    for row in rows:
        truth = row.get("label", row.get("truth"))
        text = "" if truth is None else str(truth).strip()
        has_truth = text.lower() not in ("", "nan")
        loaded.append(
            {
                "dataset": dataset,
                "id": row["image_path"],
                "truth": text if has_truth else "",
                "has_truth": has_truth,
                "sha256": row.get("image_sha256"),
            }
        )
    return loaded


def _parse_bbox(value) -> list[float]:
    if isinstance(value, str):
        value = json.loads(value)
    return [float(item) for item in value]


def _load_video_anchors(labels_path: Path, dataset: str, video_root: Path) -> list[dict]:
    rows = json.loads(labels_path.read_text())
    loaded = []
    for row in rows:
        filename = row.get("filename")
        frame_idx, bbox = row.get("frame_idx"), row.get("bbox_xyxy")
        if not filename or frame_idx is None or bbox is None:
            continue
        sample = row.get("sample_id") or f"{Path(filename).stem}-{frame_idx}"
        loaded.append(
            {
                "dataset": dataset,
                "id": f"{dataset}/{sample}",
                "video": str(video_root / Path(filename).name),
                "frame_idx": int(frame_idx),
                "bbox_xyxy": _parse_bbox(bbox),
            }
        )
    return loaded


def _read_video_crop(row: dict) -> "cv2.Mat | None":
    capture = cv2.VideoCapture(row["video"])
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame_idx"])
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return None
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = row["bbox_xyxy"]
    left = max(0, min(width - 1, int(round(x1))))
    top = max(0, min(height - 1, int(round(y1))))
    right = max(left + 1, min(width, int(round(x2))))
    bottom = max(top + 1, min(height, int(round(y2))))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def _read(path: Path, expected: str | None) -> "cv2.Mat | None":
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Image fingerprint mismatch: {path}")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, action="append", default=[])
    parser.add_argument("--video-anchors", type=Path, action="append", default=[])
    parser.add_argument("--video-root", type=Path, action="append", default=[])
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit-per-dataset", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    rows = []
    for labels_path in args.labels:
        dataset = labels_path.stem.replace("independent-validation__", "")
        loaded = _load_rows(labels_path, dataset)
        if args.limit_per_dataset:
            loaded = loaded[: args.limit_per_dataset]
        rows.extend(loaded)
    if args.video_anchors:
        roots = args.video_root or []
        if len(roots) == 1:
            roots = roots * len(args.video_anchors)
        if len(roots) != len(args.video_anchors):
            raise ValueError("--video-root must be given once or once per --video-anchors")
        for anchors_path, video_root in zip(args.video_anchors, roots, strict=True):
            dataset = args.dataset_name or anchors_path.stem.split("__")[1].removesuffix("-score")
            loaded = _load_video_anchors(anchors_path, dataset, video_root)
            if args.limit_per_dataset:
                loaded = loaded[: args.limit_per_dataset]
            rows.extend(loaded)
    if not rows:
        raise ValueError("No labelled images or video anchors were given")
    print(f"rows: {len(rows)}", flush=True)

    record = ebqwen_model_record(args.weights_dir)
    print(f"model: {record['id']}@{record['revision'][:12]}", flush=True)
    backend = EBQwenBF16(args.weights_dir, args.device)

    from PIL import Image

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("status") == "ok":
                    done.add((item["id"], item["roi_mode"]))
    print(f"already done: {len(done)}", flush=True)

    pending = []
    for row in rows:
        for roi_mode in ("native", "torso"):
            if (row["id"], roi_mode) not in done:
                pending.append((row, roi_mode))

    decoded: dict[str, cv2.Mat | None] = {}
    with out.open("a") as stream:
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start : start + args.batch_size]
            images, kept = [], []
            for row, roi_mode in chunk:
                if "video" in row:
                    image = _read_video_crop(row)
                else:
                    if row["id"] not in decoded:
                        decoded[row["id"]] = _read(Path(row["id"]), row["sha256"])
                    image = decoded[row["id"]]
                if image is None:
                    stream.write(
                        json.dumps({**row, "roi_mode": roi_mode, "status": "unreadable"}) + "\n"
                    )
                    continue
                roi = image if roi_mode == "native" else prepare_jersey_torso_roi(image)
                if roi is None:
                    stream.write(
                        json.dumps({**row, "roi_mode": roi_mode, "status": "roi_rejected"}) + "\n"
                    )
                    continue
                images.append(Image.fromarray(roi))
                kept.append((row, roi_mode, roi.shape[:2]))
            if not images:
                stream.flush()
                continue
            answers = backend.predict(images)
            for (row, roi_mode, shape), (text, score) in zip(kept, answers, strict=True):
                record_row = {
                    **row,
                    "roi_mode": roi_mode,
                    "roi_height": int(shape[0]),
                    "roi_width": int(shape[1]),
                    "text": text,
                    "score": float(score),
                    "status": "ok",
                }
                stream.write(json.dumps(record_row) + "\n")
            stream.flush()
            print(
                f"progress {min(start + args.batch_size, len(pending))}/{len(pending)}", flush=True
            )


if __name__ == "__main__":
    sys.exit(main())
