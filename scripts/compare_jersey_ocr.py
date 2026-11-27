"""Blind, identical-input OCR predictions and exclusive-device warm timing.

Manifests contain machine geometry and image fingerprints only. Labels must be
scored separately after the output files and this implementation are frozen.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

from app.features.jersey_number import (
    JerseyNumberExtractor,
    PARSeqJerseyExtractor,
    _aggregate_track_predictions,
)
from app.features.svtr_jersey import SVTRv2JerseyExtractor


def install_guard():
    blocked = []

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        name = str(args[0]).lower()
        forbidden = (
            "annotations.csv",
            "/target/",
            "target_scope_review",
            "truth",
            "validation-subset.jsonl",
            "new-synthetic-records.json",
            "anchor-results.json",
            "evaluation-inputs",
            "repository-review",
        )
        if any(token in name for token in forbidden):
            blocked.append(name)
            raise PermissionError(f"Forbidden label input: {name}")

    sys.addaudithook(guard)
    return blocked


def make_extractor(backend, root, device, batch_size):
    if backend == "easyocr":
        import easyocr

        return JerseyNumberExtractor(
            reader=easyocr.Reader(
                ["en"],
                gpu=device if device != "cpu" else False,
                download_enabled=False,
                verbose=False,
            )
        )
    if backend == "parseq":
        return PARSeqJerseyExtractor(
            weights_path=root / "parseq_basketball_digits.pt",
            device=device,
            batch_size=batch_size,
            use_fp16=device.startswith("cuda"),
        )
    return SVTRv2JerseyExtractor(
        weights_path=root / "basketball_jersey_number.ckpt",
        device=device,
        batch_size=batch_size,
        roi_mode="native_box" if backend == "svtr_native" else "torso",
    )


def predict(extractor, images, rows, batch_size):
    boxes = [r.get("bbox") for r in rows]
    heights = [r.get("frame_height") for r in rows]
    if hasattr(extractor, "extract_batch"):
        return extractor.extract_batch(
            images, batch_size=batch_size, bboxes=boxes, frame_heights=heights
        )
    return [
        extractor.extract(im, bbox_xyxy=box, frame_height=height)
        for im, box, height in zip(images, boxes, heights, strict=True)
    ]


def read_image(row):
    path = Path(row["path"])
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"Image fingerprint mismatch: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable input: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_predictions(out, backend, rows, predictions, extractor):
    groups = defaultdict(list)
    with (out / f"{backend}-frames.jsonl").open("x") as stream:
        for row, prediction in zip(rows, predictions, strict=True):
            stream.write(json.dumps({"id": row["id"], **asdict(prediction)}) + "\n")
            for group in row.get("groups", []):
                groups[group].append((row, prediction))
    tracks = {}
    for group, values in groups.items():
        values.sort(key=lambda value: (value[0].get("frame_idx", 0), value[0]["id"]))
        summary = _aggregate_track_predictions(
            [p for _, p in values],
            min_support_frames=extractor.min_support_frames,
            min_track_confidence=extractor.min_track_confidence,
            min_vote_margin=extractor.min_vote_margin,
        )
        tracks[group] = {"frames": len(values), **asdict(summary)}
    (out / f"{backend}-tracks.json").write_text(json.dumps(tracks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("easyocr", "parseq", "svtr", "svtr_native"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    blocked = install_guard()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        images = list(pool.map(read_image, rows))
    sync = torch.cuda.synchronize if args.device.startswith("cuda") else lambda: None
    backends = ("easyocr", "parseq", "svtr", "svtr_native")
    if args.timing:
        extractors = {
            b: make_extractor(b, args.weights, args.device, args.batch_size) for b in backends
        }
        for b, ext in extractors.items():
            predict(ext, images[:32], rows[:32], args.batch_size)
        records = []
        for repeat in range(5):
            order = backends[repeat % 4 :] + backends[: repeat % 4]
            for backend in order:
                sync()
                start = time.perf_counter()
                predictions = predict(extractors[backend], images, rows, args.batch_size)
                sync()
                record = dict(
                    backend=backend,
                    repeat=repeat,
                    seconds=time.perf_counter() - start,
                    accepted=sum(p.number is not None for p in predictions),
                )
                records.append(record)
                print(json.dumps(record), flush=True)
        result = {
            "samples": len(rows),
            "batch_size": args.batch_size,
            "records": records,
            "median_seconds": {
                b: statistics.median(r["seconds"] for r in records if r["backend"] == b)
                for b in backends
            },
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu",
            "scope": "Warm OCR including quality/HUD/crop/preprocess/decode; no disk/model load; sequential exclusive calls",
            "blocked_reads": blocked,
        }
        (args.out / "timing.json").write_text(json.dumps(result, indent=2))
    else:
        if not args.backend:
            parser.error("backend required without timing")
        ext = make_extractor(args.backend, args.weights, args.device, args.batch_size)
        predict(ext, images[:16], rows[:16], args.batch_size)
        sync()
        start = time.perf_counter()
        predictions = predict(ext, images, rows, args.batch_size)
        sync()
        elapsed = time.perf_counter() - start
        write_predictions(args.out, args.backend, rows, predictions, ext)
        receipt = dict(
            backend=args.backend,
            samples=len(rows),
            elapsed_s=elapsed,
            batch_size=args.batch_size,
            blocked_reads=blocked,
            frame_threshold=ext.min_ocr_confidence,
            track_threshold=ext.min_track_confidence,
        )
        (args.out / f"{args.backend}-receipt.json").write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
