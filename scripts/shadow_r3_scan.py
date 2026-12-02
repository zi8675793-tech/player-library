"""Shadow scan for the R3 "oscillating track" admission rule (read-only).

For a sampled set of clips, decode each video once, OCR every sampled jersey crop with
PARSeq, and report for each raw track whether two different strong numbers alternate
(A->B->A or B->A->B) often enough to make the whole track non-admissible.

Never writes gallery state, never reads labels.

Usage:
    python scripts/shadow_r3_scan.py --clips 60,111,77 --tracks-root /data/.../track \
        --out-dir var/track-crop-fault-chain/run-.../r3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.appearance import ViTAppearanceExtractor
from app.features.jersey_number import PARSeqJerseyExtractor, assess_image_quality

_GLYPH_CONFUSABLE = {
    frozenset({1, 7}),
    frozenset({2, 7}),
    frozenset({3, 8}),
    frozenset({6, 8}),
    frozenset({5, 6}),
    frozenset({0, 8}),
    frozenset({1, 4}),
    frozenset({5, 9}),
}


def sample_frames(
    start: int,
    end: int,
    row_frames: set[int],
    *,
    max_samples: int = 41,
    min_step: int = 12,
) -> list[int]:
    """Evenly spaced frames from an existing row list (never invents a frame)."""
    span = end - start
    if span <= 0:
        return [start] if start in row_frames else []
    step = max(min_step, math.ceil(span / (max_samples - 1)))
    wanted = {start, end}
    wanted.update(range(start, end + 1, step))
    return sorted(f for f in wanted if f in row_frames)


def r3_verdict(
    reads: list[dict[str, Any]],
    *,
    conf_min: float = 0.80,
    min_occurrences: int = 2,
    min_transitions: int = 2,
) -> dict[str, Any]:
    """Apply the R3 oscillating-number rule to one track's ordered OCR reads."""
    strong = [
        r
        for r in reads
        if r.get("number") is not None and float(r.get("confidence") or 0.0) >= conf_min
    ]
    by_number: dict[int, list[int]] = defaultdict(list)
    for r in strong:
        by_number[int(r["number"])].append(int(r["frame"]))

    candidates: list[dict[str, Any]] = []
    numbers = sorted(n for n, frames in by_number.items() if len(frames) >= min_occurrences)
    for i, a in enumerate(numbers):
        for b in numbers[i + 1 :]:
            if a == b:
                continue
            seq = [
                (int(r["frame"]), int(r["number"])) for r in strong if int(r["number"]) in (a, b)
            ]
            seq.sort()
            transitions = sum(1 for x, y in zip(seq, seq[1:]) if x[1] != y[1])
            candidates.append(
                {
                    "pair": [a, b],
                    "a_count": len(by_number[a]),
                    "b_count": len(by_number[b]),
                    "transitions": transitions,
                    "frames": [f for f, _ in seq],
                    "numbers": [n for _, n in seq],
                }
            )

    eligible = [c for c in candidates if c["transitions"] >= min_transitions]
    best = (
        max(eligible, key=lambda c: (c["transitions"], c["a_count"] + c["b_count"]))
        if eligible
        else None
    )
    return {
        "triggered": best is not None,
        "conf_min": conf_min,
        "min_occurrences": min_occurrences,
        "min_transitions": min_transitions,
        "strong_reads": len(strong),
        "distinct_strong_numbers": len(by_number),
        "best": best,
        "candidates": candidates,
    }


def _load_tracks(path: Path) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped[int(row["track_id"])].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r["frame_idx"]))
    return grouped


def _decode_clip_crops(
    video: Path, wanted: dict[int, list[tuple[int, int, tuple[float, ...]]]]
) -> dict[tuple[int, int], np.ndarray]:
    """wanted: frame -> [(track_id, row_index, bbox)] -> crops keyed by (track, frame)."""
    crops: dict[tuple[int, int], np.ndarray] = {}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    last = max(wanted) if wanted else -1
    index = 0
    try:
        while index <= last:
            if not capture.grab():
                break
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                for track_id, _row_index, bbox in wanted[index]:
                    x1, y1, x2, y2 = bbox
                    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
                    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
                    if left < right and top < bottom:
                        crops[(track_id, index)] = frame[top:bottom, left:right].copy()
            index += 1
    finally:
        capture.release()
    return crops


def _appearance_gap(
    crops: dict[tuple[int, int], np.ndarray],
    reads: list[dict[str, Any]],
    pair: list[int],
    appearance: ViTAppearanceExtractor,
) -> dict[str, Any]:
    """Secondary diagnostic: cosine gap between the two number groups (not part of R3)."""
    groups = {pair[0]: [], pair[1]: []}
    for r in reads:
        if r["number"] in groups:
            key = (r["track_id"], r["frame"])
            crop = crops.get(key)
            if crop is None:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            if assess_image_quality(rgb) <= 0:
                continue
            groups[r["number"]].append(rgb)
    if not groups[pair[0]] or not groups[pair[1]]:
        return {"computed": False}
    flat = groups[pair[0]] + groups[pair[1]]
    embeddings = appearance.extract_batch(flat, batch_size=32)
    vectors = np.stack([np.asarray(e.vector, dtype=np.float32) for e in embeddings])
    a = vectors[: len(groups[pair[0]])]
    b = vectors[len(groups[pair[0]]) :]
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    mean_a /= np.linalg.norm(mean_a) + 1e-9
    mean_b /= np.linalg.norm(mean_b) + 1e-9
    return {
        "computed": True,
        "a_n": len(a),
        "b_n": len(b),
        "cos_mean": float(mean_a @ mean_b),
        "d_cross": float(1.0 - float(mean_a @ mean_b)),
    }


def scan_clip(
    clip: str,
    tracks_root: Path,
    extractor: PARSeqJerseyExtractor,
    appearance: ViTAppearanceExtractor,
    *,
    min_span: int,
    max_samples: int,
    min_step: int,
    batch_size: int,
) -> dict[str, Any]:
    rows_by_track = _load_tracks(tracks_root / clip / "tracks.jsonl")
    meta = json.loads((tracks_root / clip / "video_meta.json").read_text(encoding="utf-8"))
    video = Path(meta["input_path"])

    tracked: dict[int, list[int]] = {}
    for track_id, rows in rows_by_track.items():
        start, end = int(rows[0]["frame_idx"]), int(rows[-1]["frame_idx"])
        if end - start < min_span:
            continue
        tracked[track_id] = sample_frames(
            start,
            end,
            {int(r["frame_idx"]) for r in rows},
            max_samples=max_samples,
            min_step=min_step,
        )
    if not tracked:
        return {"clip": clip, "tracks": [], "skipped": "no eligible track"}

    row_at = {tid: {int(r["frame_idx"]): r for r in rows} for tid, rows in rows_by_track.items()}
    wanted: dict[int, list[tuple[int, int, tuple[float, ...]]]] = defaultdict(list)
    order: list[tuple[int, int]] = []
    for track_id, frames in tracked.items():
        for frame in frames:
            row = row_at[track_id].get(frame)
            if row is None:
                continue
            wanted[frame].append((track_id, frame, tuple(float(v) for v in row["bbox_xyxy"])))
            order.append((track_id, frame))

    crops = _decode_clip_crops(video, wanted)
    images, keys = [], []
    for key in order:
        crop = crops.get(key)
        if crop is None:
            continue
        images.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        keys.append(key)

    predictions = extractor.extract_batch(images, batch_size=batch_size) if images else []
    reads: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (track_id, frame), rgb, prediction in zip(keys, images, predictions):
        reads[track_id].append(
            {
                "track_id": int(track_id),
                "frame": int(frame),
                "number": prediction.number,
                "confidence": float(prediction.confidence),
                "quality": float(assess_image_quality(rgb)),
            }
        )
    for track_id in reads:
        reads[track_id].sort(key=lambda r: r["frame"])

    tracks_out = []
    for track_id, frames in sorted(tracked.items()):
        series = reads.get(track_id, [])
        primary = r3_verdict(series, conf_min=0.80, min_transitions=2)
        strict = r3_verdict(series, conf_min=0.85, min_transitions=3)
        loose = r3_verdict(series, conf_min=0.75, min_transitions=2)
        rows = rows_by_track[track_id]
        tracks_out.append(
            {
                "track_id": track_id,
                "start_frame": int(rows[0]["frame_idx"]),
                "end_frame": int(rows[-1]["frame_idx"]),
                "observation_count": len(rows),
                "sampled": len(series),
                "span_frames": int(rows[-1]["frame_idx"]) - int(rows[0]["frame_idx"]),
                "long_track": float(rows[-1]["timestamp_s"]) - float(rows[0]["timestamp_s"]) >= 8.0,
                "r3": primary,
                "r3_strict": {"triggered": strict["triggered"], "best": strict["best"]},
                "r3_loose": {"triggered": loose["triggered"], "best": loose["best"]},
                "glyph_confusable": bool(
                    primary["best"] and frozenset(primary["best"]["pair"]) in _GLYPH_CONFUSABLE
                ),
                "appearance": (
                    _appearance_gap(crops, series, primary["best"]["pair"], appearance)
                    if primary["triggered"]
                    else {"computed": False}
                ),
                "reads": series,
            }
        )
    return {
        "clip": clip,
        "video": str(video),
        "eligible_tracks": len(tracks_out),
        "sampled_crops": len(keys),
        "tracks": tracks_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", required=True, help="comma separated clip ids")
    ap.add_argument("--tracks-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ocr-weights", type=Path, default=Path("models/parseq_basketball_digits.pt"))
    ap.add_argument("--appearance-weights", type=Path, default=Path("models/model.pth.tar-60"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--min-span", type=int, default=60)
    ap.add_argument("--max-samples", type=int, default=41)
    ap.add_argument("--min-step", type=int, default=12)
    args = ap.parse_args()

    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    extractor = PARSeqJerseyExtractor(
        weights_path=args.ocr_weights, device=args.device, use_fp16=(args.device == "cuda")
    )
    appearance = ViTAppearanceExtractor(
        weights_path=args.appearance_weights, device=args.device, use_fp16=(args.device == "cuda")
    )
    summary = {"clips": []}
    for clip in clips:
        payload = scan_clip(
            clip,
            args.tracks_root,
            extractor,
            appearance,
            min_span=args.min_span,
            max_samples=args.max_samples,
            min_step=args.min_step,
            batch_size=args.batch_size,
        )
        (args.out_dir / f"clip-{clip}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        hit = sum(1 for t in payload.get("tracks", []) if t["r3"]["triggered"])
        summary["clips"].append(
            {
                "clip": clip,
                "eligible_tracks": payload.get("eligible_tracks", 0),
                "sampled_crops": payload.get("sampled_crops", 0),
                "r3_tracks": hit,
            }
        )
        print(
            f"clip {clip}: {payload.get('eligible_tracks', 0)} tracks, {hit} R3, {payload.get('sampled_crops', 0)} crops",
            flush=True,
        )
        (args.out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
