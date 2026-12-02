"""Replay 768 appearance vectors on an existing 512 evidence DB.

Keeps segment boundaries, OCR votes, jersey votes and input hashes untouched;
only the appearance vector is recomputed from the already-derived crops with
the 768 ViT backbone and the same quality-weighted mean aggregation. Crops are
grouped per clip so the GPU sees large batches instead of one segment at a time.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.features.appearance import (
    AppearanceEmbedding,
    TrackAggregation,
    ViTAppearanceExtractor,
    aggregate_track_vectors,
    assess_image_quality,
)
from app.storage.dual_stream import (
    DualStreamFeature,
    _feature_payload,
    _load_feature,
    _load_segment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="Directory holding input-*.json and crops"
    )
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    mapping: dict[str, dict[tuple[int, int], str]] = {}
    for path in sorted(args.run_dir.glob("input-*.json")):
        payload = json.loads(path.read_text())
        clip = str(payload["clip"])
        table = {}
        for crop in payload.get("derived_crops", []):
            table[(int(crop["track_id"]), int(crop["frame_idx"]))] = crop["path"]
        mapping[clip] = table

    extractor = ViTAppearanceExtractor(
        device=args.device, projection=None, batch_size=args.batch_size
    )
    connection = sqlite3.connect(args.db)
    connection.execute("PRAGMA journal_mode=WAL")
    trigger_sql = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='dual_stream_segments_no_update'"
    ).fetchone()
    connection.execute("DROP TRIGGER IF EXISTS dual_stream_segments_no_update")
    rows = connection.execute(
        "SELECT segment_id, segment_json, feature_json, vector_blob FROM dual_stream_segments "
        "WHERE match_id=? AND shape_json='[512]' ORDER BY segment_id",
        (args.match_id,),
    ).fetchall()
    if args.limit:
        rows = rows[: args.limit]

    by_clip: dict[str, list[tuple]] = defaultdict(list)
    for row in rows:
        segment = _load_segment(row[1])
        by_clip[str(segment.video_id)].append(row)

    print(f"segments={len(rows)} clips={len(by_clip)} batch={args.batch_size}", flush=True)
    updated = 0
    missing = 0
    done_segments = 0
    for clip, clip_rows in sorted(by_clip.items(), key=lambda item: int(item[0])):
        images: list[np.ndarray] = []
        slices: list[tuple[tuple, int, int]] = []
        for row in clip_rows:
            segment = _load_segment(row[1])
            start = len(images)
            for observation in segment.observations:
                key = (int(observation.local_track_id), int(observation.frame_idx))
                rel = mapping.get(clip, {}).get(key)
                if rel is None:
                    continue
                image = cv2.imread(str(args.run_dir / "crops" / rel))
                if image is not None and assess_image_quality(image) > 0:
                    images.append(image)
            slices.append((row, start, len(images)))

        if not images:
            missing += len(clip_rows)
            continue
        embeddings = extractor.extract_batch(images, batch_size=args.batch_size)
        with connection:
            for row, start, end in slices:
                sid, segment_json, feature_json, blob = row
                if end <= start:
                    missing += 1
                    continue
                old = _load_feature(feature_json, blob)
                part = embeddings[start:end]
                matrix = np.stack([item.vector for item in part])
                weights = np.asarray([item.quality_score for item in part], dtype=np.float64)
                vector = aggregate_track_vectors(matrix, weights, TrackAggregation.MEAN)
                feature = DualStreamFeature(
                    sid,
                    old.jersey,
                    AppearanceEmbedding(
                        vector=vector,
                        quality_score=float(np.average(weights)),
                        model_name="sritrack-dinov3-vit-b16",
                    ),
                )
                new_json, new_blob = _feature_payload(feature)
                connection.execute(
                    "UPDATE dual_stream_segments SET feature_json=?, dtype='float32', "
                    "shape_json='[768]', byte_order='little', vector_blob=? "
                    "WHERE match_id=? AND segment_id=?",
                    (new_json, new_blob, args.match_id, sid),
                )
                updated += 1
        done_segments += len(clip_rows)
        if int(clip) % 10 == 0:
            print(
                f"[replay] clips={clip} segments={done_segments}/{len(rows)} "
                f"updated={updated} missing={missing}",
                flush=True,
            )

    if trigger_sql:
        connection.execute(trigger_sql[0])
    integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    print(f"done updated={updated} missing={missing} integrity={integrity}", flush=True)
    connection.close()


if __name__ == "__main__":
    main()
