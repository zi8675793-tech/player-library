"""Measure machine assignment coverage against every original observation, without labels.

This reports ingestion/assignment quantities, not identity correctness or player recall.
Video durations are sums of supplied clips; replay/overlapping clips are not deduplicated.
"""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from app.evaluation.golden_freeze import blind_inputs, contained, read_json, sha, write_json


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _box(value):
    box = tuple(float(v) for v in value)
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Invalid observation box")
    return box


def _frame(value, frame_count):
    if type(value) is not int or not 0 <= value < frame_count:
        raise ValueError(f"Observation frame outside clip: {value}")
    return value


def _measure_clip(raw_path, meta, machine_rows):
    fps, frames = float(meta["fps"]), meta["frame_count"]
    if not math.isfinite(fps) or fps <= 0 or type(frames) is not int or frames <= 0:
        raise ValueError("Invalid fps or frame_count")
    raw_boxes, geometry = {}, defaultdict(set)
    raw_lines = 0
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            raw_lines += 1
            row = json.loads(line)
            frame = _frame(row["frame_idx"], frames)
            track, box = str(row["track_id"]), _box(row["bbox_xyxy"])
            key = frame, track
            if key in raw_boxes and raw_boxes[key] != box:
                raise ValueError(f"Conflicting boxes for one original observation: {key}")
            raw_boxes[key] = box
            geometry[frame, box].add(track)

    ingested, assigned, mapped_counts = set(), defaultdict(set), Counter()
    counts = Counter()
    examples = []
    for segment, player in machine_rows:
        counts["segments"] += 1
        counts["assigned_segments"] += player is not None
        for obs in segment["observations"]:
            counts["machine_observation_records"] += 1
            frame = _frame(obs["frame_idx"], frames)
            declared = str(obs["local_track_id"])
            ids = geometry.get((frame, _box(obs["bbox_xyxy"])), set())
            if declared in ids:
                track = declared
            elif len(ids) == 1:
                track = next(iter(ids))
                counts["reparented_observation_records"] += 1
            else:
                reason = "ambiguous_geometry_records" if ids else "missing_geometry_records"
                counts[reason] += 1
                if len(examples) < 10:
                    examples.append(
                        {"frame_idx": frame, "declared_track": declared, "reason": reason}
                    )
                continue
            key = frame, track
            mapped_counts[key] += 1
            ingested.add(key)
            if player is not None:
                counts["assigned_observation_records"] += 1
                assigned[key].add(player)

    covered_frames = {frame for frame, _ in assigned}
    raw_frames = {frame for frame, _ in raw_boxes}
    return {
        "fps": fps,
        "video_frames": frames,
        "video_seconds": frames / fps,
        "raw_observation_records": raw_lines,
        "raw_unique_observations": len(raw_boxes),
        "raw_duplicate_records": raw_lines - len(raw_boxes),
        "raw_person_seconds": len(raw_boxes) / fps,
        "raw_timeline_frames": len(raw_frames),
        "ingested_raw_unique_observations": len(ingested),
        "omitted_raw_unique_observations": len(raw_boxes) - len(ingested),
        "ingestion_coverage": ratio(len(ingested), len(raw_boxes)),
        "assigned_raw_unique_observations": len(assigned),
        "assigned_raw_person_seconds": len(assigned) / fps,
        "assignment_coverage": ratio(len(assigned), len(raw_boxes)),
        "assigned_timeline_frames": len(covered_frames),
        "assigned_timeline_seconds": len(covered_frames) / fps,
        "assigned_timeline_coverage": len(covered_frames) / frames,
        "machine_observation_records": counts["machine_observation_records"],
        "assigned_observation_records": counts["assigned_observation_records"],
        "duplicate_mapped_observation_records": sum(v - 1 for v in mapped_counts.values()),
        "reparented_observation_records": counts["reparented_observation_records"],
        "ambiguous_geometry_records": counts["ambiguous_geometry_records"],
        "missing_geometry_records": counts["missing_geometry_records"],
        "conflicting_profile_raw_observations": sum(len(v) > 1 for v in assigned.values()),
        "segments": counts["segments"],
        "assigned_segments": counts["assigned_segments"],
        "unresolved_geometry_examples": examples,
    }


def report_gallery_coverage(
    database: Path,
    expected_database_sha256: str,
    match_id: str,
    track_root: Path,
    *,
    clips: Sequence[str] = (),
):
    """Resolve stitched observations by exact source geometry, counting each raw row once."""
    with blind_inputs():
        if sha(database) != expected_database_sha256:
            raise ValueError("Frozen database fingerprint mismatch")
        source_hashes, by_clip = {}, {}
        uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            revision_row = conn.execute(
                "SELECT revision FROM matches WHERE match_id=?", (match_id,)
            ).fetchone()
            if revision_row is None:
                raise ValueError(f"Match absent from database: {match_id}")
            revision = revision_row[0]
            # Keep only the segment catalogue in memory; process one clip's geometry at a time.
            segment_ids = defaultdict(list)
            for sid, clip in conn.execute(
                "SELECT segment_id,json_extract(segment_json,'$.video_id') "
                "FROM dual_stream_segments WHERE match_id=? AND created_revision<=?",
                (match_id, revision),
            ):
                segment_ids[str(clip)].append(sid)
            scope = sorted(set(clips or segment_ids))
            if not scope:
                raise ValueError("No clips in measurement scope")
            for clip in scope:
                meta_path = contained(track_root, f"{clip}/video_meta.json")
                raw_path = contained(track_root, f"{clip}/tracks.jsonl")
                for path in (meta_path, raw_path):
                    source_hashes[str(path)] = sha(path)

                def machine_rows():
                    for sid in segment_ids[clip]:
                        raw_segment = conn.execute(
                            "SELECT segment_json FROM dual_stream_segments "
                            "WHERE match_id=? AND segment_id=?",
                            (match_id, sid),
                        ).fetchone()[0]
                        decision_row = conn.execute(
                            "SELECT json FROM dual_stream_decisions "
                            "WHERE match_id=? AND segment_id=? AND revision<=? "
                            "ORDER BY revision DESC LIMIT 1",
                            (match_id, sid, revision),
                        ).fetchone()
                        if decision_row is None:
                            raise ValueError(f"Missing machine decision: {sid}")
                        decision = json.loads(decision_row[0])
                        player = decision["target_player_id"]
                        if decision["outcome"] == "created_new_identity":
                            player = decision["evidence"]["new_player_id"]
                        yield json.loads(raw_segment), player

                by_clip[clip] = _measure_clip(raw_path, read_json(meta_path), machine_rows())
        for filename, expected in source_hashes.items():
            if sha(filename) != expected:
                raise ValueError(f"Source changed during measurement: {filename}")
        if sha(database) != expected_database_sha256:
            raise ValueError("Database changed during measurement")

    sum_keys = (
        "video_frames",
        "video_seconds",
        "raw_observation_records",
        "raw_unique_observations",
        "raw_duplicate_records",
        "raw_person_seconds",
        "raw_timeline_frames",
        "ingested_raw_unique_observations",
        "omitted_raw_unique_observations",
        "assigned_raw_unique_observations",
        "assigned_raw_person_seconds",
        "assigned_timeline_frames",
        "assigned_timeline_seconds",
        "machine_observation_records",
        "assigned_observation_records",
        "duplicate_mapped_observation_records",
        "reparented_observation_records",
        "ambiguous_geometry_records",
        "missing_geometry_records",
        "conflicting_profile_raw_observations",
        "segments",
        "assigned_segments",
    )
    total = {key: sum(row[key] for row in by_clip.values()) for key in sum_keys}
    total["assignment_coverage"] = ratio(
        total["assigned_raw_unique_observations"], total["raw_unique_observations"]
    )
    total["duration_weighted_assignment_coverage"] = ratio(
        total["assigned_raw_person_seconds"], total["raw_person_seconds"]
    )
    total["ingestion_coverage"] = ratio(
        total["ingested_raw_unique_observations"], total["raw_unique_observations"]
    )
    total["assigned_timeline_coverage"] = ratio(
        total["assigned_timeline_seconds"], total["video_seconds"]
    )
    return {
        "schema": "machine-gallery-coverage-v1",
        "match_id": match_id,
        "revision": revision,
        "database_sha256": expected_database_sha256,
        "source_hashes": source_hashes,
        "clips": len(by_clip),
        "totals": total,
        "per_clip": by_clip,
        "truth_scored": False,
        "limitations": [
            "The denominator contains all original machine person detections, including referees, "
            "bench people, short tracks and tracker errors. It is not a true-player denominator.",
            "Assignment and timeline coverage do not measure correct identity or true recall.",
            "Durations sum supplied clips without removing replay or overlapping source time.",
            "Missing or ambiguous exact geometry is excluded from assigned coverage and reported.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--expected-database-sha256", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--track-root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", default=())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = report_gallery_coverage(
        args.database,
        args.expected_database_sha256,
        args.match_id,
        args.track_root,
        clips=args.clips,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
