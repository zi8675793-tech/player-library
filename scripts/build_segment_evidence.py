"""Materialize the L0 dual-view evidence ledger from two appearance runs.

Both databases must contain the same segments (same IDs, input hashes and time
bounds).  One supplies the 768 semantic view, the other the 512 metric view.
The script never re-extracts features and never writes to the metric database.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from app.features.segment_evidence import State
from app.features.segment_evidence_builder import build_segment_evidence
from app.storage.database import connect, transaction
from app.storage.segment_evidence import (
    FEATURE_VERSION,
    put_segment_evidence_batch,
    read_segment_evidence,
    segment_evidence_stats,
)


def _metadata(connection: sqlite3.Connection, match_id: str) -> dict[str, dict]:
    rows = connection.execute(
        "SELECT segment_id, json FROM dual_stream_segment_metadata m "
        "WHERE match_id=? AND revision=(SELECT MAX(revision) FROM dual_stream_segment_metadata q "
        "WHERE q.match_id=m.match_id AND q.segment_id=m.segment_id)",
        (match_id,),
    ).fetchall()
    out = {}
    for segment_id, payload in rows:
        data = json.loads(payload)
        out[segment_id] = data
    return out


def _verify(evidence, segment: dict, metric_norm: float) -> None:
    if len(evidence.appearance_768) != 768 or len(evidence.appearance_512) != 512:
        raise ValueError("evidence vector shape mismatch")
    if abs(float(np.linalg.norm(evidence.appearance_768)) - 1.0) > 1e-3:
        raise ValueError("768 view is not normalized")
    if abs(metric_norm - 1.0) > 1e-3:
        raise ValueError("512 view is not normalized")
    if not np.isclose(evidence.t0, segment["start_time_s"]) or not np.isclose(
        evidence.t1, segment["end_time_s"]
    ):
        raise ValueError("evidence time bounds differ from the segment")


def build(args: argparse.Namespace) -> dict:
    db_path = Path(args.db)
    metric_path = Path(args.metric_db)
    connection = connect(db_path)
    try:
        connection.execute("ATTACH DATABASE ? AS metric", (str(metric_path),))
        match = connection.execute(
            "SELECT match_id,revision FROM matches WHERE match_id=?", (args.match_id,)
        ).fetchone()
        if match is None:
            raise SystemExit(f"match not found: {args.match_id}")
        match_id, match_revision = match
        revision = args.revision or max(1, int(match_revision))
        metadata = _metadata(connection, match_id)

        rows = connection.execute(
            "SELECT s.segment_id,s.input_hash,s.segment_json,s.feature_json,s.shape_json,s.vector_blob,"
            "m.input_hash,m.shape_json,m.vector_blob "
            "FROM dual_stream_segments s JOIN metric.dual_stream_segments m "
            "ON m.segment_id=s.segment_id AND m.match_id=s.match_id "
            "WHERE s.match_id=? ORDER BY s.segment_id",
            (match_id,),
        )
        packets = []
        counts = Counter()
        for row in rows:
            (
                segment_id,
                input_hash,
                segment_json,
                feature_json,
                shape_768,
                blob_768,
                metric_hash,
                shape_512,
                blob_512,
            ) = row
            if shape_768 != "[768]" or shape_512 != "[512]":
                raise SystemExit(f"unexpected views for {segment_id}: {shape_768}/{shape_512}")
            if input_hash != metric_hash:
                raise SystemExit(f"input hash differs for {segment_id}: {input_hash}/{metric_hash}")
            segment = json.loads(segment_json)
            vector_768 = np.frombuffer(blob_768, dtype="<f4").astype(np.float32, copy=True)
            vector_512 = np.frombuffer(blob_512, dtype="<f4").astype(np.float32, copy=True)
            evidence = build_segment_evidence(
                segment,
                feature_json,
                vector_768,
                vector_512,
                metadata=metadata.get(segment_id),
                feature_version=FEATURE_VERSION,
            )
            _verify(evidence, segment, float(np.linalg.norm(vector_512.astype(np.float64))))
            packets.append(evidence)
            counts["segments"] += 1
            counts["with_jersey"] += int(evidence.jersey_number is not None)
            counts["with_role"] += int(bool(evidence.role))
            counts["with_team"] += int(bool(evidence.team))
            if args.limit and counts["segments"] >= args.limit:
                break

        with transaction(connection):
            inserted = put_segment_evidence_batch(connection, match_id, packets, revision=revision)

        stats = segment_evidence_stats(connection, match_id, revision=revision)
        stored = read_segment_evidence(connection, match_id, revision=revision)
        if len(stored) != stats.segments:
            raise SystemExit("read-back count differs from stored count")
        summary = {
            "match_id": match_id,
            "revision": revision,
            "feature_version": FEATURE_VERSION,
            "built": len(packets),
            "inserted": inserted,
            "existing": len(packets) - inserted,
            "stored": stats.as_dict(),
            "counts": dict(counts),
            "roles": dict(
                Counter(
                    (label.label, label.state.value) for packet in packets for label in packet.role
                )
            ),
            "quality_mean": round(float(np.mean([packet.quality for packet in packets])), 4)
            if packets
            else None,
            "jersey_numbers": dict(
                Counter(
                    packet.jersey_number for packet in packets if packet.jersey_number is not None
                )
            ),
            "unconfirmed_on_court": sum(
                packet.on_court.state is State.UNKNOWN for packet in packets
            ),
            "db_bytes": db_path.stat().st_size,
        }
        return summary
    finally:
        connection.close()


def verify_only(args: argparse.Namespace) -> dict:
    connection = connect(Path(args.db))
    try:
        stats = segment_evidence_stats(connection, args.match_id, revision=args.revision)
        stored = read_segment_evidence(connection, args.match_id, revision=args.revision)
        segments = {
            row[0]: json.loads(row[1])
            for row in connection.execute(
                "SELECT segment_id,segment_json FROM dual_stream_segments WHERE match_id=?",
                (args.match_id,),
            )
        }
        mismatches = []
        for segment_id, evidence in stored.items():
            segment = segments.get(segment_id)
            if segment is None:
                mismatches.append(f"missing segment {segment_id}")
                continue
            try:
                _verify(evidence, segment, float(np.linalg.norm(evidence.appearance_512)))
            except ValueError as exc:
                mismatches.append(f"{segment_id}: {exc}")
                if len(mismatches) >= 10:
                    break
        return {
            "match_id": args.match_id,
            "stored": stats.as_dict(),
            "segments_in_db": len(segments),
            "mismatches": mismatches,
        }
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="database with the 768 view")
    parser.add_argument("--metric-db", help="database with the 512 view")
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--revision", type=int, help="evidence revision (default: match revision)")
    parser.add_argument("--limit", type=int, help="build only the first N segments")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--summary", help="write the JSON summary here")
    args = parser.parse_args(argv)
    if not args.verify_only and not args.metric_db:
        parser.error("--metric-db is required unless --verify-only is used")
    summary = verify_only(args) if args.verify_only else build(args)
    text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text + "\n", encoding="utf-8")
    return 0 if not summary.get("mismatches") else 1


if __name__ == "__main__":
    sys.exit(main())
