"""Write L1b sidecar labels into a new immutable L0 evidence revision.

Revision 1 stays the untouched dual-view packet.  Revision 2 is the same
vectors plus L1 role/team/on-court labels, so L2/L3 can read one ledger instead
of joining a CSV by hand.  The write is all-or-nothing and never mutates an
existing revision.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from app.features.segment_evidence import ScoredLabel, SegmentEvidence, State
from app.storage.database import connect
from app.storage.segment_evidence import put_segment_evidence_batch, read_segment_evidence


def read_posteriors(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            result[payload["segment_id"]] = payload
    return result


def _label(payload: dict[str, Any]) -> ScoredLabel:
    return ScoredLabel(
        label=str(payload["label"]),
        p=float(payload["p"]),
        state=State(payload["state"]),
        reason=str(payload.get("reason", "")),
    )


def apply_labels(
    evidence: SegmentEvidence, posterior: dict[str, Any], *, source: str
) -> SegmentEvidence:
    """Return a copy with L1 labels; vectors, jersey votes and meta are kept."""
    meta = dict(evidence.meta)
    meta["l1_label_source"] = source
    return replace(
        evidence,
        role=(_label(posterior["role"]),),
        team=(_label(posterior["team"]),),
        on_court=_label(posterior["on_court"]),
        meta=meta,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--l1b-dir", required=True)
    parser.add_argument("--base-revision", type=int, default=1)
    parser.add_argument("--revision", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    connection = connect(Path(args.db))
    try:
        base = read_segment_evidence(connection, args.match_id, revision=args.base_revision)
        if not base:
            raise SystemExit(f"no L0 evidence at revision {args.base_revision}")
        posteriors = read_posteriors(Path(args.l1b_dir) / "posteriors.jsonl")
        missing = sorted(set(base) - set(posteriors))
        if missing:
            raise SystemExit(f"{len(missing)} segments have no L1b posterior, e.g. {missing[:3]}")
        packets = [
            apply_labels(base[segment_id], posteriors[segment_id], source=str(args.l1b_dir))
            for segment_id in sorted(base)
        ]
        summary = {
            "match_id": args.match_id,
            "base_revision": args.base_revision,
            "revision": args.revision,
            "segments": len(packets),
            "dry_run": bool(args.dry_run),
        }
        if not args.dry_run:
            connection.execute("BEGIN IMMEDIATE")
            try:
                inserted = put_segment_evidence_batch(
                    connection,
                    args.match_id,
                    packets,
                    revision=args.revision,
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            summary["inserted"] = inserted
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
