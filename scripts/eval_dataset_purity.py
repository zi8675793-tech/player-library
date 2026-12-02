#!/usr/bin/env python
"""Score corpus coverage, GT-joined purity, and hard conflicts for any run.

Supports reading either ``--run-dir`` / ``--database`` (``player-library.sqlite3``)
or a plain ``--segments`` (``segments.csv``), joining against track-level human
annotations (CSV, ZIP containing ``truth/annotations.csv``, or ``labels-*.json``).

Example:
    uv run python scripts/eval_dataset_purity.py \
        --database var/lal-min-v3-acceptance/run-20261125T151453Z/gallery/player-library.sqlite3 \
        --annotations ../data_lal_min/annotations.csv \
        --extra-labels var/calibration/labels-lal-extra.json \
        --out var/eval-purity/lal-v3.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.evaluation.dataset_purity import (  # noqa: E402
    file_sha256,
    load_segments_from_csv,
    load_segments_from_sqlite,
    load_track_labels,
    score_dataset_purity,
)


def _compact_summary(report: dict[str, Any]) -> dict[str, Any]:
    seg = report["labeled_segment_level"]
    obs = report["labeled_observation_level"]
    conflicts = report.get("hard_conflicts")
    return {
        "corpus": report["corpus"],
        "labeled_segment_level": {
            k: v for k, v in seg.items() if k not in ("per_profile", "per_identity")
        },
        "labeled_observation_level": {
            k: v
            for k, v in obs.items()
            if k not in ("per_profile", "per_identity", "profile_to_gt_one_to_one")
        },
        "hard_conflicts": conflicts.get("counts") if isinstance(conflicts, dict) else None,
        "all_hard_conflicts_passed": (
            conflicts.get("all_passed") if isinstance(conflicts, dict) else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--segments", type=Path, default=None)
    parser.add_argument("--match-id", default=None)
    parser.add_argument("--revision", type=int, default=None)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--annotations", type=Path, action="append", default=[])
    parser.add_argument("--extra-labels", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.annotations and not args.extra_labels:
        parser.error("Provide at least one --annotations or --extra-labels source")

    db_path = args.database
    seg_path = args.segments
    role_team_path: Path | None = None
    machine_checks_path: Path | None = None

    if args.run_dir is not None:
        base = args.run_dir / "gallery" if (args.run_dir / "gallery").is_dir() else args.run_dir
        if db_path is None and (base / "player-library.sqlite3").is_file():
            db_path = base / "player-library.sqlite3"
        if seg_path is None and (base / "segments.csv").is_file():
            seg_path = base / "segments.csv"
        if (base / "role-team.json").is_file():
            role_team_path = base / "role-team.json"
        if (base / "machine-checks.json").is_file():
            machine_checks_path = base / "machine-checks.json"

    if db_path is None and seg_path is None:
        parser.error("Provide --run-dir, --database, or --segments")

    # Machine artifacts are verified and loaded BEFORE touching any human labels.
    hard_conflicts: dict[str, Any] | None = None
    if db_path is not None:
        if args.expected_sha256 and file_sha256(db_path) != args.expected_sha256:
            raise ValueError(f"Database SHA-256 mismatch for {db_path}")
        corpus_meta, segments, hard_conflicts = load_segments_from_sqlite(
            db_path,
            match_id=args.match_id,
            revision=args.revision,
            role_team_path=role_team_path,
            machine_checks_path=machine_checks_path,
        )
    else:
        assert seg_path is not None
        if args.expected_sha256 and file_sha256(seg_path) != args.expected_sha256:
            raise ValueError(f"Segments CSV SHA-256 mismatch for {seg_path}")
        segments = load_segments_from_csv(seg_path)
        corpus_meta = {
            "source": "segments_csv",
            "segments_csv": str(seg_path),
            "segments_sha256": file_sha256(seg_path),
        }

    labels, label_meta = load_track_labels(args.annotations, args.extra_labels)
    report = score_dataset_purity(
        segments,
        labels,
        label_meta=label_meta,
        hard_conflicts=hard_conflicts,
        corpus_meta=corpus_meta,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(_compact_summary(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
