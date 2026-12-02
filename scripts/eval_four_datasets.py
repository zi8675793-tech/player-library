#!/usr/bin/env python
"""Aggregate all four datasets + two-stage L2 gate + blind audit into one report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.evaluation.four_dataset_suite import (  # noqa: E402
    _load_json,
    build_four_dataset_report,
    render_markdown_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default="Player-Library Four-Dataset Evaluation Report")
    parser.add_argument("--test10-purity", type=Path, default=None)
    parser.add_argument("--test10-benchmark70", type=Path, default=None)
    parser.add_argument("--test10-blind-audit", type=Path, default=None)
    parser.add_argument("--test10-no-leak-weights", action="store_true")
    parser.add_argument("--lal-purity", type=Path, default=None)
    parser.add_argument("--lal-clips", type=int, default=None)
    parser.add_argument("--okc-purity", type=Path, default=None)
    parser.add_argument("--okc-clips", type=int, default=None)
    parser.add_argument("--mupnit-summary", type=Path, default=None)
    parser.add_argument("--mupnit-run", default="l2g")
    parser.add_argument("--l2-gate", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    report = build_four_dataset_report(
        title=args.title,
        test10_purity=_load_json(args.test10_purity),
        test10_benchmark70=_load_json(args.test10_benchmark70),
        test10_blind_audit=_load_json(args.test10_blind_audit),
        test10_no_leak_weights=args.test10_no_leak_weights,
        lal_purity=_load_json(args.lal_purity),
        lal_observed_clips=args.lal_clips,
        okc_purity=_load_json(args.okc_purity),
        okc_observed_clips=args.okc_clips,
        mupnit_summary=_load_json(args.mupnit_summary),
        mupnit_run_name=args.mupnit_run,
        l2_gate_summary=_load_json(args.l2_gate),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "four-dataset-report.json"
    md_path = args.out_dir / "four-dataset-report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready_datasets": report["ready_datasets"],
                "all_four_ready": report["all_four_ready"],
                "statuses": {k: v["status"] for k, v in report["datasets"].items()},
                "markdown": str(md_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
