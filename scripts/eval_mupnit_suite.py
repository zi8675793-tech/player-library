#!/usr/bin/env python
"""Generalized MuPNIT 5-game independent evaluation CLI (prepare / score).

Supports any model/configuration directory (legacy gallery or Task 4 outputs),
reporting per-game metrics separately plus 5-game pooled aggregates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.evaluation.mupnit_suite import prepare_mupnit_suite, score_mupnit_suite  # noqa: E402


def _parse_runs(items: list[str]) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--run must be name=path, got {item!r}")
        name, raw_path = item.split("=", 1)
        runs[name.strip()] = Path(raw_path.strip())
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--clip-plan", type=Path, required=True)
    p_prep.add_argument("--run", action="append", required=True, help="name=path (repeatable)")
    p_prep.add_argument("--inputs-root", type=Path, default=None)
    p_prep.add_argument("--geometry-dir", type=Path, default=None)
    p_prep.add_argument("--acquisition-index", type=Path, default=None)
    p_prep.add_argument("--truth-receipts", type=Path, default=None)
    p_prep.add_argument("--game", action="append", default=None)
    p_prep.add_argument("--out", type=Path, required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--prepared", type=Path, required=True)
    p_score.add_argument("--freeze-sha256", required=True)
    p_score.add_argument("--vault", type=Path, required=True)
    p_score.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        digest = prepare_mupnit_suite(
            clip_plan_path=args.clip_plan,
            runs=_parse_runs(args.run),
            out_dir=args.out,
            inputs_root=args.inputs_root,
            geometry_dir=args.geometry_dir,
            acquisition_index=args.acquisition_index,
            truth_receipts_json=args.truth_receipts,
            games=tuple(args.game) if args.game else None,
        )
        print(digest, flush=True)
        return 0

    result = score_mupnit_suite(
        prepared_dir=args.prepared,
        expected_freeze_sha256=args.freeze_sha256,
        vault_dir=args.vault,
        out_dir=args.out,
    )
    compact = {
        "runs": result["runs"],
        "games": result["games"],
        "pooled_0.5_all": {
            k: v for k, v in result["pooled"].items() if k.endswith("/0.5/all_profiles")
        },
        "per_game_0.5_all": {
            f"{run}/{game}": {
                k: result["metrics"][f"{run}/{game}/0.5/all_profiles"][k]
                for k in (
                    "correct_archive_coverage",
                    "archive_precision",
                    "majority_contamination_rate",
                    "strict_mixed_profiles",
                    "fragmented_gt_identities",
                )
            }
            for run in result["runs"]
            for game in result["games"]
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
