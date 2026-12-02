#!/usr/bin/env python
"""Freeze a reproducible 20% (minimum 60 segments) blind double-rating list.

Each (pair_id, slot) is one segment-rating item, even when segment IDs match
across arms. No verdicts or blinding keys are read. This produces a contact-sheet
manifest, NOT images; paths follow build_l2_blind_audit.py's paired renderer.
Missing images are explicitly counted. The source plan and output plan have
SHA256 fingerprints over their exact file bytes (including the final newline).

Both verdict slots start null. After independent human rating, score with
score_blind_audit.py --verdicts filled.json --rater2 filled.json --blinding-key
<key.json> --arm-a <name> --arm-b <name> --out <report.json>. Separate rater
copies are also supported; fill the corresponding rater_N_verdict slot in each.
Always use a fresh --out directory to preserve previous plans and human work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

SEED = 20261202
FRACTION = 0.20
MIN_SEGMENTS = 60
DEFAULT_PLAN = (
    Path(__file__).resolve().parents[1] / "var/eval-blind/paired-test10/paired-sample-plan.json"
)
VERDICTS = ("clean", "identity_switch", "track_lost", "double_bbox")


def select_double_rate_segments(
    paired_plan: list[dict[str, Any]], *, seed: int = SEED
) -> list[dict[str, str]]:
    """Uniform sampling without replacement, invariant to source row ordering."""
    if not isinstance(paired_plan, list):
        raise ValueError("Paired plan must be a JSON list")
    candidates = []
    seen = set()
    for pair in paired_plan:
        pair_id = str(pair["pair_id"])
        if not pair_id or Path(pair_id).name != pair_id or pair_id in (".", ".."):
            raise ValueError(f"Invalid pair_id: {pair_id!r}")
        for slot in ("slot_1", "slot_2"):
            key = (pair_id, slot)
            if key in seen:
                raise ValueError(f"Duplicate pair/slot: {key}")
            seen.add(key)
            candidates.append(
                {"pair_id": pair_id, "slot": slot, "segment_id": str(pair[slot]["segment_id"])}
            )
    if len(candidates) < MIN_SEGMENTS:
        raise ValueError(f"Need at least {MIN_SEGMENTS} segments; found {len(candidates)}")
    candidates.sort(key=lambda r: (r["pair_id"], r["slot"]))
    n = max(MIN_SEGMENTS, math.ceil(len(candidates) * FRACTION))
    selected = random.Random(seed).sample(candidates, n)
    return sorted(selected, key=lambda r: (r["pair_id"], r["slot"]))


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )


def build_double_rate_sheet(
    source_plan: Path,
    output_dir: Path,
    *,
    seed: int = SEED,
    sheets_dir: Path | None = None,
) -> dict[str, Any]:
    """Write a new immutable plan, its checksum, sheet list, and blank template."""
    source_plan = source_plan.resolve()
    source_bytes = source_plan.read_bytes()
    paired_plan = json.loads(source_bytes)
    selected = select_double_rate_segments(paired_plan, seed=seed)
    sheets_dir = (sheets_dir or source_plan.parent).resolve()
    rows = []
    for row in selected:
        sheet = sheets_dir / f"{row['pair_id']}_slot{row['slot'][-1]}.jpg"
        rows.append({**row, "contact_sheet": str(sheet), "contact_sheet_exists": sheet.is_file()})
    plan = {
        "schema": "double-rate-plan-v1",
        "source_plan": {
            "path": str(source_plan),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
        },
        "sampling": {
            "unit": "blind_pair_slot",
            "seed": seed,
            "fraction": FRACTION,
            "minimum_segments": MIN_SEGMENTS,
            "population_segments": 2 * len(paired_plan),
            "selected_segments": len(rows),
            "actual_fraction": len(rows) / (2 * len(paired_plan)),
        },
        "missing_contact_sheets": sum(not r["contact_sheet_exists"] for r in rows),
        "rows": rows,
    }
    plan_bytes = _json_bytes(plan)
    digest = hashlib.sha256(plan_bytes).hexdigest()
    template = {
        "schema": "double-rate-verdicts-v1",
        "plan_sha256": digest,
        "allowed_verdicts": VERDICTS,
        "raters": {"rater_1": None, "rater_2": None},
        "rows": [{**r, "rater_1_verdict": None, "rater_2_verdict": None} for r in selected],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "double-rate-plan.json").write_bytes(plan_bytes)
    (output_dir / "double-rate-plan.sha256").write_text(
        f"{digest}  double-rate-plan.json\n", encoding="utf-8"
    )
    (output_dir / "verdicts-template.json").write_bytes(_json_bytes(template))
    with (output_dir / "contact-sheets.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "segments": len(rows),
        "plan_sha256": digest,
        "missing_contact_sheets": plan["missing_contact_sheets"],
        "output_dir": str(output_dir.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", "--paired-plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--sheets-dir", type=Path, default=None, help="Existing paired image directory"
    )
    args = parser.parse_args()
    try:
        result = build_double_rate_sheet(
            args.plan, args.out, seed=args.seed, sheets_dir=args.sheets_dir
        )
    except (ValueError, KeyError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
