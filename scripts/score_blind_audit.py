#!/usr/bin/env python
"""Score blind visual-audit verdicts with separated double_bbox, McNemar, and kappa.

Supports either:
1. Unpaired legacy ``verdicts.json`` (auto-pairs identical ``segment_id``s), OR
2. Paired blind-order verdicts + ``blinding-key.json`` + optional ``--rater2`` CSV/JSON.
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

from app.evaluation.blind_audit import score_blind_verdicts  # noqa: E402


def _load_verdict_map(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "rows" in payload:
        return {
            f"{r.get('arm', 'arm')}:{r['segment_id']}": str(r["verdict"]) for r in payload["rows"]
        }
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items()}
    raise ValueError(f"Unsupported verdict file format: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--arm-a", default="baseline")
    parser.add_argument("--arm-b", default="l2g")
    parser.add_argument("--blinding-key", type=Path, default=None)
    parser.add_argument("--rater2", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.verdicts.read_text(encoding="utf-8"))
    arm_a_verdicts: dict[str, str] = {}
    arm_b_verdicts: dict[str, str] = {}
    paired_keys: list[tuple[str, str]] | None = None

    if args.blinding_key is not None:
        key_rows = json.loads(args.blinding_key.read_text(encoding="utf-8"))
        by_pair = {r["pair_id"]: r for r in payload.get("rows", [])}
        paired_keys = []
        for kr in key_rows:
            pid = kr["pair_id"]
            if pid not in by_pair:
                continue
            v_row = by_pair[pid]
            v1 = str(v_row["slot_1_verdict"])
            v2 = str(v_row["slot_2_verdict"])
            s1, s2 = kr["slot_1_segment_id"], kr["slot_2_segment_id"]
            if kr["slot_1_arm"] == args.arm_a:
                arm_a_verdicts[s1] = v1
                arm_b_verdicts[s2] = v2
                paired_keys.append((s1, s2))
            else:
                arm_a_verdicts[s2] = v2
                arm_b_verdicts[s1] = v1
                paired_keys.append((s2, s1))
    else:
        for row in payload.get("rows", []):
            arm = str(row["arm"])
            sid = str(row["segment_id"])
            verdict = str(row["verdict"])
            if arm == args.arm_a:
                arm_a_verdicts[sid] = verdict
            elif arm == args.arm_b:
                arm_b_verdicts[sid] = verdict

    rater2_map: dict[str, str] | None = None
    if args.rater2 is not None:
        raw_r2: dict[str, Any] = json.loads(args.rater2.read_text(encoding="utf-8"))
        if "rows" in raw_r2:
            rater2_map = {str(r["segment_id"]): str(r["verdict"]) for r in raw_r2["rows"]}
        else:
            rater2_map = {str(k): str(v) for k, v in raw_r2.items()}

    report = score_blind_verdicts(
        arm_a_verdicts=arm_a_verdicts,
        arm_b_verdicts=arm_b_verdicts,
        arm_a_name=args.arm_a,
        arm_b_name=args.arm_b,
        paired_keys=paired_keys,
        rater2_verdicts=rater2_map,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
