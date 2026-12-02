#!/usr/bin/env python
"""Score blind visual-audit verdicts with separated double_bbox, McNemar, and kappa.

Supports either:
1. Unpaired legacy ``verdicts.json`` (auto-pairs identical ``segment_id``s), OR
2. Paired blind-order verdicts + ``blinding-key.json`` + optional ``--rater2`` JSON.
3. Flat pair/slot rows with ``rater_1_verdict`` and ``rater_2_verdict``. Pass the
   same completed template to both ``--verdicts`` and ``--rater2``, or use two
   independently completed copies. Null/empty verdicts remain pending.

Agreement is unweighted, over jointly rated items only, with four verdict
classes and the identity_error (identity_switch/track_lost) vs not gate.
``agreement`` remains a 0..1 fraction; ``agreement_percent`` is 0..100.
Kappa is null when no jointly rated items exist or expected agreement is 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.evaluation.blind_audit import score_blind_verdicts  # noqa: E402

VERDICTS = ("clean", "identity_switch", "track_lost", "double_bbox")
IDENTITY_ERROR_VERDICTS = frozenset({"identity_switch", "track_lost"})
VerdictKey = tuple[str, str]  # (blind pair, slot), or (arm, segment); never segment alone.


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> dict[str, Any]:
    """Unweighted Cohen's kappa, preserving the existing agreement report keys."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Rater label lists must have identical length")
    n = len(labels_a)
    if not n:
        return {
            "n": 0,
            "agreement": None,
            "agreement_percent": None,
            "expected_agreement": None,
            "kappa": None,
        }
    matches = sum(a == b for a, b in zip(labels_a, labels_b, strict=True))
    counts_a, counts_b = Counter(labels_a), Counter(labels_b)
    expected_count = sum(counts_a[c] * counts_b[c] for c in counts_a)
    # Integer arithmetic avoids rounding Pe before computing kappa; Pe=1 is undefined.
    denominator = n * n - expected_count
    kappa = (matches * n - expected_count) / denominator if denominator else None
    return {
        "n": n,
        "agreement": round(matches / n, 4),
        "agreement_percent": round(100 * matches / n, 4),
        "expected_agreement": round(expected_count / (n * n), 4),
        "kappa": round(kappa, 4) if kappa is not None else None,
    }


def _verdict_map(payload: dict[str, Any], *, rater: int = 1) -> dict[VerdictKey, str]:
    """Read legacy, wide paired, or flat double-rate rows without losing arm/slot."""
    if not isinstance(payload, dict):
        raise ValueError("Verdicts must be a JSON object")
    result: dict[VerdictKey, str] = {}
    seen: set[VerdictKey] = set()

    def add(key: VerdictKey, verdict: Any) -> None:
        if key in seen:
            raise ValueError(f"Duplicate verdict item: {key}")
        seen.add(key)
        if verdict is None or verdict == "":
            return
        if verdict not in VERDICTS:
            raise ValueError(f"Unknown verdict {verdict!r} for {key}; expected {VERDICTS}")
        result[key] = verdict

    if "rows" not in payload:
        # Legacy rater2 maps may qualify keys as arm:segment. Bare segment keys
        # are resolved only if unambiguous among the first rater's items.
        for raw_key, value in payload.items():
            prefix, sep, suffix = str(raw_key).partition(":")
            add((prefix, suffix) if sep else ("", prefix), value)
        return result

    if not isinstance(payload["rows"], list):
        raise ValueError("Verdict rows must be a JSON list")
    for row in payload["rows"]:
        if "pair_id" in row:
            pair = str(row["pair_id"])
            if "slot" in row:
                slot = row["slot"]
                if slot not in ("slot_1", "slot_2"):
                    raise ValueError(f"Invalid blind slot: {slot!r}")
                field = f"rater_{rater}_verdict" if "rater_1_verdict" in row else "verdict"
                add((pair, slot), row[field])
            else:
                for slot in ("slot_1", "slot_2"):
                    add((pair, slot), row[f"{slot}_verdict"])
        else:
            add((str(row.get("arm", "")), str(row["segment_id"])), row["verdict"])
    return result


def _resolve_bare_keys(
    second: dict[VerdictKey, str], first: dict[VerdictKey, str]
) -> dict[VerdictKey, str]:
    resolved: dict[VerdictKey, str] = {}
    for key, verdict in second.items():
        if key[0] == "":
            candidates = [k for k in first if k[1] == key[1]]
            if len(candidates) != 1:
                raise ValueError(
                    f"Ambiguous or unknown segment {key[1]!r}; supply arm or pair/slot"
                )
            key = candidates[0]
        if key in resolved:
            raise ValueError(f"Duplicate verdict item: {key}")
        resolved[key] = verdict
    return resolved


def score_payload(
    payload: dict[str, Any],
    *,
    arm_a: str = "baseline",
    arm_b: str = "l2g",
    blinding_key: list[dict[str, Any]] | None = None,
    rater2_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score A/B using rater 1, then independently compare the two raters."""
    if arm_a == arm_b:
        raise ValueError("Arm names must differ")
    first = _verdict_map(payload)
    arms: dict[str, dict[str, str]] = {arm_a: {}, arm_b: {}}
    paired_keys: list[tuple[str, str]] | None = None

    if blinding_key is not None:
        lookup: dict[VerdictKey, tuple[str, str]] = {}
        paired_keys = []
        for row in blinding_key:
            pair = str(row["pair_id"])
            pair_segments = {}
            for slot in ("slot_1", "slot_2"):
                key = (pair, slot)
                if key in lookup:
                    raise ValueError(f"Duplicate blinding key: {key}")
                arm, sid = str(row[f"{slot}_arm"]), str(row[f"{slot}_segment_id"])
                if arm not in arms or arm in pair_segments:
                    raise ValueError(f"Blinding key {pair} must contain arms {arm_a!r}, {arm_b!r}")
                lookup[key] = (arm, sid)
                pair_segments[arm] = sid
            paired_keys.append((pair_segments[arm_a], pair_segments[arm_b]))
        for key, verdict in first.items():
            if key not in lookup:
                raise ValueError(f"Verdict item absent from blinding key: {key}")
            arm, sid = lookup[key]
            if sid in arms[arm]:
                raise ValueError(f"Duplicate arm/segment in paired verdicts: {(arm, sid)}")
            arms[arm][sid] = verdict
    else:
        for (arm, sid), verdict in first.items():
            if arm not in arms:
                raise ValueError(f"Unknown arm {arm!r}; paired verdicts require --blinding-key")
            arms[arm][sid] = verdict

    report = score_blind_verdicts(
        arm_a_verdicts=arms[arm_a],
        arm_b_verdicts=arms[arm_b],
        arm_a_name=arm_a,
        arm_b_name=arm_b,
        paired_keys=paired_keys,
    )
    if rater2_payload is not None:
        if (
            payload.get("plan_sha256")
            and rater2_payload.get("plan_sha256")
            and payload["plan_sha256"] != rater2_payload["plan_sha256"]
        ):
            raise ValueError("Rater files have different plan_sha256 values")
        second = _resolve_bare_keys(_verdict_map(rater2_payload, rater=2), first)
        overlap = sorted(first.keys() & second.keys())
        labels_a, labels_b = [first[k] for k in overlap], [second[k] for k in overlap]

        def identity_gate(labels: list[str]) -> list[str]:
            return ["identity_error" if v in IDENTITY_ERROR_VERDICTS else "not" for v in labels]

        report["dual_rater_kappa"] = {
            "overlap_n": len(overlap),
            "four_class": cohens_kappa(labels_a, labels_b),
            "binary_identity_error": cohens_kappa(identity_gate(labels_a), identity_gate(labels_b)),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--arm-a", default="baseline")
    parser.add_argument("--arm-b", default="l2g")
    parser.add_argument("--blinding-key", type=Path, default=None)
    parser.add_argument(
        "--rater2", type=Path, default=None, help="Second rater JSON (may be a subset)"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    try:
        report = score_payload(
            json.loads(args.verdicts.read_text(encoding="utf-8")),
            arm_a=args.arm_a,
            arm_b=args.arm_b,
            blinding_key=json.loads(args.blinding_key.read_text(encoding="utf-8"))
            if args.blinding_key is not None
            else None,
            rater2_payload=json.loads(args.rater2.read_text(encoding="utf-8"))
            if args.rater2 is not None
            else None,
        )
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
