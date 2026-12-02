"""Compare two machine-evidence runs at segment-set level.

Usage:
    python scripts/diff_segment_sets.py --base DIR --cand DIR --out var/.../diff.json

Both DIRs must contain ``machine-evidence.sqlite3`` with the canonical
``segments`` table. A segment signature is
``(clip_id, track_id, start_s, end_s)`` rounded to milliseconds; this keeps
track identity and boundaries, so a one-frame cut shift counts as one removed
and one added segment rather than a silent match.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def _segments(run_dir: Path) -> dict[str, tuple[str, int, float, float]]:
    db = run_dir / "machine-evidence.sqlite3"
    if not db.exists():
        raise SystemExit(f"missing {db}")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT clip_id, track_id, start_s, end_s FROM segments WHERE active = 1"
    ).fetchall()
    con.close()
    out: dict[str, tuple[str, int, float, float]] = {}
    for clip, track, start, end in rows:
        key = f"{clip}|{int(track)}|{round(float(start) * 1000):d}|{round(float(end) * 1000):d}"
        out[key] = (str(clip), int(track), float(start), float(end))
    return out


def build(base_dir: Path, cand_dir: Path) -> dict:
    base = _segments(base_dir)
    cand = _segments(cand_dir)
    base_keys, cand_keys = set(base), set(cand)
    removed = base_keys - cand_keys
    added = cand_keys - base_keys
    kept = base_keys & cand_keys

    per_clip: dict[str, dict[str, int]] = defaultdict(
        lambda: {"base": 0, "cand": 0, "removed": 0, "added": 0, "kept": 0}
    )
    for key in base_keys:
        per_clip[base[key][0]]["base"] += 1
        if key in removed:
            per_clip[base[key][0]]["removed"] += 1
        else:
            per_clip[base[key][0]]["kept"] += 1
    for key in cand_keys:
        per_clip[cand[key][0]]["cand"] += 1
        if key in added:
            per_clip[cand[key][0]]["added"] += 1

    rows = []
    for clip in sorted(per_clip, key=lambda c: int(c)):
        r = per_clip[clip]
        rows.append(
            {
                "clip": clip,
                "base": r["base"],
                "cand": r["cand"],
                "delta": r["cand"] - r["base"],
                "removed": r["removed"],
                "added": r["added"],
                "kept": r["kept"],
            }
        )
    return {
        "base": {
            "dir": str(base_dir),
            "clips": len({v[0] for v in base.values()}),
            "segments": len(base),
        },
        "cand": {
            "dir": str(cand_dir),
            "clips": len({v[0] for v in cand.values()}),
            "segments": len(cand),
        },
        "kept": len(kept),
        "removed": len(removed),
        "added": len(added),
        "net": len(cand) - len(base),
        "per_clip": rows,
        "removed_segments": [
            {"clip": base[k][0], "track": base[k][1], "start_s": base[k][2], "end_s": base[k][3]}
            for k in sorted(removed, key=lambda k: (int(base[k][0]), base[k][1], base[k][2]))
        ],
        "added_segments": [
            {"clip": cand[k][0], "track": cand[k][1], "start_s": cand[k][2], "end_s": cand[k][3]}
            for k in sorted(added, key=lambda k: (int(cand[k][0]), cand[k][1], cand[k][2]))
        ],
    }


def markdown(diff: dict) -> str:
    b, c = diff["base"], diff["cand"]
    lines = [
        "# Segment-set diff",
        "",
        f"- base: `{b['dir']}` — {b['clips']} clips / {b['segments']} segments",
        f"- cand: `{c['dir']}` — {c['clips']} clips / {c['segments']} segments",
        f"- kept {diff['kept']}, removed {diff['removed']}, added {diff['added']}, net {diff['net']:+d}",
        "",
        "| clip | base | cand | delta | removed | added | kept |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in diff["per_clip"]:
        lines.append(
            f"| {r['clip']} | {r['base']} | {r['cand']} | {r['delta']:+d} "
            f"| {r['removed']} | {r['added']} | {r['kept']} |"
        )
    changed = [r for r in diff["per_clip"] if r["delta"] or r["removed"] or r["added"]]
    lines += [
        "",
        f"Changed clips: {len(changed)} / {len(diff['per_clip'])}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--cand", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    diff = build(args.base, args.cand)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(diff, ensure_ascii=False, indent=1), encoding="utf-8")
        args.out.with_suffix(".md").write_text(markdown(diff), encoding="utf-8")
    print(markdown(diff))


if __name__ == "__main__":
    main()
