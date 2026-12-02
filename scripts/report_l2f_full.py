"""Build the L2 full-run report: segment-set diff + switch decisions.

Usage:
    python scripts/report_l2f_full.py --base RUN --cand RUN --out var/.../report.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from diff_segment_sets import build
from diff_segment_sets import markdown as diff_markdown


def _switch_decisions(run_dir: Path) -> dict:
    accepted: Counter[str] = Counter()
    pending: Counter[str] = Counter()
    team_only_pending = 0
    clips = 0
    for path in sorted(run_dir.glob("input-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        policy = data.get("switch_policy") or {}
        if not policy:
            continue
        clips += 1
        for track in policy.get("tracks", []):
            for decision in track.get("decisions", []):
                outcome = decision.get("outcome")
                rule = str(decision.get("rule") or "unknown")
                if outcome == "accepted":
                    accepted[rule] += 1
                else:
                    pending[rule] += 1
                    reason = str(decision.get("reason") or "")
                    if "team-only appearance change" in reason:
                        team_only_pending += 1
    return {
        "clips_with_policy": clips,
        "accepted": dict(accepted),
        "accepted_total": sum(accepted.values()),
        "pending": dict(pending),
        "pending_total": sum(pending.values()),
        "team_only_pending": team_only_pending,
    }


def report(base: Path, cand: Path) -> dict:
    diff = build(base, cand)
    policy = _switch_decisions(cand)
    changed = [r for r in diff["per_clip"] if r["delta"] or r["removed"] or r["added"]]
    return {
        "base": diff["base"],
        "cand": diff["cand"],
        "kept": diff["kept"],
        "removed": diff["removed"],
        "added": diff["added"],
        "net": diff["net"],
        "changed_clips": len(changed),
        "policy": policy,
        "per_clip": diff["per_clip"],
        "largest_deltas": sorted(diff["per_clip"], key=lambda r: abs(r["delta"]), reverse=True)[
            :15
        ],
        "increases": sorted(
            [r for r in diff["per_clip"] if r["delta"] > 0],
            key=lambda r: r["delta"],
            reverse=True,
        )[:15],
        "decreases": sorted(
            [r for r in diff["per_clip"] if r["delta"] < 0],
            key=lambda r: r["delta"],
        )[:15],
    }


def render(data: dict) -> str:
    b, c, p = data["base"], data["cand"], data["policy"]
    lines = [
        "# L2f full-run diff",
        "",
        f"- baseline: `{b['dir']}` — {b['clips']} clips / **{b['segments']}** segments",
        f"- candidate: `{c['dir']}` — {c['clips']} clips / **{c['segments']}** segments",
        f"- kept {data['kept']}, removed {data['removed']}, added {data['added']}, "
        f"net **{data['net']:+d}**",
        f"- changed clips: {data['changed_clips']} / {len(data['per_clip'])}",
        "",
        "## Switch decisions",
        "",
        f"- accepted: **{p['accepted_total']}** {p['accepted']}",
        f"- pending: **{p['pending_total']}** {p['pending']}",
        f"- team-only appearance pending: **{p['team_only_pending']}**",
        "",
        "## Largest per-clip deltas",
        "",
        "| clip | base | cand | delta | removed | added | kept |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["largest_deltas"]:
        lines.append(
            f"| {r['clip']} | {r['base']} | {r['cand']} | {r['delta']:+d} "
            f"| {r['removed']} | {r['added']} | {r['kept']} |"
        )
    lines += ["", "## Clips with more segments than baseline", ""]
    if data["increases"]:
        lines += ["| clip | base | cand | delta |", "|---:|---:|---:|---:|"]
        for r in data["increases"]:
            lines.append(f"| {r['clip']} | {r['base']} | {r['cand']} | {r['delta']:+d} |")
    else:
        lines.append("None.")
    lines += [
        "",
        "## Full per-clip table",
        "",
        diff_markdown(
            {
                "base": b,
                "cand": c,
                "kept": data["kept"],
                "removed": data["removed"],
                "added": data["added"],
                "net": data["net"],
                "per_clip": data["per_clip"],
            }
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--cand", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    data = report(args.base, args.cand)
    text = render(data)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        args.out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
