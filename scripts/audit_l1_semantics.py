"""Audit the L1 role/team/on-court sidecars before they feed L2.

This is deliberately a *label audit*, not a re-run: it reads the L1a/L1b CSVs
and reports coverage, unknown rates, track purity and the cases that need a
human look.  It never changes a label and never reads annotations.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def track_id(segment_id: str) -> str:
    parts = segment_id.rsplit("_", 2)
    return parts[1] if len(parts) == 3 else "0"


def _seconds(rows: list[dict[str, str]]) -> float:
    return sum(max(0.0, float(row["duration_s"])) for row in rows)


def _share(part: float, total: float) -> float:
    return round(part / total, 4) if total else 0.0


def _group(rows: list[dict[str, str]], key) -> dict[Any, list[dict[str, str]]]:
    grouped: dict[Any, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    return grouped


def _track_purity(rows: list[dict[str, str]], field: str) -> dict[str, Any]:
    mixed = []
    total_tracks = 0
    for (video, track), items in _group(
        rows, lambda r: (r["video_id"], track_id(r["segment_id"]))
    ).items():
        total_tracks += 1
        seconds: dict[str, float] = defaultdict(float)
        for row in items:
            seconds[row[field]] += max(0.0, float(row["duration_s"]))
        total = sum(seconds.values())
        if not total:
            continue
        ordered = sorted(seconds.items(), key=lambda item: item[1], reverse=True)
        top = ordered[0][1] / total
        second = ordered[1][1] if len(ordered) > 1 else 0.0
        if top < 0.8 and second >= 0.5:
            mixed.append(
                {
                    "video_id": video,
                    "track_id": track,
                    "segments": len(items),
                    "top_share": round(top, 4),
                    "seconds": {key: round(value, 1) for key, value in ordered},
                }
            )
    return {
        "tracks": total_tracks,
        "mixed_tracks": len(mixed),
        "mixed_share": _share(len(mixed), total_tracks),
        "examples": mixed[:10],
    }


def _review_rows(l1b: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    buckets: dict[str, list[dict[str, str]]] = {
        "referee": [r for r in l1b if r["role"] == "referee"],
        "off_court": [r for r in l1b if r["on_court"] == "off_court"],
        "role_unknown": [r for r in l1b if r["role"] == "unknown"],
        "on_court_unknown": [r for r in l1b if r["on_court"] == "unknown"],
        "team_a_high": [r for r in l1b if r["team"] == "TEAM_A" and float(r["team_p"]) >= 0.95],
        "team_b_high": [r for r in l1b if r["team"] == "TEAM_B" and float(r["team_p"]) >= 0.95],
    }
    result = []
    for category, rows in buckets.items():
        rows = sorted(
            rows,
            key=lambda r: (float(r["duration_s"]), float(r.get("role_p", 0.0))),
            reverse=True,
        )[:limit]
        for row in rows:
            result.append(
                {
                    "category": category,
                    "segment_id": row["segment_id"],
                    "video_id": row["video_id"],
                    "track_id": track_id(row["segment_id"]),
                    "start_s": row["start_s"],
                    "end_s": row["end_s"],
                    "duration_s": row["duration_s"],
                    "role": row["role"],
                    "role_p": row["role_p"],
                    "team": row["team"],
                    "team_p": row["team_p"],
                    "on_court": row["on_court"],
                }
            )
    return result


def build_summary(
    l1a: list[dict[str, str]], l1b: list[dict[str, str]], *, review_limit: int = 20
) -> dict[str, Any]:
    l1a_ids = {row["segment_id"] for row in l1a}
    l1b_ids = {row["segment_id"] for row in l1b}
    total_seconds = _seconds(l1b)
    role_seconds: dict[str, float] = defaultdict(float)
    team_seconds: dict[str, float] = defaultdict(float)
    court_seconds: dict[str, float] = defaultdict(float)
    role_segments = Counter(row["role"] for row in l1b)
    team_segments = Counter(row["team"] for row in l1b)
    court_segments = Counter(row["on_court"] for row in l1b)
    for row in l1b:
        duration = max(0.0, float(row["duration_s"]))
        role_seconds[row["role"]] += duration
        team_seconds[row["team"]] += duration
        court_seconds[row["on_court"]] += duration

    clips = _group(l1b, lambda r: r["video_id"])
    both_teams = 0
    clips_with_referee = 0
    clips_with_on_court = 0
    for items in clips.values():
        teams = {row["team"] for row in items}
        if {"TEAM_A", "TEAM_B"} <= teams:
            both_teams += 1
        if any(row["role"] == "referee" for row in items):
            clips_with_referee += 1
        if any(row["on_court"] == "on_court" for row in items):
            clips_with_on_court += 1

    referee_tracks = {
        (row["video_id"], track_id(row["segment_id"])) for row in l1b if row["role"] == "referee"
    }
    referee_clip_tracks = Counter(video for video, _ in referee_tracks)

    role_purity = _track_purity(l1b, "role")
    team_purity = _track_purity(l1b, "team")
    player_off_court = [
        row for row in l1b if row["role"] == "player" and row["on_court"] == "off_court"
    ]
    referee_off_court = [
        row for row in l1b if row["role"] == "referee" and row["on_court"] == "off_court"
    ]
    checks = [
        {
            "check": "l1a_coverage",
            "status": "pass" if not (l1b_ids - l1a_ids) else "fail",
            "value": len(l1b_ids - l1a_ids),
        },
        {
            "check": "team_balance",
            "status": "pass" if _ratio(team_seconds) <= 1.5 else "warn",
            "value": round(_ratio(team_seconds), 3),
        },
        {
            "check": "team_unknown_share_seconds",
            "status": "pass"
            if _share(team_seconds.get("unknown", 0.0), total_seconds) <= 0.10
            else "warn",
            "value": _share(team_seconds.get("unknown", 0.0), total_seconds),
        },
        {
            "check": "role_unknown_share_seconds",
            "status": "pass"
            if _share(role_seconds.get("unknown", 0.0), total_seconds) <= 0.03
            else "warn",
            "value": _share(role_seconds.get("unknown", 0.0), total_seconds),
        },
        {
            "check": "referee_clip_coverage",
            "status": "pass" if _share(clips_with_referee, len(clips)) >= 0.80 else "warn",
            "value": _share(clips_with_referee, len(clips)),
        },
        {
            "check": "mixed_role_tracks",
            "status": "pass" if role_purity["mixed_share"] <= 0.05 else "warn",
            "value": role_purity["mixed_share"],
        },
        {
            "check": "player_off_court_segments",
            "status": "pass" if not player_off_court else "warn",
            "value": len(player_off_court),
        },
        {
            "check": "referee_off_court_segments",
            "status": "pass" if not referee_off_court else "warn",
            "value": len(referee_off_court),
        },
        {
            "check": "referee_identity_count_3pm1",
            "status": "not_evaluated",
            "value": None,
            "reason": "no cross-clip referee identity clustering in the L1 sidecar",
        },
        {
            "check": "max_confirmed_players_per_frame",
            "status": "not_evaluated",
            "value": None,
            "reason": "labels are segment-level, not frame-level",
        },
        {
            "check": "sideline_footpoint_in_court",
            "status": "not_evaluated",
            "value": None,
            "reason": "no court homography; on_court is a motion/position proxy",
        },
    ]
    return {
        "segments_l1a": len(l1a),
        "segments_l1b": len(l1b),
        "segments_missing_l1a": len(l1b_ids - l1a_ids),
        "segments_missing_l1b": len(l1a_ids - l1b_ids),
        "videos": len(clips),
        "videos_with_both_teams": both_teams,
        "videos_with_referee": clips_with_referee,
        "videos_with_on_court": clips_with_on_court,
        "role_segments": dict(role_segments),
        "role_seconds": {key: round(value, 1) for key, value in role_seconds.items()},
        "role_share_seconds": {
            key: _share(value, total_seconds) for key, value in role_seconds.items()
        },
        "team_segments": dict(team_segments),
        "team_seconds": {key: round(value, 1) for key, value in team_seconds.items()},
        "team_share_seconds": {
            key: _share(value, total_seconds) for key, value in team_seconds.items()
        },
        "team_balance": round(_ratio(team_seconds), 3),
        "on_court_segments": dict(court_segments),
        "on_court_seconds": {key: round(value, 1) for key, value in court_seconds.items()},
        "on_court_share_seconds": {
            key: _share(value, total_seconds) for key, value in court_seconds.items()
        },
        "referee_tracks": len(referee_tracks),
        "referee_clips": len(referee_clip_tracks),
        "referee_tracks_per_clip": {
            str(key): value for key, value in sorted(referee_clip_tracks.items())
        },
        "referee_tracks_per_clip_median": statistics.median(referee_clip_tracks.values())
        if referee_clip_tracks
        else 0,
        "track_role_purity": role_purity,
        "track_team_purity": team_purity,
        "player_off_court_segments": len(player_off_court),
        "referee_off_court_segments": len(referee_off_court),
        "checks": checks,
    }


def _ratio(seconds: dict[str, float]) -> float:
    a = seconds.get("TEAM_A", 0.0)
    b = seconds.get("TEAM_B", 0.0)
    if not a or not b:
        return 0.0
    return max(a, b) / min(a, b)


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# L1 语义自检",
        "",
        f"- 段数：L1a {summary['segments_l1a']} / L1b {summary['segments_l1b']}，缺 L1a {summary['segments_missing_l1a']}，缺 L1b {summary['segments_missing_l1b']}",
        f"- clip：{summary['videos']}，两队齐全 {summary['videos_with_both_teams']}，有裁判 {summary['videos_with_referee']}",
        f"- 角色时长：{summary['role_seconds']}",
        f"- 队别时长：{summary['team_seconds']}，balance {summary['team_balance']}",
        f"- 场内：{summary['on_court_seconds']}",
        f"- 裁判 track：{summary['referee_tracks']}，覆盖 {summary['referee_clips']} clip，每 clip 中位数 {summary['referee_tracks_per_clip_median']}",
        f"- 角色混合 track：{summary['track_role_purity']['mixed_tracks']}/{summary['track_role_purity']['tracks']}",
        f"- 队别混合 track：{summary['track_team_purity']['mixed_tracks']}/{summary['track_team_purity']['tracks']}",
        "",
        "## 检查项",
        "",
        "| 检查 | 结果 | 值 | 说明 |",
        "|---|---|---|---|",
    ]
    for check in summary["checks"]:
        lines.append(
            f"| {check['check']} | {check['status']} | {check.get('value')} | {check.get('reason', '')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1a-dir", required=True)
    parser.add_argument("--l1b-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--review-limit", type=int, default=20)
    args = parser.parse_args(argv)

    l1a = read_rows(Path(args.l1a_dir) / "labels.csv")
    l1b = read_rows(Path(args.l1b_dir) / "labels.csv")
    summary = build_summary(l1a, l1b, review_limit=args.review_limit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(summary, out_dir / "summary.md")
    review = _review_rows(l1b, args.review_limit)
    with (out_dir / "review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    print(json.dumps({"summary": str(out_dir / "summary.json"), "review_rows": len(review)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
