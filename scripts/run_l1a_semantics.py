"""Run L1a coarse team/role semantics on an existing immutable segment set.

No matcher, split, or stitch parameter is read or changed.  The script only
samples crops from each segment, calibrates the match-level two-team palette and
writes a sidecar label map for L1b review.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.features.l1a_semantics import load_segments, predict_l1a
from app.storage.database import connect


def summarize(
    segments: dict[str, dict],
    predictions,
    descriptor_counts: dict[str, int],
    missing_crops: int,
    palette,
) -> dict:
    role_segments = Counter()
    role_seconds = defaultdict(float)
    team_segments = Counter()
    team_seconds = defaultdict(float)
    player_team_conf = []
    videos_with_referee = set()
    videos_with_both_teams = set()
    per_video_teams = defaultdict(set)
    per_video_ref = Counter()

    for segment_id, segment in segments.items():
        duration = max(0.0, float(segment["end_time_s"]) - float(segment["start_time_s"]))
        video = str(segment["video_id"])
        prediction = predictions[segment_id]
        role_segments[prediction.role] += 1
        role_seconds[prediction.role] += duration
        team_segments[prediction.team] += 1
        team_seconds[prediction.team] += duration
        if prediction.role == "referee":
            videos_with_referee.add(video)
            per_video_ref[video] += 1
        if prediction.role == "player":
            if prediction.team in {"TEAM_A", "TEAM_B"}:
                player_team_conf.append(float(prediction.team_confidence))
                per_video_teams[video].add(prediction.team)
    for video, teams in per_video_teams.items():
        if teams == {"TEAM_A", "TEAM_B"}:
            videos_with_both_teams.add(video)

    total_seconds = sum(role_seconds.values()) or 1.0
    player_seconds = role_seconds.get("player", 0.0)
    player_unknown_team = sum(
        1
        for sid, segment in segments.items()
        if predictions[sid].role == "player" and predictions[sid].team == "unknown"
    )
    player_segments = role_segments.get("player", 0)
    return {
        "segments": len(segments),
        "segments_with_descriptors": sum(count > 0 for count in descriptor_counts.values()),
        "segments_without_descriptors": sum(count == 0 for count in descriptor_counts.values()),
        "missing_crops": missing_crops,
        "palette": None
        if palette is None
        else {
            "labels": list(palette.labels),
            "centers_lab": [list(center) for center in palette.centers_lab],
            "inter_team_distance": palette.inter_team_distance,
        },
        "role_segments": dict(role_segments),
        "role_seconds": {key: round(value, 1) for key, value in role_seconds.items()},
        "role_share_seconds": {
            key: round(value / total_seconds, 4) for key, value in role_seconds.items()
        },
        "team_segments": dict(team_segments),
        "team_seconds": {key: round(value, 1) for key, value in team_seconds.items()},
        "videos_with_referee": len(videos_with_referee),
        "videos_with_both_teams": len(videos_with_both_teams),
        "videos_with_players": len(per_video_teams),
        "player_team_unknown_segments": player_unknown_team,
        "player_team_unknown_share": round(player_unknown_team / player_segments, 4)
        if player_segments
        else None,
        "player_team_confidence_median": round(statistics.median(player_team_conf), 4)
        if player_team_conf
        else None,
        "team_balance_A_over_B": round(
            team_seconds.get("TEAM_A", 0.0) / max(1.0, team_seconds.get("TEAM_B", 0.0)), 3
        ),
        "player_seconds": round(player_seconds, 1),
    }


def write_labels(path: Path, segments: dict[str, dict], predictions) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "segment_id",
                "video_id",
                "start_s",
                "end_s",
                "duration_s",
                "role",
                "role_confidence",
                "team",
                "team_confidence",
                "reason",
            ]
        )
        for segment_id in sorted(segments):
            segment = segments[segment_id]
            prediction = predictions[segment_id]
            writer.writerow(
                [
                    segment_id,
                    segment["video_id"],
                    round(float(segment["start_time_s"]), 3),
                    round(float(segment["end_time_s"]), 3),
                    round(float(segment["end_time_s"]) - float(segment["start_time_s"]), 3),
                    prediction.role,
                    round(float(prediction.role_confidence), 4),
                    prediction.team,
                    round(float(prediction.team_confidence), 4),
                    prediction.details.get("reason", ""),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--crops", required=True)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    connection = connect(Path(args.db))
    try:
        segments = load_segments(connection, args.match_id)
    finally:
        connection.close()
    if args.limit:
        keys = sorted(segments)[: args.limit]
        segments = {key: segments[key] for key in keys}

    result = predict_l1a(
        segments, args.crops, samples_per_segment=args.samples, workers=args.workers
    )
    summary = summarize(
        segments,
        result.predictions,
        result.descriptor_counts,
        result.missing_crops,
        result.palette,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_labels(out_dir / "labels.csv", segments, result.predictions)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
