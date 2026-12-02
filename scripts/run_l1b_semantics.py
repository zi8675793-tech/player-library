"""Run L1b segment-level role/team fusion on an immutable L0 evidence ledger.

Inputs are the L0 `segment_evidence` rows and the L1a `labels.csv` sidecar.
Outputs are a new sidecar; the L0 ledger and every matcher parameter stay
untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.features.l1b_semantics import L1aPrior, TrackGeometry, predict_l1b
from app.features.segment_evidence import State
from app.storage.database import connect
from app.storage.segment_evidence import read_segment_evidence


def read_l1a(path: Path) -> dict[str, L1aPrior]:
    result = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[row["segment_id"]] = L1aPrior(
                role=row["role"],
                role_confidence=float(row["role_confidence"]),
                team=row["team"],
                team_confidence=float(row["team_confidence"]),
            )
    return result


def track_geometry(rows, tracks_dir: str) -> dict[str, TrackGeometry]:
    """Median footpoint height and motion per track, for the on-court proxy."""
    meta = {}
    for path in Path(tracks_dir).iterdir():
        if not path.name.isdecimal():
            continue
        info = json.loads((path / "video_meta.json").read_text())
        meta[path.name] = (float(info["height"]), float(info["width"]))
    groups = {}
    for segment_id, payload in rows:
        segment = json.loads(payload)
        key = (str(segment["video_id"]), int(segment["local_track_id"]))
        groups.setdefault(key, []).append((segment_id, segment))
    result = {}
    for (video, _track), items in groups.items():
        if video not in meta:
            continue
        height, _width = meta[video]
        observations = sorted(
            (obs for _, segment in items for obs in segment.get("observations", ())),
            key=lambda obs: obs["frame_idx"],
        )
        if not observations:
            continue
        y_ratio = statistics.median(float(obs["bbox_xyxy"][3]) / height for obs in observations)
        speeds = []
        for left, right in zip(observations, observations[1:]):
            dt = float(right["timestamp_s"]) - float(left["timestamp_s"])
            if dt <= 0:
                continue
            lbox, rbox = left["bbox_xyxy"], right["bbox_xyxy"]
            lc = ((lbox[0] + lbox[2]) / 2, (lbox[1] + lbox[3]) / 2)
            rc = ((rbox[0] + rbox[2]) / 2, (rbox[1] + rbox[3]) / 2)
            box_h = max(1.0, float(lbox[3]) - float(lbox[1]))
            speeds.append(math.dist(lc, rc) / box_h / dt)
        span = float(observations[-1]["timestamp_s"]) - float(observations[0]["timestamp_s"])
        geometry = TrackGeometry(
            y_ratio=y_ratio,
            speed=statistics.median(speeds) if speeds else 0.0,
            span_s=span,
        )
        for segment_id, _segment in items:
            result[segment_id] = geometry
    return result


def summarize(evidence, l1a, result) -> dict:
    role_segments = Counter()
    role_seconds = defaultdict(float)
    team_segments = Counter()
    team_seconds = defaultdict(float)
    role_states = Counter()
    team_states = Counter()
    court_segments = Counter()
    court_seconds = defaultdict(float)
    team_changed = 0
    team_known = 0
    team_probs = []
    for segment_id, item in evidence.items():
        posterior = result.posteriors[segment_id]
        duration = max(0.0, item.t1 - item.t0)
        role_segments[posterior.role.label] += 1
        role_seconds[posterior.role.label] += duration
        team_segments[posterior.team.label] += 1
        team_seconds[posterior.team.label] += duration
        role_states[posterior.role.state.value] += 1
        team_states[posterior.team.state.value] += 1
        court_segments[posterior.on_court.label] += 1
        court_seconds[posterior.on_court.label] += duration
        prior = l1a.get(segment_id)
        if prior is not None and prior.team in {"TEAM_A", "TEAM_B"}:
            team_known += 1
            if posterior.team.label != prior.team:
                team_changed += 1
        if posterior.team.state is not State.UNKNOWN:
            team_probs.append(float(posterior.team.p))
    total_seconds = sum(role_seconds.values()) or 1.0
    return {
        "segments": len(evidence),
        "segments_without_l1a": sum(segment_id not in l1a for segment_id in evidence),
        "role_segments": dict(role_segments),
        "role_seconds": {key: round(value, 1) for key, value in role_seconds.items()},
        "role_share_seconds": {
            key: round(value / total_seconds, 4) for key, value in role_seconds.items()
        },
        "role_states": dict(role_states),
        "team_segments": dict(team_segments),
        "team_seconds": {key: round(value, 1) for key, value in team_seconds.items()},
        "team_states": dict(team_states),
        "team_unknown_share_seconds": round(team_seconds.get("unknown", 0.0) / total_seconds, 4),
        "team_changed_from_l1a": team_changed,
        "team_changed_share": round(team_changed / team_known, 4) if team_known else None,
        "team_probability_median": round(statistics.median(team_probs), 4) if team_probs else None,
        "centroid_separation": result.centroid_separation,
        "centroid_agreement": result.centroid_agreement,
        "on_court_segments": dict(court_segments),
        "on_court_seconds": {key: round(value, 1) for key, value in court_seconds.items()},
        "off_court_share_seconds": round(court_seconds.get("off_court", 0.0) / total_seconds, 4),
    }


def write_labels(path: Path, evidence, result) -> None:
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
                "role_p",
                "role_state",
                "team",
                "team_p",
                "team_state",
                "team_margin",
                "on_court",
                "reason",
            ]
        )
        for segment_id in sorted(evidence):
            item = evidence[segment_id]
            posterior = result.posteriors[segment_id]
            writer.writerow(
                [
                    segment_id,
                    item.video_id,
                    round(item.t0, 3),
                    round(item.t1, 3),
                    round(item.t1 - item.t0, 3),
                    posterior.role.label,
                    round(float(posterior.role.p), 4),
                    posterior.role.state.value,
                    posterior.team.label,
                    round(float(posterior.team.p), 4),
                    posterior.team.state.value,
                    round(float(posterior.details.get("team", {}).get("margin", 0.0)), 4),
                    posterior.on_court.label,
                    posterior.details.get("role", {}).get("reason", "")
                    or posterior.details.get("team", {}).get("reason", ""),
                ]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--l1a-dir", required=True)
    parser.add_argument("--tracks-dir", help="per-clip video_meta.json root for on-court geometry")
    parser.add_argument("--revision", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    connection = connect(Path(args.db))
    try:
        evidence = read_segment_evidence(connection, args.match_id, revision=args.revision)
        segment_rows = connection.execute(
            "SELECT segment_id,segment_json FROM dual_stream_segments WHERE match_id=?",
            (args.match_id,),
        ).fetchall()
    finally:
        connection.close()
    if not evidence:
        raise SystemExit("no L0 evidence found")
    if args.limit:
        for key in sorted(evidence)[args.limit :]:
            del evidence[key]
    l1a = read_l1a(Path(args.l1a_dir) / "labels.csv")
    l1a = {key: value for key, value in l1a.items() if key in evidence}

    geometry = track_geometry(segment_rows, args.tracks_dir) if args.tracks_dir else None
    result = predict_l1b(evidence, l1a, geometry=geometry)
    summary = summarize(evidence, l1a, result)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_labels(out_dir / "labels.csv", evidence, result)
    with (out_dir / "posteriors.jsonl").open("w", encoding="utf-8") as handle:
        for segment_id in sorted(result.posteriors):
            posterior = result.posteriors[segment_id]
            handle.write(
                json.dumps(
                    {
                        "segment_id": segment_id,
                        "role": {
                            "label": posterior.role.label,
                            "p": posterior.role.p,
                            "state": posterior.role.state.value,
                            "reason": posterior.role.reason,
                        },
                        "team": {
                            "label": posterior.team.label,
                            "p": posterior.team.p,
                            "state": posterior.team.state.value,
                            "reason": posterior.team.reason,
                        },
                        "on_court": {
                            "label": posterior.on_court.label,
                            "p": posterior.on_court.p,
                            "state": posterior.on_court.state.value,
                        },
                        "details": posterior.details,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
