"""Bootstrap confidence intervals for the P0 tracklet table.

Point estimates from 96 tracklets are not enough to choose a representation:
the mean-vs-medoid difference is a fraction of a point on the machine-labelled
set, and the human-labelled set is small.  This script resamples tracklets
(with replacement) and reports percentile intervals for same-team AUC and for
the paired mean-minus-medoid delta.

Caveat stated in the output: resampling tracklets under-states identity-level
uncertainty, because tracklets of one person are correlated.  The interval is
a lower bound on the real uncertainty, not a substitute for more labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tracklet_tar import Tracklet, _aggregate_tracks, auc_lt  # noqa: E402

VIEWS = ("raw768", "base512", "head512", "ft512")
AGGS = ("medoid", "mean")


def _tracks_from_annotations(path: Path) -> list[Tracklet]:
    grouped: dict[tuple[str, int], dict[str, str]] = {}
    for row in csv.DictReader(path.open()):
        key = (row["video_id"], int(row["track_id"]))
        entry = grouped.setdefault(key, {"person": "", "team": ""})
        entry["person"] = row.get("person_gt_id") or entry["person"]
        entry["team"] = row.get("team") or entry["team"]
    return [
        Tracklet(
            video_id=video,
            track_id=track,
            person_id=meta["person"],
            team=meta["team"],
            crop_paths=(),
        )
        for (video, track), meta in sorted(grouped.items())
    ]


def _auc(matrix: np.ndarray, persons: np.ndarray, teams: np.ndarray) -> float | None:
    distance = 1.0 - matrix @ matrix.T
    iu = np.triu_indices(len(persons), 1)
    d = distance[iu]
    same = persons[iu[0]] == persons[iu[1]]
    same_team = (teams[iu[0]] == teams[iu[1]]) & (teams[iu[0]] != "")
    return auc_lt(d[same], d[~same & same_team])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    tracks = _tracks_from_annotations(args.annotations)
    cached = np.load(args.features, allow_pickle=True)
    features = {key: cached[key] for key in cached.files}
    embeddings = _aggregate_tracks(tracks, features)
    persons = np.array([track.person_id for track in tracks])
    teams = np.array([track.team for track in tracks])
    n = len(tracks)

    point = {}
    for view in VIEWS:
        if view not in embeddings:
            continue
        for agg in AGGS:
            point[f"{view}/{agg}"] = _auc(embeddings[view][agg], persons, teams)

    rng = np.random.default_rng(args.seed)
    samples: dict[str, list[float]] = defaultdict(list)
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(args.reps):
        index = rng.integers(0, n, n)
        persons_b = persons[index]
        teams_b = teams[index]
        per_rep: dict[str, float] = {}
        for view in VIEWS:
            if view not in embeddings:
                continue
            for agg in AGGS:
                matrix = embeddings[view][agg][index]
                distance = 1.0 - matrix @ matrix.T
                iu = np.triu_indices(len(index), 1)
                keep = index[iu[0]] != index[iu[1]]
                d = distance[iu][keep]
                same = (persons_b[iu[0]] == persons_b[iu[1]])[keep]
                same_team = ((teams_b[iu[0]] == teams_b[iu[1]]) & (teams_b[iu[0]] != ""))[keep]
                value = auc_lt(d[same], d[~same & same_team])
                if value is not None:
                    name = f"{view}/{agg}"
                    samples[name].append(value)
                    per_rep[name] = value
        for view in VIEWS:
            key_mean, key_medoid = f"{view}/mean", f"{view}/medoid"
            if key_mean in per_rep and key_medoid in per_rep:
                deltas[view].append(per_rep[key_mean] - per_rep[key_medoid])

    def interval(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        array = np.asarray(values)
        return {
            "mean": float(array.mean()),
            "low": float(np.percentile(array, 2.5)),
            "high": float(np.percentile(array, 97.5)),
        }

    report = {
        "n_tracks": n,
        "n_persons": int(len(set(persons))),
        "reps": args.reps,
        "point": point,
        "interval": {name: interval(values) for name, values in samples.items()},
        "delta_mean_minus_medoid": {view: interval(values) for view, values in deltas.items()},
        "note": (
            "tracklet bootstrap; correlated tracklets of one person make this a "
            "lower bound on uncertainty"
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ci.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# LAL-96 calibration intervals",
        "",
        f"- tracklets: {n}; persons: {report['n_persons']}; bootstrap reps: {args.reps}",
        "- same-team AUC, 95% percentile interval (tracklet bootstrap, lower bound)",
        "",
        "| view/agg | point | 95% CI |",
        "|---|---:|---|",
    ]
    for name in sorted(point):
        ci = report["interval"].get(name)
        lines.append(
            f"| {name} | {point[name]:.4f} | {ci['low']:.4f}–{ci['high']:.4f} |"
            if ci
            else f"| {name} | — | — |"
        )
    lines.extend(["", "| view | Δ(mean−medoid) | 95% CI |", "|---|---:|---|"])
    for view, ci in report["delta_mean_minus_medoid"].items():
        if ci:
            lines.append(f"| {view} | {ci['mean']:+.4f} | {ci['low']:+.4f}–{ci['high']:+.4f} |")
    lines.extend(["", "同一人的多条轨迹相关，tracklet bootstrap 低估真实不确定性。", ""])
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
