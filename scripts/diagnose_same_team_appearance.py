#!/usr/bin/env python
"""Weak-label diagnostic: can raw vs trained appearance separate same-team players?

Uses the existing 2026-11-30 ReID feature dumps (no forward pass). Positive
pairs are same ``player_id`` on the same track >=30 frames apart; hard negative
pairs are same-frame, different-track players on the same team. This is the
"same team, different number" diagnostic, not a random crop split.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def auc_lt(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    pos_arr = np.asarray(pos, dtype=float)
    neg_arr = np.asarray(neg, dtype=float)
    all_values = np.concatenate([pos_arr, neg_arr])
    order = np.argsort(all_values, kind="mergesort")
    ranks = np.empty(len(all_values))
    ranks[order] = np.arange(1, len(all_values) + 1)
    rank_sum = ranks[: len(pos_arr)].sum()
    n_pos, n_neg = len(pos_arr), len(neg_arr)
    return float(1.0 - (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tar_at_far(pos: list[float], neg: list[float], far: float) -> tuple[float, float] | None:
    if not pos or not neg:
        return None
    neg_arr = np.sort(np.asarray(neg, dtype=float))
    index = max(0, min(len(neg_arr) - 1, int(np.floor(far * len(neg_arr))) - 1))
    threshold = float(neg_arr[index])
    return float(np.mean(np.asarray(pos) <= threshold)), threshold


def normalize(features: np.ndarray) -> np.ndarray:
    return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)


def pair_scores(
    features: np.ndarray,
    samples: list[dict],
    seg_team: dict[int, str],
    match: str,
) -> dict:
    indices = [i for i, sample in enumerate(samples) if sample["match_id"] == match]
    by_track: dict[tuple, list[tuple[int, int]]] = {}
    by_frame: dict[tuple, list[tuple[str, int]]] = {}
    by_pid: dict[str, list[tuple[str, int]]] = {}
    meta: dict[int, tuple] = {}
    for i in indices:
        sample = samples[i]
        match_obj = re.search(r"-F(\d+)\.png$", sample["path"])
        frame = int(match_obj.group(1)) if match_obj else -1
        track = (sample["clip_id"], str(sample["track_id"]))
        by_track.setdefault(track, []).append((frame, i))
        by_frame.setdefault((sample["clip_id"], frame), []).append((str(sample["track_id"]), i))
        by_pid.setdefault(sample["player_id"], []).append((sample["clip_id"], i))
        meta[i] = (
            sample["player_id"],
            seg_team.get(sample["segment"], ""),
            sample["clip_id"],
            str(sample["track_id"]),
            frame,
        )

    pos: list[float] = []
    neg_team: list[float] = []
    for items in by_track.values():
        items = sorted(items)
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                if abs(items[a][0] - items[b][0]) >= 30:
                    pos.append(1.0 - float(features[items[a][1]] @ features[items[b][1]]))
    for items in by_frame.values():
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                if items[a][0] == items[b][0]:
                    continue
                distance = 1.0 - float(features[items[a][1]] @ features[items[b][1]])
                team_a = meta[items[a][1]][1]
                team_b = meta[items[b][1]][1]
                if team_a and team_a == team_b:
                    neg_team.append(distance)

    pos_cross: list[float] = []
    neg_cross: list[float] = []
    pids = list(by_pid)
    for pid in pids:
        arr = by_pid[pid]
        for a in range(len(arr)):
            for b in range(a + 1, len(arr)):
                if arr[a][0] != arr[b][0]:
                    pos_cross.append(1.0 - float(features[arr[a][1]] @ features[arr[b][1]]))
    for a in range(len(pids)):
        for b in range(a + 1, len(pids)):
            team_a = seg_team.get(next(iter(by_pid[pids[a]]))[1], "")
            team_b = seg_team.get(next(iter(by_pid[pids[b]]))[1], "")
            if not team_a or team_a != team_b:
                continue
            for _, i in by_pid[pids[a]][:30]:
                for _, j in by_pid[pids[b]][:30]:
                    neg_cross.append(1.0 - float(features[i] @ features[j]))

    rng = np.random.default_rng(0)
    if len(pos_cross) > 20000:
        pos_cross = list(rng.choice(pos_cross, 20000, replace=False))
    if len(neg_cross) > 20000:
        neg_cross = list(rng.choice(neg_cross, 20000, replace=False))

    return {
        "match": match,
        "same_track_same_player_auc": auc_lt(pos, neg_team),
        "same_team_auc": auc_lt(pos, neg_team),
        "n_pos": len(pos),
        "n_neg_team": len(neg_team),
        "same_team_tar_far_1e-3": tar_at_far(pos, neg_team, 1e-3),
        "same_team_tar_far_1e-2": tar_at_far(pos, neg_team, 1e-2),
        "cross_clip_same_team_auc": auc_lt(pos_cross, neg_cross),
        "n_pos_cross": len(pos_cross),
        "n_neg_cross": len(neg_cross),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--matches", nargs="+", default=["0022100735", "0042200115"])
    args = parser.parse_args()

    samples = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    rows = [
        json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()
    ]
    seg_team = {index: (row.get("team") or "") for index, row in enumerate(rows)}
    raw = normalize(np.load(args.raw).astype(np.float32))
    trained = normalize(np.load(args.trained).astype(np.float32))

    result = {"raw768": {}, "trained": {}}
    for name, features in (("raw768", raw), ("trained", trained)):
        for match in args.matches:
            result[name][match] = pair_scores(features, samples, seg_team, match)
            print(json.dumps({name: result[name][match]}, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
