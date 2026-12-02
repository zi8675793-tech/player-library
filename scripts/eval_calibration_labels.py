"""Score medoid vs quality-weighted mean on human tracklet labels.

Labels come from two blind sheets (test10, LAL leftovers) plus the earlier
LAL-96 human annotations.  Only tracks with one confirmed identity are used;
``switch``/unknown rows are dropped because their crop set mixes two people.

The point is the *paired* comparison: same tracks, same frozen backbone, only
the aggregation changes.  Confidence intervals resample identities, not
tracklets, because crops of one player are not independent samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from eval_tracklet_tar import (  # noqa: E402
    Tracklet,
    _encode_crops,
    auc_lt,
    far_at_tar,
    medoid,
    recall_at_k,
    tar_at_far,
    trimmed_weighted_mean,
)

FAR_POINTS = (1e-3, 1e-2, 0.1, 0.3)
VIEWS = ("raw768", "base512")
AGGS = ("medoid", "mean")


@dataclass(frozen=True)
class Item:
    source: str
    clip: str
    track: int
    person: str
    team: str
    crops: tuple[Path, ...]


def _crops(root: Path, clip: str, track: int) -> tuple[Path, ...]:
    return tuple(sorted((root / clip / "samples").glob(f"T{track:05d}-F*.png")))


def load_sheets(paths: list[Path], roots: dict[str, Path]) -> list[Item]:
    items = []
    for path in paths:
        payload = json.loads(path.read_text())
        source = path.stem.replace("labels-", "")
        root = roots[source]
        for row in payload["rows"]:
            identity = (row.get("identity") or "").strip()
            if not identity or row.get("flag") == "switch":
                continue
            team, number = identity.split(maxsplit=1)
            crops = _crops(root, str(row["clip"]), int(row["track"]))
            if crops:
                items.append(
                    Item(
                        source, str(row["clip"]), int(row["track"]), f"{team}:{number}", team, crops
                    )
                )
    return items


def load_lal(annotations: Path, crops_root: Path) -> list[Item]:
    items = []
    for row in csv.DictReader(annotations.open()):
        if row["status"] != "identified":
            continue
        crops = _crops(crops_root, row["video_id"], int(row["track_id"]))
        if crops:
            items.append(
                Item(
                    "lal",
                    row["video_id"],
                    int(row["track_id"]),
                    row["person_gt_id"],
                    row["team"],
                    crops,
                )
            )
    return items


def pair_matrices(items: list[Item], sim: np.ndarray) -> dict[str, np.ndarray]:
    n = len(items)
    pos, hard, neg = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if a.person == b.person:
                if a.clip != b.clip:
                    pos.append(sim[i, j])
            elif a.team == b.team:
                (hard if a.clip == b.clip else neg).append(sim[i, j])
    return {
        "pos": np.array(pos),
        "hard": np.array(hard),
        "neg": np.array(neg),
    }


def metric_block(pos: np.ndarray, neg: np.ndarray, hard: np.ndarray) -> dict:
    pos_d, neg_d = 1.0 - pos, 1.0 - neg
    block = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "n_hard": int(len(hard)),
        "auc": auc_lt(pos_d, neg_d),
        "tar": {str(f): tar_at_far(pos_d, neg_d, f) for f in FAR_POINTS},
        "far_at_tar95": far_at_tar(pos_d, neg_d, 0.95),
        "recall_at_10": recall_at_k(pos_d, neg_d, 10),
        "recall_at_20": recall_at_k(pos_d, neg_d, 20),
    }
    return block


def boot_indices(items: list[Item], rng: np.random.Generator) -> np.ndarray:
    by_person: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        by_person[item.person].append(index)
    persons = sorted(by_person)
    picked = rng.choice(len(persons), size=len(persons), replace=True)
    out: list[int] = []
    for p in picked:
        out.extend(by_person[persons[p]])
    return np.array(out, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", type=Path, required=True)
    parser.add_argument("--test10-crops", type=Path, required=True)
    parser.add_argument("--okc-crops", type=Path, help="OKC-DEN blind-sheet crops")
    parser.add_argument("--lal-annotations", type=Path, required=True)
    parser.add_argument("--lal-crops", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--only-source", nargs="+", help="restrict to these label sources")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    roots = {"test10": args.test10_crops, "lal-extra": args.lal_crops}
    if args.okc_crops is not None:
        roots["okc"] = args.okc_crops
    items = load_sheets(args.labels, roots)
    items += load_lal(args.lal_annotations, args.lal_crops)
    # One track can appear twice if two sources overlap; keep the first.
    seen, unique = set(), []
    for item in items:
        key = (item.source, item.clip, item.track)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    items = unique
    if args.only_source:
        items = [item for item in items if item.source in set(args.only_source)]
    print(f"{len(items)} tracks, {len({i.person for i in items})} identities", flush=True)

    cache = args.out / "features.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        keys = [tuple(row) for row in data["keys"]]
        expected = [(i.source, i.clip, i.track, str(p)) for i in items for p in i.crops]
        if keys == expected:
            features = {name: data[name] for name in data.files if name != "keys"}
            print("features from cache", flush=True)
        else:
            cache.unlink()
    if not cache.exists():
        tracks = [
            Tracklet(
                video_id=f"{item.source}/{item.clip}",
                track_id=item.track,
                person_id=item.person,
                team=item.team,
                crop_paths=item.crops,
            )
            for item in items
        ]
        features = _encode_crops(
            tracks,
            weights_path=args.weights,
            extra_checkpoint=None,
            device=args.device,
            batch_size=args.batch_size,
        )
        np.savez_compressed(cache, **features)
        print("features cached", flush=True)

    by_track: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (video_id, track_id, _) in enumerate(features["keys"]):
        by_track[(str(video_id), int(track_id))].append(index)

    report = {"n_tracks": len(items), "n_identities": len({i.person for i in items}), "views": {}}
    for view in VIEWS:
        vectors = features[view]
        weights = features["weights"]
        sims = {}
        for agg in AGGS:
            rows = []
            for item in items:
                idx = by_track[(f"{item.source}/{item.clip}", item.track)]
                sub, w = vectors[idx], weights[idx]
                rows.append(medoid(sub, w) if agg == "medoid" else trimmed_weighted_mean(sub, w))
            sims[agg] = np.stack(rows) @ np.stack(rows).T
        for agg in AGGS:
            pairs = pair_matrices(items, sims[agg])
            report["views"][f"{view}/{agg}"] = metric_block(
                pairs["pos"], pairs["neg"], pairs["hard"]
            )
        for source in sorted({item.source for item in items}):
            idx = [i for i, item in enumerate(items) if item.source == source]
            sub = [items[i] for i in idx]
            for agg in AGGS:
                pairs = pair_matrices(sub, sims[agg][np.ix_(idx, idx)])
                report.setdefault("by_source", {}).setdefault(source, {})[f"{view}/{agg}"] = (
                    metric_block(pairs["pos"], pairs["neg"], pairs["hard"])
                )

        # Paired identity bootstrap over the difference.
        diffs, aucs = [], {agg: [] for agg in AGGS}
        if args.boot > 0:
            rng = np.random.default_rng(20261130)
            for _ in range(args.boot):
                idx = boot_indices(items, rng)
                sub = [items[i] for i in idx]
                per = {}
                for agg in AGGS:
                    s = sims[agg][np.ix_(idx, idx)]
                    pairs = pair_matrices(sub, s)
                    block = metric_block(pairs["pos"], pairs["neg"], pairs["hard"])
                    per[agg] = block["auc"]
                    if block["auc"] is not None:
                        aucs[agg].append(block["auc"])
                if None not in per.values():
                    diffs.append(per["mean"] - per["medoid"])
        if diffs:
            diffs = np.array(diffs)
            report["views"][f"{view}/delta"] = {
                "mean_minus_medoid": float(np.mean(diffs)),
                "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                "p_le_0": float(np.mean(diffs <= 0)),
                "n_boot": int(len(diffs)),
            }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    lines = [
        "# Human tracklet calibration",
        "",
        f"- tracks: {report['n_tracks']}",
        f"- identities: {report['n_identities']}",
        "",
    ]
    for source, blocks in report.get("by_source", {}).items():
        lines.append(f"## source: {source}")
        lines.append("")
        lines.append("| view/agg | AUC | TAR@1e-2 | TAR@0.3 | n_pos | n_neg |")
        lines.append("|---|---|---|---|---|---|")
        for key, b in blocks.items():
            lines.append(
                f"| {key} | {b['auc']:.3f} | {b['tar']['0.01']['tar']:.3f} | "
                f"{b['tar']['0.3']['tar']:.3f} | {b['n_pos']} | {b['n_neg']} |"
            )
        lines.append("")
    for view in VIEWS:
        lines.append(f"## {view}")
        lines.append("")
        lines.append(
            "| agg | AUC | TAR@1e-2 | TAR@0.3 | FAR@TAR0.95 | R@10 | n_pos | n_neg | n_hard |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for agg in AGGS:
            b = report["views"][f"{view}/{agg}"]
            lines.append(
                f"| {agg} | {b['auc']:.3f} | {b['tar']['0.01']['tar']:.3f} | "
                f"{b['tar']['0.3']['tar']:.3f} | {b['far_at_tar95']['far']:.2f} | "
                f"{b['recall_at_10']:.3f} | {b['n_pos']} | {b['n_neg']} | {b['n_hard']} |"
            )
        d = report["views"].get(f"{view}/delta")
        if d:
            lines.append("")
            lines.append(
                f"ΔAUC (mean−medoid) = {d['mean_minus_medoid']:+.4f}, "
                f"95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], "
                f"P(Δ≤0) = {d['p_le_0']:.3f}"
            )
        lines.append("")
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
