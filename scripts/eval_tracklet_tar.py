"""Tracklet-level TAR@FAR for the four P0 representation combinations.

P0 gate: before changing the representation layer, measure medoid vs quality
weighted mean on the 768 semantic view and the 512 metric view, at tracklet
granularity.  Image-level numbers are not a substitute: the same backbone
reports 0.74 image-level and 0.95 tracklet-level same-team AUC, and only the
tracklet number decides candidate thresholds.

Two input modes share one pair/metric implementation:

* ``crops``: read per-track crops (``<video>/samples/T00005-F000231.png``) and
  encode them with the frozen backbone plus the 512 projection head.
* ``npy``: reuse precomputed ``raw768.npy`` / ``full512.npy`` plus
  ``samples.json`` / ``manifest.jsonl`` (the training-side layout), so the same
  table can be reproduced without re-encoding.

Labels are used only after embeddings are frozen; nothing here feeds a
decision path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

IMAGE_SIZE = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FAR_POINTS = (1e-3, 1e-2, 0.1, 0.3)
RECALL_K = (10, 20)


@dataclass(frozen=True)
class Tracklet:
    video_id: str
    track_id: int
    person_id: str
    team: str
    crop_paths: tuple[Path, ...]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, 1e-12)


def auc_lt(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1)
    rank_pos = ranks[: len(pos)].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float(1.0 - (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tar_at_far(pos: np.ndarray, neg: np.ndarray, far: float) -> dict[str, float] | None:
    """TAR at a threshold whose empirical FAR on negatives does not exceed ``far``."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return None
    allowed = max(int(math.floor(far * len(neg))), 1)
    threshold = float(neg[min(allowed, len(neg)) - 1])
    return {
        "far": far,
        "threshold": threshold,
        "tar": float(np.mean(pos <= threshold)),
        "empirical_far": float(np.mean(neg <= threshold)),
    }


def far_at_tar(pos: np.ndarray, neg: np.ndarray, target: float) -> dict[str, float] | None:
    """Threshold that reaches ``target`` TAR, and the FAR it costs (recall-first)."""
    pos = np.sort(np.asarray(pos, dtype=np.float64))
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    index = min(max(int(math.ceil(target * len(pos))) - 1, 0), len(pos) - 1)
    threshold = float(pos[index])
    return {
        "target_tar": target,
        "threshold": threshold,
        "achieved_tar": float(np.mean(pos <= threshold)),
        "far": float(np.mean(neg <= threshold)),
    }


def recall_at_k(pos: np.ndarray, neg: np.ndarray, k: int) -> float | None:
    """Share of positives that rank inside the top-k of a mixed candidate list."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0:
        return None
    closer = np.searchsorted(np.sort(neg), pos, side="left")
    return float(np.mean(closer < k))


def image_quality_and_weight(image: np.ndarray) -> tuple[float, float]:
    from app.features.jersey_number import assess_image_quality

    quality = assess_image_quality(image)
    if quality <= 0:
        return 0.0, 0.0
    height, width = image.shape[:2]
    aspect = height / max(width, 1)
    aspect_weight = float(np.exp(-((aspect - 2.0) ** 2) / 2.0))
    scale_weight = float((height * width / 25000.0) ** 1.5)
    return quality, max((quality**1.5) * aspect_weight * scale_weight, 1e-4)


def medoid(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    vectors = _normalize(vectors)
    sims = vectors @ (weights @ vectors)
    return vectors[int(np.argmax(sims))]


def trimmed_weighted_mean(
    vectors: np.ndarray, weights: np.ndarray, trim: float = 0.1
) -> np.ndarray:
    """Quality-weighted mean after dropping the worst ``trim`` share of crops."""
    if len(vectors) < 3:
        return medoid(vectors, weights)
    keep = np.argsort(weights)[int(np.floor(trim * len(vectors))) :]
    if len(keep) == 0:
        keep = np.arange(len(vectors))
    mean = (vectors[keep] * weights[keep, None]).sum(0)
    return mean / max(float(np.linalg.norm(mean)), 1e-12)


def _load_rgb(path: Path) -> np.ndarray | None:
    from PIL import Image

    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    except OSError:
        return None
    return rgb


def _encode_crops(
    tracks: list[Tracklet],
    *,
    weights_path: Path,
    extra_checkpoint: Path | None,
    device: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Return per-crop 768 / 512-base (+ optional 512-ft) vectors and weights."""
    import torch
    from torch import nn

    from app.features.models.vit_dinov3 import DINOv3ViTB16

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.").removeprefix("model.")
        cleaned[key] = value
    backbone = DINOv3ViTB16()
    backbone.load_state_dict({k: v for k, v in cleaned.items() if k in backbone.state_dict()})
    backbone = backbone.to(device).eval()

    fc = nn.Linear(768, 512)
    fc.load_state_dict({"weight": cleaned["fc.0.weight"], "bias": cleaned["fc.0.bias"]})
    bn = nn.BatchNorm1d(512)
    bn.load_state_dict({k[5:]: v for k, v in cleaned.items() if k.startswith("fc.1.")})
    fc, bn = fc.to(device).eval(), bn.to(device).eval()

    extra_fc = extra_bn = None
    if extra_checkpoint is not None:
        extra = torch.load(extra_checkpoint, map_location="cpu", weights_only=False)
        backbone.load_state_dict(extra["backbone"], strict=False)
        backbone = backbone.to(device).eval()
        extra_fc = nn.Linear(768, 512)
        extra_fc.load_state_dict(extra["fc0"])
        extra_bn = nn.BatchNorm1d(512)
        extra_bn.load_state_dict(extra["bn"])
        extra_fc, extra_bn = extra_fc.to(device).eval(), extra_bn.to(device).eval()

    records = []
    for track in tracks:
        for crop_path in track.crop_paths:
            rgb = _load_rgb(crop_path)
            if rgb is None:
                continue
            quality, weight = image_quality_and_weight(rgb)
            if quality <= 0:
                continue
            records.append((track, crop_path, rgb, weight))
    if not records:
        raise SystemExit("No usable crops after the quality gate")

    raw_parts, base_parts, extra_parts, weight_parts = [], [], [], []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        batch = np.stack([_preprocess(rgb) for _, _, rgb, _ in chunk])
        tensor = torch.from_numpy(batch).to(device)
        with torch.inference_mode():
            raw = backbone(tensor).float()
            base = bn(fc(raw.float())).float()
            extra_vec = extra_bn(extra_fc(raw.float())).float() if extra_fc is not None else None
        raw_parts.append(raw.cpu().numpy())
        base_parts.append(base.cpu().numpy())
        if extra_vec is not None:
            extra_parts.append(extra_vec.cpu().numpy())
        weight_parts.append(np.array([w for *_, w in chunk], dtype=np.float64))
        print(f"encoded {min(start + batch_size, len(records))}/{len(records)}", flush=True)

    keys = [(track.video_id, track.track_id, str(crop_path)) for track, crop_path, _, _ in records]
    out = {
        "keys": np.array(keys, dtype=object),
        "raw768": _normalize(np.concatenate(raw_parts)),
        "base512": _normalize(np.concatenate(base_parts)),
        "weights": np.concatenate(weight_parts),
    }
    if extra_parts:
        out["ft512"] = _normalize(np.concatenate(extra_parts))
    return out


def _preprocess(rgb: np.ndarray) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(array, (2, 0, 1))


def _collect_crops(
    annotations: Path,
    crops_root: Path,
    track_glob: str,
) -> list[Tracklet]:
    rows = list(csv.DictReader(annotations.open()))
    grouped: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        key = (row["video_id"], int(row["track_id"]))
        entry = grouped.setdefault(key, {"person": "", "team": ""})
        entry["person"] = row.get("person_gt_id") or entry["person"]
        entry["team"] = row.get("team") or entry["team"]
    tracks = []
    for (video_id, track_id), meta in sorted(grouped.items()):
        pattern = track_glob.format(track=track_id)
        paths = tuple(sorted((crops_root / video_id / "samples").glob(pattern)))
        if not paths:
            raise SystemExit(f"missing crops for video={video_id} track={track_id}")
        tracks.append(
            Tracklet(
                video_id=video_id,
                track_id=track_id,
                person_id=meta["person"],
                team=meta["team"],
                crop_paths=paths,
            )
        )
    return tracks


def _collect_precomputed(
    samples_path: Path,
    manifest_path: Path,
    views: dict[str, Path],
    matches: set[str] | None = None,
) -> tuple[list[Tracklet], dict[str, np.ndarray]]:
    """Rebuild tracklets from the training-side ``samples.json`` + ``manifest.jsonl``."""
    samples = json.loads(samples_path.read_text())
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    if matches:
        keep = [i for i, sample in enumerate(samples) if str(sample["match_id"]) in matches]
        samples = [samples[i] for i in keep]
    track_index: dict[tuple[str, str, str], int] = {}
    tracks: dict[int, Tracklet] = {}
    keys = np.empty((len(samples), 3), dtype=object)
    for position, sample in enumerate(samples):
        key = (str(sample["match_id"]), str(sample["clip_id"]), str(sample["track_id"]))
        if key not in track_index:
            index = len(track_index)
            track_index[key] = index
            row = rows[int(sample["segment"])]
            tracks[index] = Tracklet(
                video_id=f"{key[0]}:{key[1]}",
                track_id=index,
                person_id=str(sample["player_id"]),
                team=str(row.get("team") or ""),
                crop_paths=(),
            )
        keys[position] = (tracks[track_index[key]].video_id, track_index[key], str(position))
    ordered = [tracks[index] for index in range(len(tracks))]
    features = {"keys": keys, "weights": np.ones(len(samples), dtype=np.float64)}
    for name, path in views.items():
        matrix = np.load(path)
        if matches:
            matrix = matrix[keep]
        features[name] = _normalize(matrix.astype(np.float64))
    return ordered, features


def _aggregate_tracks(
    tracks: list[Tracklet],
    features: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    by_track: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (video_id, track_id, _) in enumerate(features["keys"]):
        by_track[(str(video_id), int(track_id))].append(index)

    views = {
        name: features[name]
        for name in ("raw768", "base512", "head512", "ft512")
        if name in features
    }
    result: dict[str, dict[str, np.ndarray]] = {}
    for view, matrix in views.items():
        per_agg: dict[str, list[np.ndarray]] = {"medoid": [], "mean": []}
        for track in tracks:
            indices = by_track[(track.video_id, track.track_id)]
            if not indices:
                raise SystemExit(f"no features for {track.video_id}/{track.track_id}")
            vectors = matrix[indices]
            weights = features["weights"][indices]
            per_agg["medoid"].append(medoid(vectors, weights))
            per_agg["mean"].append(trimmed_weighted_mean(vectors, weights))
        result[view] = {agg: _normalize(np.stack(vals)) for agg, vals in per_agg.items()}
    return result


def _pair_metrics(
    embeddings: dict[str, np.ndarray],
    tracks: list[Tracklet],
) -> dict:
    persons = np.array([track.person_id for track in tracks])
    teams = np.array([track.team for track in tracks])
    videos = np.array([track.video_id for track in tracks])

    out = {}
    for view, per_agg in embeddings.items():
        out[view] = {}
        for agg, matrix in per_agg.items():
            distance = 1.0 - matrix @ matrix.T
            iu = np.triu_indices(len(tracks), 1)
            d = distance[iu]
            same = persons[iu[0]] == persons[iu[1]]
            same_team = (teams[iu[0]] == teams[iu[1]]) & (teams[iu[0]] != "")
            same_clip = videos[iu[0]] == videos[iu[1]]

            pos = d[same]
            neg_all = d[~same]
            neg_same_team = d[~same & same_team]
            neg_hard = d[~same & same_team & same_clip]
            pos_cross = d[same & ~same_clip]
            neg_cross_team = d[~same & same_team & ~same_clip]

            entry = {
                "n_pos": int(len(pos)),
                "n_neg_all": int(len(neg_all)),
                "n_neg_same_team": int(len(neg_same_team)),
                "n_neg_hard": int(len(neg_hard)),
                "auc_all": auc_lt(pos, neg_all),
                "auc_same_team": auc_lt(pos, neg_same_team),
                "auc_hard": auc_lt(pos, neg_hard),
                "auc_cross_team": auc_lt(pos_cross, neg_cross_team),
                "n_pos_cross": int(len(pos_cross)),
                "n_neg_cross_team": int(len(neg_cross_team)),
                "tar_cross_team": [
                    tar_at_far(pos_cross, neg_cross_team, far) for far in FAR_POINTS
                ],
                "tar_all": [tar_at_far(pos, neg_all, far) for far in FAR_POINTS],
                "tar_same_team": [tar_at_far(pos, neg_same_team, far) for far in FAR_POINTS],
                "tar_hard": [tar_at_far(pos, neg_hard, far) for far in FAR_POINTS],
                "recall_hard": {k: recall_at_k(pos, neg_hard, k) for k in RECALL_K},
                "tar95_cross_team": far_at_tar(pos_cross, neg_cross_team, 0.95),
                "tar95_all": far_at_tar(pos, neg_all, 0.95),
            }
            out[view][agg] = entry
    return out


def _fmt(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _markdown(summary: dict, n_tracks: int, n_crops: int, label: str) -> str:
    lines = [
        "# Tracklet TAR@FAR — P0 representation gate",
        "",
        f"- Label set: `{label}`",
        f"- Tracklets: {n_tracks}; usable crops: {n_crops}",
        "- Positives: same person, different tracklet. Hard negatives: same clip, "
        "same team, different person. Same-team negatives pool all clips.",
        "- TAR is read at the largest threshold whose empirical FAR stays within the budget; "
        f"FAR points {', '.join(f'{f:g}' for f in FAR_POINTS)}.",
        "",
        "| view | aggregation | AUC all | AUC same-team | AUC hard | AUC cross | "
        "TAR@1e-2 cross-team | TAR@1e-3 hard | TAR@1e-2 hard | Recall@10 hard |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for view in ("raw768", "base512", "head512", "ft512"):
        if view not in summary:
            continue
        for agg in ("medoid", "mean"):
            entry = summary[view][agg]
            tar_hard = {item["far"]: item for item in entry["tar_hard"] if item}
            tar_cross = {item["far"]: item for item in entry["tar_cross_team"] if item}
            lines.append(
                "| {view} | {agg} | {auc_all} | {auc_team} | {auc_hard} | {auc_cross} | "
                "{t0} | {t1} | {t2} | {recall} |".format(
                    view=view,
                    agg=agg,
                    auc_all=_fmt(entry["auc_all"]),
                    auc_team=_fmt(entry["auc_same_team"]),
                    auc_hard=_fmt(entry["auc_hard"]),
                    auc_cross=_fmt(entry["auc_cross_team"]),
                    t0=_fmt(tar_cross.get(1e-2, {}).get("tar")),
                    t1=_fmt(tar_hard.get(1e-3, {}).get("tar")),
                    t2=_fmt(tar_hard.get(1e-2, {}).get("tar")),
                    recall=_fmt(entry["recall_hard"].get(10)),
                )
            )
    lines.extend(
        [
            "",
            "## Recall-first candidate threshold (cross-clip, same team)",
            "",
            "| view | aggregation | TAR@1e-2 | TAR@0.1 | TAR@0.3 | threshold@TAR0.95 | FAR@TAR0.95 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for view in ("raw768", "base512", "head512", "ft512"):
        if view not in summary:
            continue
        for agg in ("medoid", "mean"):
            entry = summary[view][agg]
            tar = {item["far"]: item for item in entry["tar_cross_team"] if item}
            cal = entry["tar95_cross_team"]
            lines.append(
                "| {view} | {agg} | {t002} | {t01} | {t03} | {th} | {far} |".format(
                    view=view,
                    agg=agg,
                    t002=_fmt(tar.get(1e-2, {}).get("tar")),
                    t01=_fmt(tar.get(0.1, {}).get("tar")),
                    t03=_fmt(tar.get(0.3, {}).get("tar")),
                    th=_fmt(cal["threshold"]) if cal else "—",
                    far=_fmt(cal["far"]) if cal else "—",
                )
            )
    lines.extend(
        [
            "",
            "## Pair counts",
            "",
            f"- positives: {summary[next(iter(summary))]['medoid']['n_pos']}",
            f"- same-team negatives: {summary[next(iter(summary))]['medoid']['n_neg_same_team']}",
            f"- hard negatives (same clip + same team): "
            f"{summary[next(iter(summary))]['medoid']['n_neg_hard']}",
            "",
            "`ft512` is the fine-tuned backbone reference only; the plan keeps the "
            "frozen backbone and the 512 head, so P1 thresholds must come from "
            "`raw768` / `base512`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--crops-root", type=Path)
    parser.add_argument("--track-glob", default="T{track:05d}-F*.png")
    parser.add_argument("--samples", type=Path, help="precomputed mode: samples.json")
    parser.add_argument("--manifest", type=Path, help="precomputed mode: manifest.jsonl")
    parser.add_argument("--raw-npy", type=Path, help="precomputed mode: raw768.npy")
    parser.add_argument("--base-npy", type=Path, help="precomputed mode: zero-shot fc512.npy")
    parser.add_argument("--head-npy", type=Path, help="precomputed mode: head-only 512.npy")
    parser.add_argument("--full-npy", type=Path, help="precomputed mode: fine-tuned 512.npy")
    parser.add_argument("--matches", default="", help="comma-separated match ids to keep")
    parser.add_argument("--weights", type=Path, default=PROJECT / "models/model.pth.tar-60")
    parser.add_argument("--extra-checkpoint", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--cache", type=Path, help="write/read per-crop features npz")
    args = parser.parse_args()

    if args.samples is not None:
        if not (args.manifest and args.raw_npy):
            raise SystemExit("precomputed mode needs --manifest and --raw-npy")
        views = {"raw768": args.raw_npy}
        for name, path in (
            ("base512", args.base_npy),
            ("head512", args.head_npy),
            ("ft512", args.full_npy),
        ):
            if path is not None:
                views[name] = path
        matches = {item.strip() for item in args.matches.split(",") if item.strip()}
        tracks, features = _collect_precomputed(args.samples, args.manifest, views, matches or None)
        label = args.label or args.samples.parent.name
        cache = None
    else:
        if not (args.annotations and args.crops_root):
            raise SystemExit("crop mode needs --annotations and --crops-root")
        tracks = _collect_crops(args.annotations, args.crops_root, args.track_glob)
        label = args.label or args.annotations.parent.name
        cache = args.cache
        if cache and cache.exists():
            cached = np.load(cache, allow_pickle=True)
            features = {key: cached[key] for key in cached.files}
            print(f"loaded cached features from {cache}", flush=True)
        else:
            features = _encode_crops(
                tracks,
                weights_path=args.weights,
                extra_checkpoint=args.extra_checkpoint,
                device=args.device,
                batch_size=args.batch_size,
            )
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, **features)

    embeddings = _aggregate_tracks(tracks, features)
    summary = _pair_metrics(embeddings, tracks)
    payload = {
        "label": label,
        "n_tracks": len(tracks),
        "n_crops": int(len(features["weights"])),
        "views": sorted(embeddings),
        "metrics": summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tracklet_tar.json").write_text(json.dumps(payload, indent=2))
    (args.out / "report.md").write_text(
        _markdown(summary, len(tracks), len(features["weights"]), payload["label"])
    )
    print(_markdown(summary, len(tracks), len(features["weights"]), payload["label"]))


if __name__ == "__main__":
    main()
