"""L1a coarse semantics: match-level team palette and player/referee split.

This first slice deliberately reuses the existing crop torso-palette classifier
instead of introducing a new clustering dependency.  It reads one immutable
segment per row, samples crops from the segment's observations, and returns a
sidecar label map; nothing is written back into the L0 ledger and no matcher
parameter is touched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.role_team import (
    SemanticTrackletPrediction,
    TeamPaletteModel,
    calibrate_team_palettes,
    classify_corpus_roles_and_teams_from_descriptors,
    extract_torso_descriptor,
)


@dataclass(frozen=True)
class L1aResult:
    predictions: dict[str, SemanticTrackletPrediction]
    descriptor_counts: dict[str, int]
    missing_crops: int
    palette: TeamPaletteModel | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "segments": len(self.predictions),
            "segments_with_descriptors": sum(
                count > 0 for count in self.descriptor_counts.values()
            ),
            "missing_crops": self.missing_crops,
            "palette": None
            if self.palette is None
            else {
                "labels": list(self.palette.labels),
                "centers_lab": [list(center) for center in self.palette.centers_lab],
                "inter_team_distance": self.palette.inter_team_distance,
            },
        }


def sample_observations(segment: Mapping[str, Any], limit: int) -> tuple[Mapping[str, Any], ...]:
    """Spread samples across the whole segment rather than only its first frames."""
    observations = list(segment.get("observations") or ())
    return tuple(_evenly(observations, limit))


def _evenly(items: Sequence[Any], limit: int) -> list[Any]:
    if limit <= 0 or len(items) <= limit:
        return list(items)
    indices = np.linspace(0, len(items) - 1, num=limit).round().astype(int)
    return [items[int(index)] for index in sorted(set(indices.tolist()))]


def crop_path(root: str | Path, video_id: str, track_id: int, frame_idx: int) -> Path:
    return (
        Path(root) / str(video_id) / "samples" / f"T{int(track_id):05d}-F{int(frame_idx):06d}.png"
    )


_CROP_NAME = re.compile(r"^T(\d+)-F(\d+)\.png$")


def _list_track_crops(root: str | Path, video_id: str, track_id: int) -> list[tuple[int, Path]]:
    """Return only crops actually written for this track, sorted by frame."""
    directory = Path(root) / str(video_id) / "samples"
    if not directory.is_dir():
        return []
    prefix = f"T{int(track_id):05d}-F"
    items = []
    for path in directory.iterdir():
        match = _CROP_NAME.fullmatch(path.name)
        if match is None or not path.name.startswith(prefix):
            continue
        items.append((int(match.group(2)), path))
    items.sort(key=lambda item: item[0])
    return items


def _sample_crop_paths(
    segment: Mapping[str, Any],
    crops_root: str | Path,
    limit: int,
    list_crops: Callable[[str, int], Sequence[tuple[int, Path]]] | None,
) -> list[Path]:
    video_id = str(segment["video_id"])
    track_id = int(segment["local_track_id"])
    lister = list_crops or _list_track_crops
    listed = list(lister(video_id, track_id))
    if listed:
        start = int(segment.get("start_frame", 0))
        end = int(segment.get("end_frame", 10**9))
        inside = [path for frame, path in listed if start <= frame <= end]
        return _evenly(inside, limit)
    # Fall back to reconstructing expected names; callers count these as missing.
    return [
        crop_path(crops_root, video_id, track_id, int(observation["frame_idx"]))
        for observation in sample_observations(segment, limit)
    ]


def _collect_chunk(
    payload: tuple[dict[str, Mapping[str, Any]], str, int],
) -> tuple[dict[str, list[Any]], int]:
    segments, crops_root, samples_per_segment = payload
    return collect_descriptors(
        segments,
        crops_root,
        samples_per_segment=samples_per_segment,
        workers=1,
    )


def collect_descriptors(
    segments: Mapping[str, Mapping[str, Any]],
    crops_root: str | Path,
    *,
    samples_per_segment: int = 6,
    read_image: Callable[[str], np.ndarray | None] | None = None,
    list_crops: Callable[[str, int], Sequence[tuple[int, Path]]] | None = None,
    workers: int = 1,
) -> tuple[dict[str, list[Any]], int]:
    """Read sampled crops and turn them into torso descriptors.

    ``workers > 1`` splits segments into deterministic chunks for CPU-bound
    descriptor extraction, then merges before palette calibration so A/B labels
    are still calibrated on the whole match.
    """
    if workers > 1 and read_image is None and list_crops is None and len(segments) > 1:
        ordered = sorted(segments)
        chunks = [ordered[index::workers] for index in range(workers)]
        payloads = [
            ({sid: segments[sid] for sid in chunk}, str(crops_root), samples_per_segment)
            for chunk in chunks
            if chunk
        ]
        descriptors: dict[str, list[Any]] = {}
        missing = 0
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as pool:
            for part, part_missing in pool.map(_collect_chunk, payloads):
                descriptors.update(part)
                missing += part_missing
        return descriptors, missing

    reader = read_image or (lambda path: cv2.imread(path))
    descriptors: dict[str, list[Any]] = {}
    missing = 0
    cache: dict[tuple[str, int], list[tuple[int, Path]]] = {}

    def lister(video_id: str, track_id: int) -> Sequence[tuple[int, Path]]:
        key = (video_id, track_id)
        if key not in cache:
            cache[key] = _list_track_crops(crops_root, video_id, track_id)
        return cache[key]

    for segment_id in sorted(segments):
        segment = segments[segment_id]
        descs = []
        for path in _sample_crop_paths(
            segment, crops_root, samples_per_segment, list_crops or lister
        ):
            image = reader(str(path))
            if image is None or getattr(image, "size", 0) == 0:
                missing += 1
                continue
            descriptor = extract_torso_descriptor(image)
            if descriptor is not None:
                descs.append(descriptor)
        descriptors[segment_id] = descs
    return descriptors, missing


def predict_l1a(
    segments: Mapping[str, Mapping[str, Any]],
    crops_root: str | Path,
    *,
    samples_per_segment: int = 6,
    read_image: Callable[[str], np.ndarray | None] | None = None,
    team_labels: tuple[str, str] = ("TEAM_A", "TEAM_B"),
    workers: int = 1,
) -> L1aResult:
    descriptors, missing = collect_descriptors(
        segments,
        crops_root,
        samples_per_segment=samples_per_segment,
        read_image=read_image,
        workers=workers,
    )
    all_descriptors = [item for sid in sorted(descriptors) for item in descriptors[sid]]
    palette = calibrate_team_palettes(all_descriptors, team_labels=team_labels)
    predictions = classify_corpus_roles_and_teams_from_descriptors(
        descriptors, team_labels=team_labels
    )
    return L1aResult(
        predictions=predictions,
        descriptor_counts={sid: len(items) for sid, items in descriptors.items()},
        missing_crops=missing,
        palette=palette,
    )


def load_segments(connection, match_id: str) -> dict[str, dict[str, Any]]:
    rows = connection.execute(
        "SELECT segment_id,segment_json FROM dual_stream_segments WHERE match_id=? "
        "ORDER BY segment_id",
        (match_id,),
    )
    return {row[0]: json.loads(row[1]) for row in rows}
