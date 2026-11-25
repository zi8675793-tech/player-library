"""Export one machine-selected profile from a frozen Phase A gallery for evaluation."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from app.evaluation.golden_freeze import blind_inputs, contained, read_json, sha, write_json

Observation = tuple[int, tuple[float, ...], str]


def _verify_gallery(gallery: Path, expected_sha256: str) -> None:
    manifest = gallery / "artifact-hashes.json"
    if sha(manifest) != expected_sha256:
        raise ValueError("Phase A gallery fingerprint mismatch")
    files = read_json(manifest)
    required = {"summary.json", "replay-receipt.json", "segments.csv", "player-library.sqlite3"}
    if not required <= files.keys():
        raise ValueError("Phase A freeze lacks a required artifact")
    for name, expected in files.items():
        if sha(contained(gallery, name)) != expected:
            raise ValueError(f"Changed gallery artifact: {name}")


def _observations(
    database: Path, match_id: str, segments: dict[str, str]
) -> dict[str, list[Observation]]:
    by_clip: dict[str, list[Observation]] = defaultdict(list)
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        for sid, clip in segments.items():
            row = conn.execute(
                "SELECT segment_json FROM dual_stream_segments WHERE match_id=? AND segment_id=?",
                (match_id, sid),
            ).fetchone()
            if row is None:
                raise ValueError(f"Frozen segment has no observations: {sid}")
            segment = json.loads(row[0])
            if str(segment["video_id"]) != clip:
                raise ValueError(f"Frozen segment clip mismatch: {sid}")
            for obs in segment["observations"]:
                by_clip[clip].append(
                    (obs["frame_idx"], tuple(obs["bbox_xyxy"]), str(obs["local_track_id"]))
                )
    return by_clip


def _map_observations(raw_path: Path, machine_rows: Sequence[Observation]) -> set[tuple[int, str]]:
    wanted = {(frame, bbox) for frame, bbox, _ in machine_rows}
    if not wanted:
        return set()
    raw_ids = defaultdict(set)
    with raw_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["frame_idx"], tuple(row["bbox_xyxy"])
            if key in wanted:
                raw_ids[key].add(str(row["track_id"]))
    result = set()
    for frame, bbox, declared in machine_rows:
        ids = raw_ids.get((frame, bbox), set())
        if declared in ids:
            result.add((frame, declared))
        elif len(ids) == 1:
            # Stitching can reparent a raw observation under a different segment ID.
            result.add((frame, next(iter(ids))))
        else:
            raise ValueError(
                f"Observation has ambiguous or missing raw geometry: {raw_path}:{frame}"
            )
    return result


def prepare_player_tracking(
    gallery: Path,
    gallery_sha256: str,
    track_root: Path,
    profile_id: str,
    target: str,
    output: Path,
    *,
    clips: Sequence[str] = (),
    require_segment_number: bool = False,
) -> None:
    with blind_inputs():
        _verify_gallery(gallery, gallery_sha256)
        summary = read_json(gallery / "summary.json")
        receipt = read_json(gallery / "replay-receipt.json")
        scope = sorted(set(clips or summary["clip_ids"]))
        if not scope or not set(scope) <= set(summary["clip_ids"]):
            raise ValueError("Requested clips are outside the frozen gallery scope")
        profiles = {item["player_id"]: item for item in summary["gallery"]}
        if profile_id not in profiles:
            raise ValueError("Selected profile is absent from the frozen gallery")
        profile_number = profiles[profile_id]["profile_number"]
        if require_segment_number and profile_number is None:
            raise ValueError("The segment number experiment requires a numbered profile")
        with (gallery / "segments.csv").open(newline="") as stream:
            segments = {
                row["segment_id"]: row["clip_id"]
                for row in csv.DictReader(stream)
                if row["player_id"] == profile_id
                and row["clip_id"] in scope
                and (not require_segment_number or row["ocr_number"] == str(profile_number))
            }

        machine = _observations(gallery / "player-library.sqlite3", summary["match_id"], segments)
        clip_info, observations = {}, []
        for clip in scope:
            fingerprints = {r["path"]: r["sha256"] for r in receipt["source_clips"][clip]["inputs"]}
            meta_path = contained(track_root, f"{clip}/video_meta.json")
            raw_path = contained(track_root, f"{clip}/tracks.jsonl")
            for filename, path in (("video_meta.json", meta_path), ("tracks.jsonl", raw_path)):
                if sha(path) != fingerprints[f"track/{clip}/{filename}"]:
                    raise ValueError(f"Changed source artifact: {path}")
            meta = read_json(meta_path)
            clip_info[clip] = {key: meta[key] for key in ("fps", "frame_count")}
            observations.extend(
                {"clip_id": clip, "frame_idx": frame, "track_id": track}
                for frame, track in sorted(_map_observations(raw_path, machine.get(clip, [])))
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            output,
            {
                "match_id": summary["match_id"],
                "target": target,
                "clips": clip_info,
                "observations": observations,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--gallery-sha256", required=True)
    parser.add_argument("--track-root", type=Path, required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--clips", nargs="+", default=())
    parser.add_argument("--require-segment-number", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare_player_tracking(
        args.gallery,
        args.gallery_sha256,
        args.track_root,
        args.profile_id,
        args.target,
        args.out,
        clips=args.clips,
        require_segment_number=args.require_segment_number,
    )


if __name__ == "__main__":
    main()
