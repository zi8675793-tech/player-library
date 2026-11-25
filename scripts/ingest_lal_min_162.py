"""Ingest all 162 LAL-MIN machine evidence clips without opening labels.

Supports CPU, Apple Silicon MPS, and NVIDIA CUDA for EasyOCR and OSNet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from app.evaluation.golden_freeze import blind_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to data_lal_min root")
    parser.add_argument(
        "--videos", type=Path, required=True, help="Path to 20250501_LAL_MIN mp4 dir"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for evidence")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument(
        "--osnet-device",
        choices=("cpu", "mps", "cuda"),
        default=None,
        help="Device for OSNet appearance extraction (defaults to --device)",
    )
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Optional explicit clip IDs (defaults to all numeric track directories)",
    )
    args = parser.parse_args()
    if args.osnet_device is None:
        args.osnet_device = args.device
    with blind_inputs():
        run(args)


def bind_input(inputs_dir: Path, folder: Path, clip: str, video: Path) -> None:
    track_link = inputs_dir / "track" / clip
    video_link = inputs_dir / "video" / f"{clip}.mp4"
    for link, source in ((track_link, folder), (video_link, video)):
        if link.is_symlink():
            if link.resolve(strict=True) != source.resolve(strict=True):
                raise ValueError(f"Existing binding differs: {link}")
        else:
            link.symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())


def run(args: argparse.Namespace) -> None:
    import cv2
    import torch

    import run_real_batches as pipeline
    from app.storage.database import connect, transaction
    from app.storage.dual_stream import put_dual_stream_evidence
    from app.storage.repositories import Repository
    from app.workflows.incremental import _dual_stream_input

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "machine-input"
    for part in ("track", "video"):
        (inputs / part).mkdir(parents=True, exist_ok=True)
    crops = out / "crops"
    crops.mkdir(exist_ok=True)

    input_dir = args.data.resolve(strict=True) / "track"
    video_dir = args.videos.resolve(strict=True)

    discovered = sorted(
        (d.name for d in input_dir.iterdir() if d.name.isdecimal() and d.is_dir()), key=int
    )
    if args.clips is not None:
        if not set(args.clips) <= set(discovered) or len(set(args.clips)) != len(args.clips):
            raise ValueError("Requested clips must be unique and present in the source")
        clips = list(args.clips)
    else:
        clips = discovered

    inventory: dict[str, str] = {}
    for clip in clips:
        track_dir = input_dir / clip
        meta = json.loads((track_dir / "video_meta.json").read_text())
        video = video_dir / Path(meta["input_path"]).name
        if not video.is_file() and clip == "1" and video.name == "1.mp4":
            [video] = video_dir.glob("1_*.mp4")
        if not video.is_file():
            raise FileNotFoundError(video)
        capture = cv2.VideoCapture(str(video))
        try:
            dimensions = (
                capture.get(cv2.CAP_PROP_FPS),
                capture.get(cv2.CAP_PROP_FRAME_COUNT),
                capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            )
            if not capture.isOpened() or dimensions != tuple(
                meta[key] for key in ("fps", "frame_count", "width", "height")
            ):
                raise ValueError(f"Video metadata does not match {clip}: {dimensions}")
        finally:
            capture.release()
        bind_input(inputs, track_dir, clip, video)
        inventory[clip] = str(video)

    config = {
        "clips": clips,
        "video_paths": inventory,
        "ocr_device": args.device,
        "osnet_device": args.osnet_device,
        "extra_original_videos": sorted(
            p.name for p in video_dir.glob("*.mp4") if str(p) not in inventory.values()
        ),
        "excluded_track_dirs": sorted(
            p.name for p in input_dir.iterdir() if p.is_dir() and p.name not in clips
        ),
    }
    config_path = out / "run-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing run configuration differs")
    if not config_path.exists():
        pipeline.dump(out, config_path.name, config)

    # Record current source code SHA-256 fingerprints
    root = Path(__file__).resolve().parent.parent
    src_files = sorted(
        [
            p
            for p in (root / "app").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        ]
    )
    src_files.append(root / "run_real_batches.py")
    src_hashes = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in src_files
    }
    fp_path = out / "source-fingerprints.json"
    if not fp_path.exists():
        pipeline.dump(out, fp_path.name, {"source_sha256": src_hashes})

    print(
        json.dumps(
            {
                "stage": "input_ready",
                "clips": len(clips),
                "ocr_device": args.device,
                "osnet_device": args.osnet_device,
                "unpaired_videos": config["extra_original_videos"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    pipeline.INPUT = inputs
    torch.set_num_threads(min(8, torch.get_num_threads()))
    appearance_cache: dict = {}
    ocr_cache: dict = {}
    appearance = pipeline.make_cached_appearance(
        pipeline.AppearanceExtractor(device=args.osnet_device), appearance_cache
    )
    jersey = pipeline.CachedJerseyExtractor(ocr_cache)
    if args.device == "mps":
        import easyocr

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        jersey.reader = easyocr.Reader(
            ["en"], gpu="mps", download_enabled=args.allow_download, verbose=False
        )
    elif args.device == "cuda":
        import easyocr

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        jersey.reader = easyocr.Reader(
            ["en"], gpu=True, download_enabled=args.allow_download, verbose=False
        )
    else:
        import easyocr

        jersey.reader = easyocr.Reader(
            ["en"], gpu=False, download_enabled=args.allow_download, verbose=False
        )

    extractor = pipeline.DualStreamExtractor(
        crops, jersey_extractor=jersey, appearance_extractor=appearance
    )
    db = connect(out / "machine-evidence.sqlite3")
    match_id = "20250501_LAL_MIN"
    repo = Repository(db)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS experiment_ingested "
            "(clip TEXT PRIMARY KEY, revision INTEGER NOT NULL, manifest_sha256 TEXT NOT NULL)"
        )
        finished = {
            clip: digest
            for clip, digest in db.execute("SELECT clip, manifest_sha256 FROM experiment_ingested")
        }
        for clip, digest in finished.items():
            if pipeline.sha256(out / f"input-{clip}.json") != digest:
                raise ValueError(f"Completed clip manifest changed: {clip}")
        for count, clip in enumerate(clips, 1):
            if clip in finished:
                continue
            started = time.monotonic()
            print(
                json.dumps({"stage": "extracting", "progress": [count, len(clips)], "clip": clip}),
                flush=True,
            )
            segments, manifest = pipeline.load_clip(
                clip, out, crops, appearance_extractor=appearance, jersey_extractor=jersey
            )
            hashes, fingerprint = _dual_stream_input(segments, extractor)
            features = tuple(extractor.extract(segment) for segment in segments)
            with transaction(db):
                repo.ensure_match(match_id)
                revision = repo.revision(match_id)
                put_dual_stream_evidence(db, match_id, segments, features, hashes)
                repo.advance_revision(
                    match_id,
                    revision,
                    actor="automatic",
                    reason="lal_min_machine_ingestion",
                    changes={
                        "clip": clip,
                        "input_fingerprint": fingerprint,
                        "segments": len(segments),
                    },
                )
                db.execute(
                    "INSERT INTO experiment_ingested VALUES (?,?,?)",
                    (clip, revision + 1, pipeline.sha256(out / f"input-{clip}.json")),
                )
            appearance_cache.clear()
            ocr_cache.clear()
            print(
                json.dumps(
                    {
                        "stage": "ingested",
                        "progress": [count, len(clips)],
                        "clip": clip,
                        "segments": len(segments),
                        "observations": manifest["observations"],
                        "elapsed_s": round(time.monotonic() - started, 2),
                    }
                ),
                flush=True,
            )
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Machine database integrity checks failed")
        print(json.dumps({"stage": "ingestion_complete", "clips": len(clips)}), flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    main()
