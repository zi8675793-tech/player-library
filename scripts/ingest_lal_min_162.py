"""Ingest all 162 LAL-MIN machine evidence clips without opening labels.

Supports CPU, Apple Silicon MPS, and NVIDIA CUDA for EasyOCR and OSNet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from app.evaluation.golden_freeze import blind_inputs
from app.features.arm_config import parse_args_with_arm, write_manifest
from app.features.backend_defaults import add_feature_backend_arguments
from app.features.jersey_team import MatchTeamModel, update_match_team_model
from app.features.run_profile import canonical_profile
from app.features.switch_arbiter import SwitchPolicy

ENTRY = "scripts/ingest_lal_min_162.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        default=None,
        metavar="NAME",
        help=(
            "Run a pinned arm from configs/arms/<name>.yaml: the YAML supplies every "
            "behaviour switch and the run environment; only runtime paths may accompany "
            "it. Without --arm the explicit flags below keep working unchanged."
        ),
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to data_lal_min root")
    parser.add_argument(
        "--videos", type=Path, required=True, help="Path to 20250501_LAL_MIN mp4 dir"
    )
    parser.add_argument("--match-id", default="20250501_LAL_MIN")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for evidence")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument(
        "--osnet-device",
        choices=("cpu", "mps", "cuda"),
        default=None,
        help="Device for appearance extraction (defaults to --device)",
    )
    add_feature_backend_arguments(parser)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument(
        "--defer-identity-oscillation",
        action="store_true",
        help=(
            "Opt-in R3 admission: defer whole tracks whose strong OCR timeline "
            "(conf>=0.85, non-confusable pair) alternates >=2 times; default off"
        ),
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Optional explicit clip IDs (defaults to all numeric track directories)",
    )
    parser.add_argument(
        "--strict-switch-policy",
        action="store_true",
        help="Route split candidates through SwitchPolicy before writing segments",
    )
    parser.add_argument(
        "--consistency-gate",
        action="store_true",
        help=(
            "Report-only consistency analysis of every source segment "
            "(including an uncut track); persist drift/team/jersey audits; default off"
        ),
    )
    parser.add_argument(
        "--cross-clip-team-model",
        action="store_true",
        help=(
            "Learn one match team model across clips and pass it to later clips; "
            "opt-in because it also changes pre-L1a stitch verification"
        ),
    )
    parser.add_argument(
        "--stitch-after-l1a",
        action="store_true",
        help=(
            "Re-arbitrate standalone short tracks after L1a segment semantics; "
            "requires --cross-clip-team-model to have team evidence"
        ),
    )
    parser.add_argument(
        "--number-timeline-rescue",
        action="store_true",
        help=(
            "Opt-in rescue: when a long track produces no change point, run an "
            "independent PARSeq number timeline and emit a candidate on a stable "
            "number-region change"
        ),
    )
    parser.add_argument(
        "--number-timeline-weights",
        type=Path,
        default=None,
        help="Optional PARSeq weights for the number-timeline rescue",
    )
    parser.add_argument(
        "--team-model-path",
        type=Path,
        default=None,
        help=(
            "Optional MatchTeamModel JSON to seed a shard; used when splitting a "
            "long sequential ingest into parallel shards"
        ),
    )
    parser.add_argument(
        "--number-timeline-device",
        choices=("cpu", "mps", "cuda"),
        default=None,
        help="Device for the number-timeline rescue (defaults to --device)",
    )
    parser.add_argument(
        "--state-aware-team-rules",
        action="store_true",
        help=(
            "Opt-in: record that matching must consume L0 team State/reliability. "
            "This entry writes machine evidence; the canonical profile carries the "
            "same switch to IncrementalMatcher, default off"
        ),
    )
    return parser


def main() -> None:
    args, _manifest = parse_args_with_arm(build_parser(), sys.argv[1:], ENTRY)
    if args.osnet_device is None:
        args.osnet_device = args.device
    if getattr(args, "arm_clips", None) and args.clips is None:
        args.clips = list(args.arm_clips)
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

    ocr_config = {}
    profile = canonical_profile()
    if args.ocr_backend == "ebqwen":
        pipeline.validate_bf16_device(args.device)
        ocr_config["ocr_model"] = pipeline.ebqwen_model_record(args.ocr_weights_path)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "machine-input"
    for part in ("track", "video"):
        (inputs / part).mkdir(parents=True, exist_ok=True)
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    arm_manifest = getattr(args, "arm_manifest", None)
    if arm_manifest is not None:
        # Generated from the parsed namespace, never copied from a previous run.
        write_manifest(out / "arm-manifest.json", arm_manifest)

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
        "match_id": args.match_id,
        **({"arm": args.arm} if args.arm else {}),
        "clips": clips,
        "video_paths": inventory,
        "ocr_device": args.device,
        "osnet_device": args.osnet_device,
        "appearance_backend": args.appearance_backend,
        "ocr_backend": args.ocr_backend,
        "strict_switch_policy": bool(args.strict_switch_policy),
        # Machine evidence only: no matcher runs here. The flag is recorded so a
        # later matching/replay step can honour it and arm manifests can prove
        # it was parsed, not hand-written.
        "state_aware_team_rules": bool(args.state_aware_team_rules),
        **({"consistency_gate": True} if args.consistency_gate else {}),
        "cross_clip_team_model": bool(args.cross_clip_team_model),
        "stitch_after_l1a": bool(args.stitch_after_l1a),
        **ocr_config,
        "extra_original_videos": sorted(
            p.name for p in video_dir.glob("*.mp4") if str(p) not in inventory.values()
        ),
        "excluded_track_dirs": sorted(
            p.name for p in input_dir.iterdir() if p.is_dir() and p.name not in clips
        ),
        **(
            {
                "defer_identity_oscillation": {
                    "enabled": True,
                    "conf_min": 0.85,
                    "min_occurrences": 2,
                    "min_transitions": 2,
                    "exclude_glyph_confusable": True,
                }
            }
            if args.defer_identity_oscillation
            else {}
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
    if args.appearance_backend in ("vit", "vit512"):
        base_appearance = pipeline.ViTAppearanceExtractor(
            weights_path=args.weights_path,
            device=args.osnet_device,
            use_fp16=(args.osnet_device == "cuda"),
            projection="fc512" if args.appearance_backend == "vit512" else None,
        )
    else:
        base_appearance = pipeline.AppearanceExtractor(
            weights_path=args.weights_path,
            device=args.osnet_device,
        )
    appearance = pipeline.make_cached_appearance(base_appearance, appearance_cache)
    jersey = pipeline.build_jersey_extractor(
        ocr_backend=args.ocr_backend,
        ocr_weights_path=args.ocr_weights_path,
        device=args.device,
        allow_download=args.allow_download,
        cache=ocr_cache,
    )
    number_timeline_jersey = None
    if args.number_timeline_rescue:
        number_timeline_device = args.number_timeline_device or args.device
        number_timeline_jersey = pipeline.PARSeqJerseyExtractor(
            weights_path=args.number_timeline_weights,
            device=number_timeline_device,
            use_fp16=number_timeline_device == "cuda",
            min_ocr_confidence=0.01,
        )

    extractor = pipeline.DualStreamExtractor(
        crops, jersey_extractor=jersey, appearance_extractor=appearance
    )
    db = connect(out / "machine-evidence.sqlite3")
    match_id = args.match_id
    repo = Repository(db)
    team_model = None
    if args.team_model_path is not None:
        team_model = MatchTeamModel.from_dict(
            json.loads(args.team_model_path.read_text(encoding="utf-8"))
        )
    segment_semantics: dict[str, list[dict]] = {}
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
        if finished:
            # Resume after an interrupted run: restore the learned match model
            # and every finished clip's segment semantics so later clips see
            # the same state they would have in one uninterrupted pass.
            model_path = out / "team-model.json"
            if model_path.exists():
                team_model = MatchTeamModel.from_dict(
                    json.loads(model_path.read_text(encoding="utf-8"))
                )
            for clip in sorted(finished, key=int):
                manifest = json.loads((out / f"input-{clip}.json").read_text(encoding="utf-8"))
                segment_semantics.update(manifest.get("segment_semantics", {}))
        for count, clip in enumerate(clips, 1):
            if clip in finished:
                continue
            started = time.monotonic()
            print(
                json.dumps({"stage": "extracting", "progress": [count, len(clips)], "clip": clip}),
                flush=True,
            )
            segments, manifest = pipeline.load_clip(
                clip,
                out,
                crops,
                appearance_extractor=appearance,
                jersey_extractor=jersey,
                recover_short_overlaps=profile.recover_short_overlaps,
                defer_identity_oscillation=args.defer_identity_oscillation,
                team_model=team_model,
                collect_semantics=args.cross_clip_team_model,
                switch_policy=SwitchPolicy() if args.strict_switch_policy else None,
                consistency_gate=args.consistency_gate,
                stitch_after_l1a=args.stitch_after_l1a,
                number_timeline_extractor=number_timeline_jersey,
            )
            if args.cross_clip_team_model:
                segment_semantics.update(manifest.get("segment_semantics", {}))
                if team_model is not None or segment_semantics:
                    observations = pipeline._team_model_observations(
                        segment_semantics, [segment.segment_id for segment in segments]
                    )
                    team_model, team_info = update_match_team_model(team_model, observations)
                    if team_model is not None:
                        pipeline.dump(out, "team-model.json", team_model.to_dict())
                    pipeline.dump(
                        out,
                        f"team-model-{clip}.json",
                        {
                            "clip": clip,
                            "sample_count": 0 if team_model is None else team_model.sample_count,
                            "reliability": 0.0 if team_model is None else team_model.reliability,
                            "collapsed": True if team_model is None else team_model.collapsed,
                            "update": team_info,
                        },
                    )
            hashes, fingerprint = _dual_stream_input(segments, extractor)
            features = tuple(extractor.extract(segment) for segment in segments)
            consistency_audits = pipeline._consistency_audits(manifest)
            with transaction(db):
                repo.ensure_match(match_id)
                revision = repo.revision(match_id)
                pipeline.bind_consistency_audits(db, match_id, consistency_audits)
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
        print(
            json.dumps(
                {
                    "stage": "ingestion_complete",
                    "clips": len(clips),
                    "run_profile": profile.name,
                    "profile_sha256": profile.sha256(),
                }
            ),
            flush=True,
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
