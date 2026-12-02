#!/usr/bin/env python3
"""Remote-only probes, two-stream feature workers, and resumable queue helpers.

--dry-run never imports torch, opens a model, or contacts a GPU. Work is sharded
only for stateless feature prefetch; L2g consumes clips in frozen numeric order
in one revision stream. Independent clip ingests would change the team model.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import pickle
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client, Listener
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_py310_module import _install_py310_backports  # noqa: E402

_install_py310_backports()
from scripts.verify_remote_queue import (  # noqa: E402
    manifest_at,
    sha,
    verify_hashes,
    write_new,
)


def stable_batch(probe, budget_gb: float, maximum: int = 64) -> dict:
    """Halve on OOM, then binary-search the bracket; non-OOM errors propagate."""
    attempts = []

    def fits(batch):
        try:
            peak = float(probe(batch))
            ok = math.isfinite(peak) and peak <= budget_gb
            attempts.append({"batch": batch, "peak_gb": peak, "status": "PASS" if ok else "BUDGET"})
            return ok, peak
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            attempts.append({"batch": batch, "peak_gb": None, "status": "OOM"})
            return False, None

    batch, high, best, peak = maximum, maximum + 1, 0, None
    while batch:
        ok, measured = fits(batch)
        if ok:
            best, peak = batch, measured
            break
        high, batch = batch, batch // 2
    if not best:
        raise RuntimeError("batch 1 cannot fit with 10% headroom")
    low = best + 1
    while low < high:
        candidate = (low + high) // 2
        ok, measured = fits(candidate)
        if ok:
            best, peak, low = candidate, measured, candidate + 1
        else:
            high = candidate
    return {"batch": best, "footprint_gb": peak, "attempts": attempts}


def compare_vectors(first, second, tolerance: float = 1e-6) -> dict:
    import numpy as np

    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"status": "FAIL", "reason": "shape/nonfinite", "max_abs_error": None}
    error = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
    return {
        "status": "PASS" if error <= tolerance else "FAIL",
        "byte_identical": a.tobytes() == b.tobytes(),
        "max_abs_error": error,
        "absolute_tolerance": tolerance,
        "relative_tolerance": 0,
    }


def ordered_votes(frame_rows, batch_size: int):
    """Use the real production vote reducer after stable frame-index ordering."""
    from app.features.jersey_number import _aggregate_track_predictions

    ordered = sorted(frame_rows, key=lambda row: row[0])
    if len({r[0] for r in ordered}) != len(ordered) or batch_size < 1:
        raise ValueError("duplicate frame or invalid batch")
    # Flatten in the same fixed order; never sum batch partial totals.
    predictions = [
        pred
        for start in range(0, len(ordered), batch_size)
        for _, pred in ordered[start : start + batch_size]
    ]
    return _aggregate_track_predictions(
        predictions, min_support_frames=2, min_track_confidence=0.8, min_vote_margin=0.1
    )


def pilot_projection(rows: list[dict], expected: int = 224) -> dict:
    if len(rows) != 10 or any(r["observations"] <= 0 or r["minutes"] <= 0 for r in rows):
        raise ValueError("pilot requires 10 complete positive measurements")
    rate = sum(r["minutes"] for r in rows) / sum(r["observations"] for r in rows)
    observations_per_clip = sum(r["observations"] for r in rows) / 10
    return {
        "clips": rows,
        "minutes_per_observation": rate,
        "mean_observations_per_clip": observations_per_clip,
        "mean_minutes_per_clip": sum(r["minutes"] for r in rows) / 10,
        "projected_224_minutes": expected * observations_per_clip * rate,
        "formula": "224 * mean(pilot observations/clip) * sum(pilot minutes)/sum(pilot observations)",
        "includes": "warmup + measured ingest; CPU gallery freeze/upload wait reported separately",
    }


def checkpoint_valid(path: Path, signature: str) -> bool:
    if not path.is_file():
        return False
    value = manifest_at(path)
    if value["signature"] != signature:
        raise ValueError("checkpoint input/code/batch configuration changed")
    verify_hashes(Path(value["root"]), value["files"])
    return True


class Sampler:
    def __init__(self, path: Path):
        self.path, self.process, self.stream = path, None, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x")
        self.stream.write("timestamp,memory_used_mib,memory_total_mib,gpu_util_percent\n")
        self.stream.flush()
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop=1",
            ],
            stdout=self.stream,
            stderr=subprocess.DEVNULL,
        )
        return self

    def __exit__(self, *args):
        self.process.terminate()
        self.process.wait(timeout=10)
        self.stream.close()


def utilization(path: Path, warmup: int = 10) -> dict:
    with path.open() as stream:
        rows = list(csv.DictReader(stream))[warmup:]
    ratios = [float(r["memory_used_mib"]) / float(r["memory_total_mib"]) for r in rows]
    median = statistics.median(ratios) if ratios else None
    return {
        "status": ("PASS" if median >= 0.90 else "FAIL") if len(rows) >= 30 else "PENDING",
        "sampling_seconds": 1,
        "discard_warmup_samples": warmup,
        "steady_samples": len(rows),
        "steady_median_vram_fraction": median,
        "required_fraction": 0.90,
        "note": "No artificial memory allocation; 90% is a measured gate, never a guarantee.",
    }


def real_images(track: Path, clip: str, limit: int | None = None):
    import numpy as np
    from PIL import Image

    rows = [
        json.loads(line)
        for line in (track / clip / "tracks.jsonl").read_text().splitlines()
        if line
    ]
    images = []
    for row in sorted(rows, key=lambda r: (int(r["track_id"]), int(r["frame_idx"]))):
        raw = row.get("crop_path")
        if raw:
            candidates = [
                track / raw,
                track / clip / raw,
                track / clip / "samples" / Path(raw).name,
            ]
            p = next((p for p in candidates if p.is_file()), None)
            if p:
                with Image.open(p) as image:
                    images.append(
                        (
                            int(row["track_id"]),
                            int(row["frame_idx"]),
                            np.asarray(image.convert("RGB")),
                        )
                    )
        if limit and len(images) >= limit:
            break
    if not images:
        raise ValueError(f"no real machine crops for clip {clip}")
    return images


def make_model(kind: str, config: dict):
    if kind == "vit":
        from app.features.appearance import ViTAppearanceExtractor

        return ViTAppearanceExtractor(
            weights_path=Path(config["remote"]["weights"]), device="cuda", use_fp16=True
        )
    from app.features import ebqwen_jersey

    ebqwen_jersey._BATCH_LIMIT_OVERRIDE = 64
    return ebqwen_jersey.EBQwenJerseyExtractor(
        directory=Path(config["remote"]["ocr_weights"]), device="cuda"
    )


def probe_models(config: dict, output: Path) -> dict:
    import gc

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("remote BF16 CUDA GPU required")
    torch.use_deterministic_algorithms(True)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    spec = config["remote_inputs"]["okc_den_224"]
    images = [x[2] for x in real_images(Path(spec["data"]) / "track", "3", 64)]
    images = [images[i % len(images)] for i in range(64)]
    results = {}
    for kind in ("ebqwen", "vit"):
        model = make_model(kind, config)

        def attempt(batch, model=model, kind=kind):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                for _ in range(3):
                    if kind == "vit":
                        model._load_batch_encoder()(images[:batch])
                    else:
                        # Bypass legibility filtering: ensure all batch slots run the BF16 VLM.
                        from PIL import Image

                        model.backend.predict([Image.fromarray(x) for x in images[:batch]])
                    torch.cuda.synchronize()
                return torch.cuda.max_memory_reserved() / 1024**3 + 0.5
            finally:
                torch.cuda.empty_cache()

        results[kind] = stable_batch(attempt, total * 0.90)
        del attempt
        del model
        gc.collect()
        torch.cuda.empty_cache()
    pair = sum(x["footprint_gb"] for x in results.values())
    concurrency = math.floor(total * 0.90 / pair)
    result = {
        "schema": "remote-autotune-v1",
        "status": "PASS" if concurrency >= 1 else "PENDING",
        "ebqwen_batch": results["ebqwen"]["batch"],
        "vit_batch": results["vit"]["batch"],
        "gpu_concurrency": concurrency,
        "vram_budget_gb": total * 0.90,
        "gpu_total_gb": total,
        "single_pair_footprint_gb": pair,
        "raw_floor_total_over_footprint": math.floor(total / pair),
        "probes": results,
        "reason": None
        if concurrency
        else "Individually stable maxima do not co-reside; reduce batches and reprobe before queue.",
    }
    write_new(output / "autotune.manifest.json", result)
    return result


def determinism(config: dict, output: Path) -> dict:
    import gc
    from dataclasses import asdict

    import numpy as np
    import torch

    from app.features.appearance import aggregate_track_vectors

    spec = config["remote_inputs"]["okc_den_224"]
    frames = real_images(Path(spec["data"]) / "track", "3")
    result = {"clip": "3", "batches": [8, 64], "status": "PASS", "streams": {}}
    for kind in ("vit", "ebqwen"):
        model = make_model(kind, config)
        try:
            outputs = []
            for batch in (8, 64):
                raw = []
                for start in range(0, len(frames), batch):
                    images = [x[2] for x in frames[start : start + batch]]
                    raw.extend(
                        model._load_batch_encoder()(images)
                        if kind == "vit"
                        else model.extract_batch(images, batch_size=batch)
                    )
                if kind == "vit":
                    vectors = []
                    for track in sorted({x[0] for x in frames}):
                        indexes = [i for i, x in enumerate(frames) if x[0] == track]
                        vectors.append(
                            aggregate_track_vectors(
                                np.asarray([raw[i] for i in indexes]), np.ones(len(indexes)), "mean"
                            )
                        )
                    outputs.append(np.stack(vectors))
                else:
                    outputs.append([asdict(x) for x in raw])
            report = (
                compare_vectors(*outputs)
                if kind == "vit"
                else {
                    "status": "PASS" if outputs[0] == outputs[1] else "FAIL",
                    "exact_frame_predictions_and_votes": outputs[0] == outputs[1],
                }
            )
        except torch.cuda.OutOfMemoryError:
            report = {"status": "FAIL", "reason": "batch 64 OOM: batch invariance unproven"}
        result["streams"][kind] = report
        if report["status"] != "PASS":
            result["status"] = "FAIL"
        del model
        gc.collect()
        torch.cuda.empty_cache()
    result["effective_batches"] = None if result["status"] == "PASS" else {"ebqwen": 1, "vit": 1}
    result["fallback_reason"] = (
        None
        if result["status"] == "PASS"
        else "Batch-size invariance failed; force both streams to batch 1."
    )
    write_new(output / "determinism.manifest.json", result)
    return result


def serve(kind: str, socket: Path, cache: Path, config: dict, batch: int):
    import numpy as np

    model = make_model(kind, config)
    cache.mkdir(parents=True, exist_ok=True)
    # AF_UNIX stays inside a private run directory. Never accept network pickle traffic.
    listener = Listener(str(socket), family="AF_UNIX", authkey=b"player-library-local-run")
    lock = threading.Lock()

    def handle(connection):
        try:
            images, kwargs = connection.recv()
            kwargs.pop("batch_size", None)
            keys = [
                hashlib.sha256(
                    pickle.dumps((image, {k: v[i] for k, v in kwargs.items()}), protocol=4)
                ).hexdigest()
                for i, image in enumerate(images)
            ]
            with lock:
                result, missing = [None] * len(images), []
                for i, key in enumerate(keys):
                    p = cache / f"{key}.pkl"
                    if p.is_file():
                        if sha(p) != p.with_suffix(".sha256").read_text():
                            raise ValueError("feature cache checksum mismatch")
                        result[i] = pickle.loads(p.read_bytes())
                    else:
                        missing.append(i)
                for start in range(0, len(missing), batch):
                    indexes = missing[start : start + batch]
                    values = (
                        model._load_batch_encoder()([images[i] for i in indexes])
                        if kind == "vit"
                        else model.extract_batch(
                            [images[i] for i in indexes],
                            batch_size=batch,
                            **{k: [v[i] for i in indexes] for k, v in kwargs.items()},
                        )
                    )
                    for i, value in zip(indexes, values, strict=True):
                        result[i] = value
                        p = cache / f"{keys[i]}.pkl"
                        if not p.exists():
                            p.write_bytes(pickle.dumps(value, protocol=4))
                            p.with_suffix(".sha256").write_text(sha(p))
            connection.send((True, np.asarray(result) if kind == "vit" else result))
        except Exception as exc:
            connection.send((False, repr(exc)))
        finally:
            connection.close()

    while True:
        threading.Thread(target=handle, args=(listener.accept(),), daemon=True).start()


def rpc(socket: Path, images, **kwargs):
    with Client(str(socket), family="AF_UNIX", authkey=b"player-library-local-run") as connection:
        connection.send((list(images), kwargs))
        ok, result = connection.recv()
    if not ok:
        raise RuntimeError(result)
    return result


def run_ingest(
    config: dict,
    dataset: str,
    out: Path,
    tuning: dict,
    *,
    trim_scores: str | None = None,
    pilot: bool = False,
):
    """Two GPU processes + K stateless clip-prefetch threads; one ordered revision writer."""
    import multiprocessing

    import run_real_batches as pipeline
    from app.features.appearance import ViTAppearanceExtractor
    from app.features.ebqwen_jersey import EBQwenJerseyExtractor
    from scripts import ingest_lal_min_162 as ingest

    spec = config["remote_inputs"][dataset]
    clips = spec.get("clips") or [str(i) for i in range(1, spec["expected_clips"] + 1)]
    if pilot:
        clips = config["pilot_clips"]
    out.mkdir(parents=True, exist_ok=True)
    state = out / "worker-state.manifest.json"
    input_hashes = {}
    for clip in clips:
        track = Path(spec["data"]) / "track" / clip
        meta = json.loads((track / "video_meta.json").read_text())
        video = Path(spec["videos"]) / Path(meta["input_path"]).name
        for path in [
            track / "tracks.jsonl",
            track / "video_meta.json",
            video,
            *sorted((track / "samples").glob("*.png")),
        ]:
            input_hashes[str(path)] = sha(path)
    signature = hashlib.sha256(
        json.dumps(
            {
                "spec": spec,
                "clips": clips,
                "tuning": tuning,
                "input_sha256": input_hashes,
                "trim": sha(Path(trim_scores)) if trim_scores else None,
                "source": {
                    p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "app").rglob("*.py")
                },
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if state.exists():
        if manifest_at(state)["signature"] != signature:
            raise ValueError("refuse resume with changed input/code/batch/trim")
    else:
        write_new(state, {"signature": signature})
    stop_checkpoints = threading.Event()

    def save_checkpoints():
        import sqlite3

        database = out / "evidence/machine-evidence.sqlite3"
        while not stop_checkpoints.wait(0.5):
            if not database.is_file():
                continue
            try:
                with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
                    records = db.execute(
                        "SELECT clip, manifest_sha256 FROM experiment_ingested"
                    ).fetchall()
                for clip, digest in records:
                    path = out / "checkpoints" / f"clip-{clip}.manifest.json"
                    if path.exists():
                        checkpoint_valid(path, signature)
                        continue
                    source = out / "evidence" / f"input-{clip}.json"
                    if sha(source) != digest:
                        raise ValueError("committed clip manifest fingerprint differs")
                    write_new(
                        path,
                        {
                            "signature": signature,
                            "root": str(out.resolve()),
                            "files": {f"evidence/input-{clip}.json": digest},
                            "clip": clip,
                            "status": "COMMITTED",
                        },
                    )
            except sqlite3.OperationalError:
                continue  # transaction/schema startup; retry without inventing a checkpoint

    checkpoint_thread = threading.Thread(target=save_checkpoints, daemon=True)
    checkpoint_thread.start()
    # Each GPU worker owns just one model. Resident memory is bounded by measured pair footprint.
    if tuning["gpu_concurrency"] < 1:
        raise RuntimeError("two-model pair has not passed memory budget")
    context = multiprocessing.get_context("spawn")
    sockets = {kind: out / f"{kind}.sock" for kind in ("vit", "ebqwen")}
    processes = []
    for kind, socket in sockets.items():
        if socket.exists():
            socket.unlink()  # only stale sockets inside this signature-verified run
        proc = context.Process(
            target=serve, args=(kind, socket, out / "cache" / kind, config, tuning[f"{kind}_batch"])
        )
        proc.start()
        processes.append(proc)
    try:
        deadline = time.monotonic() + 600
        while not all(p.exists() for p in sockets.values()):
            if any(not p.is_alive() for p in processes) or time.monotonic() > deadline:
                raise RuntimeError("feature server startup failed")
            time.sleep(0.2)

        class RemoteViT(ViTAppearanceExtractor):
            def _load_batch_encoder(self):
                return lambda images: rpc(sockets["vit"], images)

            def _load_encoder(self):
                return lambda image: rpc(sockets["vit"], [image])[0]

        class RemoteOCR(EBQwenJerseyExtractor):
            def extract_batch(self, images, **kwargs):
                return rpc(
                    sockets["ebqwen"], images, **{k: v for k, v in kwargs.items() if v is not None}
                )

        pipeline.ViTAppearanceExtractor = RemoteViT
        pipeline.EBQwenJerseyExtractor = RemoteOCR

        # Prefetch never mutates segment/revision/team state. CPU palette work remains in the ordered consumer.
        def warm(clip):
            frames = real_images(Path(spec["data"]) / "track", clip)
            images = [x[2] for x in frames]
            with ThreadPoolExecutor(max_workers=2) as streams:
                list(streams.map(lambda kind: rpc(sockets[kind], images), ("vit", "ebqwen")))

        warm_pool = ThreadPoolExecutor(max_workers=max(1, tuning["gpu_concurrency"]))
        warm_jobs = [warm_pool.submit(warm, clip) for clip in clips]
        previous_load = pipeline.load_clip
        per_clip = []

        interval_start = [None]

        def load_clip(clip, *args, **kwargs):
            now = time.monotonic()
            if per_clip:
                per_clip[-1]["minutes"] = (now - interval_start[0]) / 60
            interval_start[0] = now
            started = time.monotonic()
            warm_jobs[clips.index(str(clip))].result()
            result = previous_load(clip, *args, **kwargs)
            per_clip.append(
                {
                    "clip": str(clip),
                    "observations": result[1]["observations"],
                    "minutes": (time.monotonic() - started) / 60,
                }
            )
            return result

        pipeline.load_clip = load_clip
        args = argparse.Namespace(
            data=Path(spec["data"]),
            videos=Path(spec["videos"]),
            match_id=spec["match_id"],
            out=out / "evidence",
            device="cuda",
            osnet_device="cuda",
            appearance_backend="vit",
            weights_path=Path(config["remote"]["weights"]),
            ocr_backend="ebqwen",
            ocr_weights_path=Path(config["remote"]["ocr_weights"]),
            allow_download=False,
            clips=clips,
            defer_identity_oscillation=False,
            strict_switch_policy=True,
            cross_clip_team_model=True,
            stitch_after_l1a=True,
            number_timeline_rescue=False,
            number_timeline_weights=None,
            number_timeline_device="cuda",
            team_model_path=None,
        )
        if trim_scores:
            os.environ["PLAYER_LIBRARY_SEGMENT_TRIM_SCORES"] = trim_scores
        else:
            os.environ.pop("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", None)
        from app.evaluation.golden_freeze import blind_inputs

        started = time.monotonic()
        with blind_inputs():
            ingest.run(args)
        if per_clip:
            per_clip[-1]["minutes"] = (time.monotonic() - interval_start[0]) / 60
        if pilot:
            # Include prefetch/model service overhead in the extrapolation, not just cache-hit load time.
            elapsed = (time.monotonic() - started) / 60
            projection = pilot_projection(per_clip)
            projection["measured_ingest_minutes"] = elapsed
            write_new(out / "pilot.manifest.json", projection)
        for job in warm_jobs:
            job.result()
        warm_pool.shutdown()
    finally:
        time.sleep(0.6)  # allow final committed revision to receive its checkpoint
        stop_checkpoints.set()
        checkpoint_thread.join(timeout=10)
        for proc in processes:
            proc.terminate()
            proc.join(timeout=20)
        for socket in sockets.values():
            with contextlib.suppress(FileNotFoundError):
                socket.unlink()


def dry_run() -> dict:
    return {
        "schema": "remote-autotune-v1",
        "status": "DRY_RUN",
        "gpu_inference_executed": False,
        "ebqwen_batch": None,
        "vit_batch": None,
        "gpu_concurrency": None,
        "vram_budget_gb": None,
        "search": "64 -> halve on OOM -> binary refinement; three real forwards per candidate",
        "memory_headroom": 0.10,
        "vram_sampling": "nvidia-smi every 1 second -> vram-utilization.csv",
        "steady_acceptance": "median memory.used/memory.total >= 0.90; >=30 post-warmup samples",
        "determinism": "OKC clip 3: batch 8 vs 64, absolute tolerance 1e-6; exact OCR votes; fallback batch 1",
        "wall_clock_48gb": "PENDING: pilot48 total + sum remaining ordered stage minutes - upload/CPU overlap",
        "wall_clock_24gb": "PENDING: independent pilot24 required; do not divide 48GB time by VRAM ratio",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("probe", "determinism", "ingest", "utilization"),
        nargs="?",
        default="probe",
    )
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--tuning", type=Path)
    p.add_argument("--dataset")
    p.add_argument("--trim-scores")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.dry_run:
        print(json.dumps(dry_run(), indent=2))
        return 0
    if not a.out:
        p.error("--out is required")
    if a.action == "utilization":
        value = utilization(a.out)
    else:
        config = manifest_at(a.manifest)
        if a.action == "probe":
            a.out.mkdir(parents=True, exist_ok=False)
            with Sampler(a.out / "vram-utilization.csv"):
                value = probe_models(config, a.out)
        elif a.action == "determinism":
            a.out.mkdir(parents=True, exist_ok=False)
            value = determinism(config, a.out)
        else:
            tuning = manifest_at(a.tuning)
            value = run_ingest(
                config, a.dataset, a.out, tuning, trim_scores=a.trim_scores, pilot=a.pilot
            )
            value = {"status": "COMPLETE"}
    print(json.dumps(value, indent=2))
    return 1 if value.get("status") == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
