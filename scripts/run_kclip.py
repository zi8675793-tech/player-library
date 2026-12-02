"""Run K whole-pipeline workers over disjoint clip shards with an idempotent checkpoint.

This script is a pure supervisor: it imports nothing from the project and never
touches ``app/``. The real work is delegated to an injected command template
(``--cmd``) that calls the existing entry points, for example
``scripts/ingest_lal_min_162.py`` or ``run_real_batches.py``. Each worker runs
its shard one clip at a time (batch=1), writes into its own output directory and
per-clip log, and records completion in ``checkpoint.json`` so a re-run with the
same ``--out-root`` and ``--cmd`` skips clips that already succeeded.

Placeholders accepted in ``--cmd`` (plain textual substitution, shell syntax is
allowed and untouched):

    {clip}    clip id for this invocation
    {clips}   space-joined clip ids for this invocation (equals {clip} at batch=1)
    {worker}  zero-based worker index
    {out}     worker-private output directory (``<root>/worker-<n>``)
    {log}     log file for this clip (``{out}/logs/<clip>.log``)
    {root}    run root directory (``--out-root``)

Example (LAL-MIN 162, four workers, GPU sampling):

    uv run python scripts/run_kclip.py \
        --clips-file var/clips-162.txt --k 4 \
        --out-root var/kclip/lal162-k4 --sample-gpu \
        --cmd 'uv run python scripts/ingest_lal_min_162.py \
               --data data_lal_min --videos data_lal_min/20250501_LAL_MIN \
               --out {out} --clips {clip} --device cuda --strict-switch-policy'

Resume = re-run the exact same command line. Completed clips are skipped;
failed or interrupted clips are retried. A failure in one clip (or one worker)
never stops the others; the process exits 1 if anything failed, 0 otherwise.

Outputs under ``--out-root``:

    checkpoint.json   per-clip status, attempts, seconds, exit code, log path
    summary.json      per-clip wall clock, total wall clock, shards, GPU samples
    per-clip.csv      flat table for downstream analysis
    gpu-samples.csv   only with --sample-gpu (ignored if nvidia-smi is absent)
    worker-<n>/       worker-private output directory and per-clip logs/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKPOINT_VERSION = 1
SUMMARY_VERSION = 1
DEFAULT_GPU_INTERVAL_S = 2.0
PLACEHOLDERS = ("clip", "clips", "worker", "out", "log", "root")
NVIDIA_SMI_FIELDS = "timestamp,index,utilization.gpu,memory.used,memory.total,temperature.gpu"
GPU_CSV_HEADER = (
    "elapsed_s,timestamp,gpu_index,utilization_gpu_pct,"
    "memory_used_mib,memory_total_mib,temperature_c"
)


class RunError(Exception):
    """A configuration or state error that must abort before any work starts."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def render_command(
    template: str, *, clip: str, clips: str, worker: int, out: Path, log: Path, root: Path
) -> str:
    values = {
        "clip": clip,
        "clips": clips,
        "worker": str(worker),
        "out": str(out),
        "log": str(log),
        "root": str(root),
    }
    rendered = template
    for key in PLACEHOLDERS:
        rendered = rendered.replace("{" + key + "}", values[key])
    return rendered


def shard_clips(clips: list[str], k: int, assign: str) -> list[list[str]]:
    """Split clips into ``min(k, len(clips))`` non-empty, disjoint shards."""
    if not clips:
        return []
    k = max(1, min(k, len(clips)))
    if assign == "round_robin":
        return [clips[i::k] for i in range(k)]
    if assign == "contiguous":
        base, extra = divmod(len(clips), k)
        shards: list[list[str]] = []
        start = 0
        for index in range(k):
            size = base + (1 if index < extra else 0)
            shards.append(clips[start : start + size])
            start += size
        return shards
    raise RunError(f"unknown shard assignment: {assign}")


def load_clip_list(clips: list[str] | None, clips_file: Path | None) -> list[str]:
    ordered: list[str] = []
    if clips:
        ordered.extend(clips)
    if clips_file is not None:
        try:
            text = clips_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise RunError(f"cannot read --clips-file {clips_file}: {exc}") from exc
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            ordered.extend(token for token in re.split(r"[,\s]+", stripped) if token)
    seen: set[str] = set()
    duplicates: list[str] = []
    for clip in ordered:
        if clip in seen:
            duplicates.append(clip)
        seen.add(clip)
    if duplicates:
        raise RunError(f"duplicate clip ids: {', '.join(sorted(set(duplicates)))}")
    return ordered


def safe_filename(clip: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", clip).strip("._")
    return cleaned or "clip"


class Checkpoint:
    """Crash-safe per-clip state, written atomically after every clip."""

    def __init__(self, path: Path, cmd_template: str):
        self.path = path
        self.cmd_template = cmd_template
        self.lock = threading.Lock()
        self.data: dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "cmd_template": cmd_template,
            "created_at": utc_now(),
            "updated_at": None,
            "clips": {},
        }
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError(f"cannot read checkpoint {self.path}: {exc}") from exc
        if not isinstance(existing, dict) or existing.get("version") != CHECKPOINT_VERSION:
            raise RunError(
                f"checkpoint {self.path} has an unsupported version; use a new --out-root"
            )
        if not isinstance(existing.get("clips", {}), dict):
            raise RunError(f"checkpoint {self.path} has a malformed clips map")
        self.data = existing
        self.data.setdefault("clips", {})

    def ensure_template(self, *, force: bool) -> None:
        previous = self.data.get("cmd_template")
        if previous is not None and previous != self.cmd_template and not force:
            raise RunError(
                "checkpoint was created with a different --cmd; pass --force to "
                f"restart it or choose a new --out-root ({self.path})"
            )
        if previous != self.cmd_template:
            self.data["cmd_template"] = self.cmd_template

    def get(self, clip: str) -> dict[str, Any] | None:
        with self.lock:
            record = self.data["clips"].get(clip)
            return dict(record) if isinstance(record, dict) else None

    def mark(self, clip: str, record: dict[str, Any]) -> None:
        with self.lock:
            self.data["clips"][clip] = record
            self._save_locked()

    def _save_locked(self) -> None:
        self.data["updated_at"] = utc_now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


class GpuSampler(threading.Thread):
    """Periodically append ``nvidia-smi`` readings; absence of the tool is not fatal."""

    def __init__(self, path: Path, interval: float, nvidia_smi: str, started: float):
        super().__init__(name="gpu-sampler", daemon=True)
        self.path = path
        self.interval = interval
        self.nvidia_smi = nvidia_smi
        self.started = started
        self.stop_event = threading.Event()
        self.samples = 0
        self.error: str | None = None

    def run(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(GPU_CSV_HEADER + "\n")
            handle.flush()
            while True:
                self._sample_once(handle)
                if self.error is not None:
                    break
                if self.stop_event.wait(self.interval):
                    break

    def _sample_once(self, handle) -> None:
        command = [
            self.nvidia_smi,
            f"--query-gpu={NVIDIA_SMI_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=max(5.0, self.interval * 2),
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.error = f"nvidia-smi unavailable: {exc}"
            return
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            self.error = f"nvidia-smi exited {completed.returncode}: {detail[:200]}"
            return
        elapsed = time.monotonic() - self.started
        for line in completed.stdout.splitlines():
            if line.strip():
                handle.write(f"{elapsed:.2f},{line.strip()}\n")
                self.samples += 1
        handle.flush()


@dataclass
class RunContext:
    root: Path
    cmd_template: str
    cwd: Path
    timeout: float | None
    force: bool
    checkpoint: Checkpoint
    run_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop: threading.Event = field(default_factory=threading.Event)
    active: dict[int, subprocess.Popen] = field(default_factory=dict)

    def log(self, message: str) -> None:
        with self.lock:
            print(message, flush=True)

    def record(self, clip: str, info: dict[str, Any]) -> None:
        with self.lock:
            self.run_info[clip] = info


def _terminate(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except ProcessLookupError:
            return


def _run_one_clip(ctx: RunContext, worker: int, clip: str, log_path: Path) -> dict[str, Any]:
    worker_out = ctx.root / f"worker-{worker}"
    rendered = render_command(
        ctx.cmd_template,
        clip=clip,
        clips=clip,
        worker=worker,
        out=worker_out,
        log=log_path,
        root=ctx.root,
    )
    previous = ctx.checkpoint.get(clip) or {}
    attempts = int(previous.get("attempts", 0)) + 1
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    started = time.monotonic()
    timed_out = False
    interrupted = False

    ctx.log(f"[kclip] w{worker} start clip={clip} attempt={attempts}")
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"$ {rendered}\n")
        log_handle.flush()
        try:
            proc = subprocess.Popen(
                rendered,
                shell=True,
                cwd=ctx.cwd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            log_handle.write(f"[kclip] failed to start: {exc}\n")
            elapsed = time.monotonic() - started
            record = {
                "status": "failed",
                "worker": worker,
                "seconds": round(elapsed, 3),
                "exit_code": None,
                "reason": f"spawn_error: {exc}",
                "log": str(log_path),
                "cmd": rendered,
                "started_at": started_at,
                "finished_at": utc_now(),
                "attempts": attempts,
            }
            ctx.checkpoint.mark(clip, record)
            return record

        with ctx.lock:
            ctx.active[proc.pid] = proc
        try:
            while True:
                code = proc.poll()
                if code is not None:
                    break
                if ctx.stop.is_set():
                    interrupted = True
                    _terminate(proc)
                    try:
                        code = proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        code = proc.wait()
                    break
                if ctx.timeout is not None and time.monotonic() - started > ctx.timeout:
                    timed_out = True
                    _terminate(proc)
                    try:
                        code = proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        code = proc.wait()
                    break
                time.sleep(0.05)
        finally:
            with ctx.lock:
                ctx.active.pop(proc.pid, None)

    elapsed = time.monotonic() - started
    reason = None
    if timed_out:
        reason = "timeout"
        status = "failed"
    elif interrupted:
        reason = "interrupted"
        status = "failed"
    elif code == 0:
        status = "done"
    else:
        status = "failed"
        reason = f"exit_code_{code}"
    record = {
        "status": status,
        "worker": worker,
        "seconds": round(elapsed, 3),
        "exit_code": code,
        "reason": reason,
        "log": str(log_path),
        "cmd": rendered,
        "started_at": started_at,
        "finished_at": utc_now(),
        "attempts": attempts,
    }
    ctx.checkpoint.mark(clip, record)
    ctx.log(f"[kclip] w{worker} {status} clip={clip} in {elapsed:.1f}s")
    return record


def _run_worker(ctx: RunContext, worker: int, clips: list[str]) -> None:
    for clip in clips:
        if ctx.stop.is_set():
            return
        previous = ctx.checkpoint.get(clip)
        if previous and previous.get("status") == "done" and not ctx.force:
            ctx.record(
                clip,
                {
                    "status": "skipped",
                    "worker": worker,
                    "seconds": None,
                    "checkpoint_seconds": previous.get("seconds"),
                    "exit_code": previous.get("exit_code", 0),
                    "reason": None,
                    "log": previous.get("log"),
                    "attempts": previous.get("attempts"),
                },
            )
            ctx.log(f"[kclip] w{worker} skip clip={clip} (checkpoint done)")
            continue
        log_name = f"{safe_filename(clip)}.log"
        log_path = ctx.root / f"worker-{worker}" / "logs" / log_name
        record = _run_one_clip(ctx, worker, clip, log_path)
        ctx.record(
            clip,
            {
                "status": record["status"],
                "worker": worker,
                "seconds": record["seconds"],
                "checkpoint_seconds": record["seconds"] if record["status"] == "done" else None,
                "exit_code": record["exit_code"],
                "reason": record["reason"],
                "log": record["log"],
                "attempts": record["attempts"],
            },
        )


def _summarize(
    *,
    clips: list[str],
    shards: list[list[str]],
    run_info: dict[str, dict[str, Any]],
    wall_clock: float,
    started_at: str,
    requested_k: int,
    assign: str,
    ctx: RunContext,
    out_root: Path,
    gpu: dict[str, Any],
) -> dict[str, Any]:
    per_clip: dict[str, dict[str, Any]] = {}
    for clip in clips:
        info = run_info.get(clip)
        if info is None:
            previous = ctx.checkpoint.get(clip) or {}
            info = {
                "status": "pending",
                "worker": None,
                "seconds": None,
                "checkpoint_seconds": previous.get("seconds"),
                "exit_code": None,
                "reason": "not_run",
                "log": previous.get("log"),
                "attempts": previous.get("attempts"),
            }
        per_clip[clip] = info

    executed = [info for info in per_clip.values() if info["status"] in ("done", "failed")]
    executed_s = round(sum(float(info["seconds"] or 0.0) for info in executed), 3)
    done = sum(1 for info in per_clip.values() if info["status"] == "done")
    failed = sum(1 for info in per_clip.values() if info["status"] == "failed")
    skipped = sum(1 for info in per_clip.values() if info["status"] == "skipped")

    per_worker = []
    for index, shard in enumerate(shards):
        entries = [per_clip[clip] for clip in shard]
        busy = sum(float(entry["seconds"] or 0.0) for entry in entries)
        per_worker.append(
            {
                "worker": index,
                "clips": shard,
                "executed": sum(1 for entry in entries if entry["status"] != "skipped"),
                "done": sum(1 for entry in entries if entry["status"] == "done"),
                "skipped": sum(1 for entry in entries if entry["status"] == "skipped"),
                "failed": sum(1 for entry in entries if entry["status"] == "failed"),
                "busy_s": round(busy, 3),
            }
        )

    return {
        "version": SUMMARY_VERSION,
        "started_at": started_at,
        "finished_at": utc_now(),
        "out_root": str(out_root),
        "cmd_template": ctx.cmd_template,
        "requested_k": requested_k,
        "effective_k": len(shards),
        "assign": assign,
        "clips_total": len(clips),
        "done": done,
        "failed": failed,
        "skipped": skipped,
        "pending": len(clips) - done - failed - skipped,
        "wall_clock_s": round(wall_clock, 3),
        "executed_seconds_sum": executed_s,
        "speedup_vs_serial": (
            round(executed_s / wall_clock, 3) if executed_s > 0 and wall_clock > 0 else None
        ),
        "per_worker": per_worker,
        "per_clip": per_clip,
        "gpu": gpu,
    }


def _write_outputs(out_root: Path, summary: dict[str, Any]) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (out_root / "per-clip.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip", "status", "worker", "seconds", "exit_code", "attempts", "log"])
        for clip, info in summary["per_clip"].items():
            writer.writerow(
                [
                    clip,
                    info["status"],
                    "" if info["worker"] is None else info["worker"],
                    "" if info["seconds"] is None else f"{info['seconds']:.3f}",
                    "" if info["exit_code"] is None else info["exit_code"],
                    "" if info["attempts"] is None else info["attempts"],
                    info["log"] or "",
                ]
            )


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"[kclip] clips={summary['clips_total']} done={summary['done']} "
        f"failed={summary['failed']} skipped={summary['skipped']} "
        f"pending={summary['pending']}",
        flush=True,
    )
    print(
        f"[kclip] workers={summary['effective_k']} wall_clock="
        f"{summary['wall_clock_s']:.1f}s executed_sum="
        f"{summary['executed_seconds_sum']:.1f}s speedup="
        f"{summary['speedup_vs_serial']}x",
        flush=True,
    )
    for row in summary["per_worker"]:
        print(
            f"[kclip] w{row['worker']}: clips={len(row['clips'])} "
            f"done={row['done']} skipped={row['skipped']} failed={row['failed']} "
            f"busy={row['busy_s']:.1f}s",
            flush=True,
        )
    gpu = summary["gpu"]
    if gpu["enabled"]:
        if gpu["error"]:
            print(f"[kclip] gpu sampling stopped: {gpu['error']}", flush=True)
        else:
            print(f"[kclip] gpu samples={gpu['samples']} path={gpu['path']}", flush=True)
    print(f"[kclip] summary: {Path(summary['out_root']) / 'summary.json'}", flush=True)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run K pipeline workers over clip shards with idempotent checkpointing."
    )
    parser.add_argument(
        "--cmd",
        required=True,
        help=(
            "Worker command template; must contain {clip} or {clips}. Shell syntax is "
            "allowed. Supported placeholders: " + ", ".join("{" + p + "}" for p in PLACEHOLDERS)
        ),
    )
    parser.add_argument("--clips", nargs="+", default=None, help="Explicit clip ids")
    parser.add_argument("--clips-file", type=Path, default=None, help="File with clip ids")
    parser.add_argument(
        "--k",
        type=int,
        default=1,
        help="Number of parallel workers; 1 (default) runs sequentially",
    )
    parser.add_argument(
        "--assign",
        choices=("round_robin", "contiguous"),
        default="round_robin",
        help="How clips are distributed over workers",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Run directory (default: var/kclip/run-<UTC timestamp>)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (default: <out-root>/checkpoint.json)",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=None,
        help="Working directory for worker commands (default: current directory)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-clip timeout in seconds (default: none)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run clips already marked done (the checkpoint is overwritten)",
    )
    parser.add_argument(
        "--sample-gpu",
        action="store_true",
        help="Append nvidia-smi readings to <out-root>/gpu-samples.csv while workers run",
    )
    parser.add_argument(
        "--gpu-interval",
        type=float,
        default=DEFAULT_GPU_INTERVAL_S,
        help=f"Seconds between nvidia-smi samples (default: {DEFAULT_GPU_INTERVAL_S})",
    )
    parser.add_argument(
        "--nvidia-smi",
        default="nvidia-smi",
        help="nvidia-smi executable or wrapper (default: nvidia-smi)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print shards and rendered commands without running anything",
    )
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be >= 1")
    if args.gpu_interval <= 0:
        parser.error("--gpu-interval must be > 0")
    if not any("{" + key + "}" in args.cmd for key in ("clip", "clips")):
        parser.error("--cmd must contain {clip} or {clips} so workers know their shard")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return _main(args)
    except RunError as exc:
        print(f"[kclip] error: {exc}", file=sys.stderr, flush=True)
        return 2


def _main(args: argparse.Namespace) -> int:
    clips = load_clip_list(args.clips, args.clips_file)
    if not clips:
        raise RunError("no clips given; pass --clips or --clips-file")

    out_root = args.out_root
    if out_root is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_root = Path("var") / "kclip" / f"run-{stamp}"
    out_root = out_root.resolve()

    shards = shard_clips(clips, args.k, args.assign)
    if args.dry_run:
        print(
            f"[kclip] dry-run clips={len(clips)} requested_k={args.k} "
            f"effective_k={len(shards)} assign={args.assign} out_root={out_root}"
        )
        for worker, shard in enumerate(shards):
            print(f"[kclip] w{worker}: {' '.join(shard)}")
            worker_out = out_root / f"worker-{worker}"
            worker_logs = worker_out / "logs"
            for clip in shard:
                log_path = worker_logs / f"{safe_filename(clip)}.log"
                print(
                    "    "
                    + render_command(
                        args.cmd,
                        clip=clip,
                        clips=clip,
                        worker=worker,
                        out=worker_out,
                        log=log_path,
                        root=out_root,
                    )
                )
        return 0

    checkpoint_path = args.checkpoint or out_root / "checkpoint.json"
    checkpoint = Checkpoint(checkpoint_path, args.cmd)
    checkpoint.ensure_template(force=args.force)
    out_root.mkdir(parents=True, exist_ok=True)

    cwd = (args.cwd or Path.cwd()).resolve()
    ctx = RunContext(
        root=out_root,
        cmd_template=args.cmd,
        cwd=cwd,
        timeout=args.timeout,
        force=args.force,
        checkpoint=checkpoint,
    )

    started_at = utc_now()
    started = time.monotonic()
    gpu: dict[str, Any] = {
        "enabled": bool(args.sample_gpu),
        "samples": 0,
        "path": None,
        "error": None,
    }
    sampler: GpuSampler | None = None
    if args.sample_gpu:
        gpu_path = out_root / "gpu-samples.csv"
        gpu["path"] = str(gpu_path)
        sampler = GpuSampler(gpu_path, args.gpu_interval, args.nvidia_smi, started)
        sampler.start()

    previous_handlers: dict[int, Any] = {}

    def _handle_signal(signum, _frame):
        ctx.stop.set()
        with ctx.lock:
            procs = list(ctx.active.values())
        for proc in procs:
            _terminate(proc)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except ValueError:
            pass

    workers: list[threading.Thread] = []
    try:
        for worker, shard in enumerate(shards):
            thread = threading.Thread(
                target=_run_worker,
                args=(ctx, worker, shard),
                name=f"kclip-worker-{worker}",
                daemon=True,
            )
            workers.append(thread)
            thread.start()
        for thread in workers:
            thread.join()
        workers_finished = time.monotonic()
    finally:
        if sampler is not None:
            sampler.stop_event.set()
            sampler.join(timeout=10)
            gpu["samples"] = sampler.samples
            gpu["error"] = sampler.error
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, TypeError):
                pass

    wall_clock = workers_finished - started
    summary = _summarize(
        clips=clips,
        shards=shards,
        run_info=ctx.run_info,
        wall_clock=wall_clock,
        started_at=started_at,
        requested_k=args.k,
        assign=args.assign,
        ctx=ctx,
        out_root=out_root,
        gpu=gpu,
    )
    _write_outputs(out_root, summary)
    _print_summary(summary)

    if ctx.stop.is_set():
        return 130
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
