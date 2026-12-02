"""Mock-command tests for scripts/run_kclip.py (no GPU, no real pipeline)."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from scripts import run_kclip

FAKE_WORKER = textwrap.dedent(
    """
    import argparse
    import json
    import pathlib
    import sys
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--clip")
    parser.add_argument("--out")
    parser.add_argument("--marker")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--fail-clip", default="")
    args = parser.parse_args()

    with open(args.marker, "a", encoding="utf-8") as handle:
        handle.write(args.clip + "\\n")
    if args.clip == args.fail_clip:
        sys.exit(3)
    time.sleep(args.sleep)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"clip-{args.clip}.done").write_text("ok", encoding="utf-8")
    print(json.dumps({"clip": args.clip, "out": args.out}))
    """
)


def _fake_worker(tmp_path: Path) -> Path:
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    return script


def _fake_cmd(tmp_path: Path, *, fail_clip: str = "", sleep: float = 0.0):
    script = _fake_worker(tmp_path)
    marker = tmp_path / "ran.txt"
    cmd = (
        f'"{sys.executable}" "{script}" --clip {{clip}} --out "{{out}}" '
        f'--marker "{marker}" --sleep {sleep} --fail-clip "{fail_clip}"'
    )
    return cmd, marker


def _run(
    tmp_path: Path,
    clips: list[str],
    *,
    k: int = 1,
    assign: str = "round_robin",
    out_root: Path | None = None,
    cmd: str | None = None,
    extra: list[str] | None = None,
):
    if cmd is None:
        cmd, _ = _fake_cmd(tmp_path)
    out_root = out_root or tmp_path / "out"
    argv = [
        "--cmd",
        cmd,
        "--clips",
        *clips,
        "--k",
        str(k),
        "--assign",
        assign,
        "--out-root",
        str(out_root),
        *(extra or []),
    ]
    code = run_kclip.main(argv)
    summary = None
    summary_path = out_root / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return code, summary, cmd


def _marker_lines(marker: Path) -> list[str]:
    if not marker.exists():
        return []
    return [line for line in marker.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------- sharding


@pytest.mark.parametrize("assign", ["round_robin", "contiguous"])
@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 17])
def test_shards_are_disjoint_and_cover_every_clip(k: int, assign: str) -> None:
    clips = [str(index) for index in range(1, 11)]
    shards = run_kclip.shard_clips(clips, k, assign)

    flat = [clip for shard in shards for clip in shard]
    assert sorted(flat) == sorted(clips)
    assert len(flat) == len(set(flat))
    assert all(shards), "no worker may get an empty shard"
    assert len(shards) == min(k, len(clips))
    sizes = [len(shard) for shard in shards]
    assert max(sizes) - min(sizes) <= 1


def test_round_robin_and_contiguous_layouts() -> None:
    clips = ["a", "b", "c", "d", "e"]
    assert run_kclip.shard_clips(clips, 2, "round_robin") == [["a", "c", "e"], ["b", "d"]]
    assert run_kclip.shard_clips(clips, 2, "contiguous") == [["a", "b", "c"], ["d", "e"]]
    assert run_kclip.shard_clips(clips, 9, "contiguous") == [["a"], ["b"], ["c"], ["d"], ["e"]]


def test_shard_clips_rejects_unknown_assignment() -> None:
    with pytest.raises(run_kclip.RunError):
        run_kclip.shard_clips(["a"], 1, "mystery")


def test_render_command_replaces_all_placeholders(tmp_path: Path) -> None:
    rendered = run_kclip.render_command(
        "run --clip {clip} --clips {clips} --worker {worker} --out {out} --log {log} --root {root}",
        clip="7",
        clips="7",
        worker=3,
        out=tmp_path / "out",
        log=tmp_path / "log.txt",
        root=tmp_path,
    )
    assert "{clip}" not in rendered
    assert "--clip 7" in rendered
    assert "--worker 3" in rendered
    assert f"--out {tmp_path / 'out'}" in rendered


# --------------------------------------------------------------------------- execution


def test_full_run_executes_each_clip_once_and_aggregates(tmp_path: Path) -> None:
    clips = ["1", "2", "3", "4", "5"]
    cmd, marker = _fake_cmd(tmp_path, sleep=0.2)
    code, summary, _ = _run(tmp_path, clips, k=2, cmd=cmd)

    assert code == 0
    assert summary is not None
    assert summary["clips_total"] == 5
    assert summary["done"] == 5
    assert summary["failed"] == 0
    assert summary["skipped"] == 0
    assert summary["effective_k"] == 2
    assert sorted(_marker_lines(marker)) == sorted(clips)

    per_clip = summary["per_clip"]
    assert set(per_clip) == set(clips)
    assert all(info["status"] == "done" for info in per_clip.values())
    assert all(info["seconds"] and info["seconds"] > 0 for info in per_clip.values())
    assert all(info["exit_code"] == 0 for info in per_clip.values())

    executed_sum = sum(info["seconds"] for info in per_clip.values())
    assert summary["executed_seconds_sum"] == pytest.approx(executed_sum, abs=0.05)
    assert summary["wall_clock_s"] >= max(info["seconds"] for info in per_clip.values())
    assert summary["speedup_vs_serial"] is not None and summary["speedup_vs_serial"] > 1.2
    assert sum(row["busy_s"] for row in summary["per_worker"]) == pytest.approx(
        summary["executed_seconds_sum"], abs=0.05
    )

    for info in per_clip.values():
        log_path = Path(info["log"])
        assert log_path.exists()
        assert "fake_worker.py" in log_path.read_text(encoding="utf-8")

    csv_lines = (tmp_path / "out" / "per-clip.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) == 1 + len(clips)


def test_k_is_capped_to_clip_count(tmp_path: Path) -> None:
    code, summary, _ = _run(tmp_path, ["1", "2"], k=5)
    assert code == 0
    assert summary is not None
    assert summary["requested_k"] == 5
    assert summary["effective_k"] == 2


def test_resume_skips_completed_clips_and_only_runs_new_ones(tmp_path: Path) -> None:
    clips = ["1", "2", "3", "4"]
    cmd, marker = _fake_cmd(tmp_path, sleep=0.05)
    out_root = tmp_path / "out"

    code, first, _ = _run(tmp_path, clips, k=2, out_root=out_root, cmd=cmd)
    assert code == 0
    assert first is not None and first["done"] == 4
    assert len(_marker_lines(marker)) == 4
    first_seconds = {clip: first["per_clip"][clip]["seconds"] for clip in clips}

    code, second, _ = _run(tmp_path, clips, k=2, out_root=out_root, cmd=cmd)
    assert code == 0
    assert second is not None
    assert second["done"] == 0
    assert second["skipped"] == 4
    assert second["failed"] == 0
    assert len(_marker_lines(marker)) == 4, "completed clips must not run again"
    assert second["per_clip"]["1"]["checkpoint_seconds"] == first_seconds["1"]
    assert second["executed_seconds_sum"] == 0

    code, third, _ = _run(tmp_path, clips + ["5"], k=2, out_root=out_root, cmd=cmd)
    assert code == 0
    assert third is not None
    assert third["done"] == 1
    assert third["skipped"] == 4
    assert sorted(_marker_lines(marker)) == ["1", "2", "3", "4", "5"]


def test_failed_clip_does_not_stop_other_workers_and_is_retried(tmp_path: Path) -> None:
    clips = ["bad", "2", "1", "4"]
    cmd, marker = _fake_cmd(tmp_path, fail_clip="bad", sleep=0.05)
    out_root = tmp_path / "out"

    code, summary, _ = _run(tmp_path, clips, k=2, out_root=out_root, cmd=cmd)
    assert code == 1
    assert summary is not None
    assert summary["failed"] == 1
    assert summary["done"] == 3
    assert summary["per_clip"]["bad"]["status"] == "failed"
    assert summary["per_clip"]["bad"]["reason"] == "exit_code_3"
    assert summary["per_clip"]["bad"]["exit_code"] == 3
    assert all(summary["per_clip"][clip]["status"] == "done" for clip in ("1", "2", "4"))
    # "bad" is first in its shard, so worker 0 must carry on with clip "1" after it fails.
    assert summary["per_worker"][0]["clips"] == ["bad", "1"]
    assert summary["per_worker"][0]["failed"] == 1
    assert summary["per_worker"][0]["done"] == 1

    checkpoint = json.loads((out_root / "checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["clips"]["bad"]["status"] == "failed"
    assert checkpoint["clips"]["1"]["status"] == "done"

    # Re-running the same command skips the three successes and retries only the failure.
    code, retry, _ = _run(tmp_path, clips, k=2, out_root=out_root, cmd=cmd)
    assert code == 1
    assert retry is not None
    assert retry["skipped"] == 3
    assert retry["failed"] == 1
    assert retry["done"] == 0
    assert _marker_lines(marker).count("bad") == 2
    assert _marker_lines(marker).count("1") == 1
    assert retry["per_clip"]["bad"]["attempts"] == 2


def test_timeout_marks_clip_failed_without_hanging(tmp_path: Path) -> None:
    cmd, marker = _fake_cmd(tmp_path, sleep=30)
    code, summary, _ = _run(tmp_path, ["slow"], extra=["--timeout", "0.4"], cmd=cmd)
    assert code == 1
    assert summary is not None
    assert summary["per_clip"]["slow"]["status"] == "failed"
    assert summary["per_clip"]["slow"]["reason"] == "timeout"
    assert summary["wall_clock_s"] < 10
    assert _marker_lines(marker) == ["slow"]


def test_duplicate_clips_are_rejected_before_anything_runs(tmp_path: Path) -> None:
    cmd, marker = _fake_cmd(tmp_path)
    code, summary, _ = _run(tmp_path, ["1", "2", "1"], cmd=cmd)
    assert code == 2
    assert summary is None
    assert _marker_lines(marker) == []


def test_changed_cmd_on_resume_requires_force(tmp_path: Path) -> None:
    clips = ["1", "2"]
    cmd, marker = _fake_cmd(tmp_path, sleep=0.01)
    out_root = tmp_path / "out"
    code, _, _ = _run(tmp_path, clips, out_root=out_root, cmd=cmd)
    assert code == 0

    # Remove the first summary so the mismatch check proves nothing new was written.
    (out_root / "summary.json").unlink()
    code, summary, _ = _run(tmp_path, clips, out_root=out_root, cmd=cmd + " # variant")
    assert code == 2
    assert summary is None
    assert not (out_root / "summary.json").exists()
    assert len(_marker_lines(marker)) == 2

    code, forced, _ = _run(
        tmp_path, clips, out_root=out_root, cmd=cmd + " # variant", extra=["--force"]
    )
    assert code == 0
    assert forced is not None
    assert forced["done"] == 2
    assert len(_marker_lines(marker)) == 4


def test_dry_run_prints_shards_without_running_or_writing(tmp_path: Path, capsys) -> None:
    cmd, marker = _fake_cmd(tmp_path)
    out_root = tmp_path / "out"
    code, _, _ = _run(
        tmp_path, ["1", "2", "3"], k=2, out_root=out_root, cmd=cmd, extra=["--dry-run"]
    )
    assert code == 0
    assert not out_root.exists()
    assert _marker_lines(marker) == []

    output = capsys.readouterr().out
    assert "[kclip] w0: 1 3" in output
    assert "[kclip] w1: 2" in output
    rendered_lines = [line for line in output.splitlines() if line.startswith("    ")]
    assert len(rendered_lines) == 3
    assert all("{clip}" not in line and "{out}" not in line for line in rendered_lines)


def test_cmd_without_clip_placeholder_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run_kclip.main(["--cmd", "true", "--clips", "1"])
    assert excinfo.value.code == 2


# --------------------------------------------------------------------------- gpu sampling


def test_gpu_sampler_records_rows_from_injected_nvidia_smi(tmp_path: Path) -> None:
    fake_smi = tmp_path / "fake-nvidia-smi"
    fake_smi.write_text(
        '#!/bin/sh\necho "2026-12-02T00:00:00Z, 0, 42, 1234, 24564, 55"\n',
        encoding="utf-8",
    )
    fake_smi.chmod(0o755)

    cmd, _ = _fake_cmd(tmp_path, sleep=2.5)
    out_root = tmp_path / "out"
    code, summary, _ = _run(
        tmp_path,
        ["1", "2"],
        k=2,
        out_root=out_root,
        cmd=cmd,
        extra=["--sample-gpu", "--gpu-interval", "0.05", "--nvidia-smi", str(fake_smi)],
    )
    assert code == 0
    assert summary is not None
    assert summary["gpu"]["enabled"] is True
    assert summary["gpu"]["error"] is None
    assert summary["gpu"]["samples"] >= 2

    lines = (out_root / "gpu-samples.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == run_kclip.GPU_CSV_HEADER
    assert len(lines) >= 3
    assert all(line.split(",")[2].strip() == "0" for line in lines[1:])


def test_missing_nvidia_smi_does_not_fail_the_run(tmp_path: Path) -> None:
    cmd, _ = _fake_cmd(tmp_path, sleep=0.05)
    out_root = tmp_path / "out"
    code, summary, _ = _run(
        tmp_path,
        ["1"],
        out_root=out_root,
        cmd=cmd,
        extra=[
            "--sample-gpu",
            "--gpu-interval",
            "0.05",
            "--nvidia-smi",
            str(tmp_path / "does-not-exist"),
        ],
    )
    assert code == 0
    assert summary is not None
    assert summary["gpu"]["enabled"] is True
    assert summary["gpu"]["error"] is not None
