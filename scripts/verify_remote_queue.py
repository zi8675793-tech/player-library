#!/usr/bin/env python3
"""CPU-only queue receipts and acceptance. Never runs feature/model inference.

Examples (all outputs are new files):
  uv run python scripts/verify_remote_queue.py verify --existing-local \
    --out manifests/remote-queue-20261202/local-acceptance.manifest.json
  uv run python scripts/verify_remote_queue.py verify --run-dir RETURNED_RUN \
    --out acceptance.manifest.json

Missing evidence is PENDING; corrupt or contradictory evidence is FAIL. Historical
probes never fill holes in a new queue. Labels open only after machine hashes.
The shell queue also uses the preflight/freeze/compare-off/render subcommands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifests/remote-queue-20261202/queue.manifest.json"
sys.path.insert(0, str(ROOT))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with path.with_suffix(".sha256").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha(path)}  {path.name}\n")


def manifest_at(path: Path) -> dict[str, Any]:
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if sha(path) != expected:
        raise ValueError(f"manifest SHA-256 mismatch: {path}")
    return read(path)


def contained(base: Path, rel: str) -> Path:
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"receipt escapes its root: {rel}")
    return path


def verify_hashes(base: Path, hashes: dict[str, str]) -> None:
    if not hashes:
        raise ValueError("empty hash receipt")
    for rel, expected in hashes.items():
        path = contained(base, rel)
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha(path) != expected:
            raise ValueError(f"artifact SHA-256 mismatch: {path}")


def freeze(directory: Path, status: str = "COMPLETE", exit_code: int = 0) -> dict[str, Any]:
    # Do not follow machine-input symlinks back into immutable source data.
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink())
    hashes = {p.relative_to(directory).as_posix(): sha(p) for p in paths}
    result = {
        "schema": "remote-queue-artifacts-v1",
        "status": status,
        "exit_code": exit_code,
        "files": hashes,
    }
    write_new(directory / "artifacts.manifest.json", result)
    return result


def segment_bytes(database: Path) -> tuple[str, int]:
    """Exact stored JSON bytes, ordered by ID, with unambiguous length prefixes."""
    digest = hashlib.sha256()
    count = 0
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for sid, payload in db.execute(
            "SELECT segment_id, segment_json FROM dual_stream_segments ORDER BY segment_id"
        ):
            for value in (sid, payload):
                raw = value.encode("utf-8")
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
            count += 1
    return digest.hexdigest(), count


def compare_off(config: dict[str, Any], gallery: Path, evidence: Path) -> dict[str, Any]:
    reference = config["reference"]
    digest, n = segment_bytes(gallery / "player-library.sqlite3")
    csv_sha = sha(gallery / "segments.csv")
    actual = {p.name: sha(p) for p in evidence.glob("input-*.json")}
    expected = reference["input_manifests"]
    checks = {
        "exact_segment_json_bytes": digest == reference["segment_json_sha256"],
        "segment_count": n == reference["segment_count"],
        "exact_segments_csv_bytes": csv_sha == reference["segments_csv_sha256"],
        "exact_manifest_bytes_and_set": actual == expected,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "reference": reference,
        "actual_segment_json_sha256": digest,
        "actual_segments_csv_sha256": csv_sha,
        "actual_input_manifests": actual,
        "note": "No path/time normalization or semantic equivalence substitutes for bytes.",
    }


def preflight(config: dict[str, Any], trim_scores: Path | None) -> dict[str, Any]:
    pending: list[str] = []
    failures: list[str] = []
    for rel, expected in config["source_sha256"].items():
        p = ROOT / rel
        if not p.is_file():
            pending.append(f"missing code: {rel}")
        elif sha(p) != expected:
            failures.append(f"different code: {rel}")
    for name, spec in config["remote_inputs"].items():
        track = Path(spec["data"]) / "track"
        videos = Path(spec["videos"])
        clips = spec.get("clips") or [str(i) for i in range(1, spec["expected_clips"] + 1)]
        for clip in clips:
            meta_path = track / clip / "video_meta.json"
            if not meta_path.is_file() or not (track / clip / "tracks.jsonl").is_file():
                pending.append(f"{name}: missing machine input clip {clip}")
                continue
            filename = Path(read(meta_path)["input_path"]).name
            video = videos / filename
            if not video.is_file():
                pending.append(f"{name}: missing video {filename}")
    for row in config["okc_videos"]:
        p = Path(config["remote_inputs"]["okc_den_224"]["videos"]) / row["relative_name"]
        if not p.is_file():
            pending.append(f"OKC sync missing: {p.name}")
        elif sha(p) != row["sha256"]:
            failures.append(f"OKC sync conflict: {p.name}")
    for name in ("weights", "ocr_weights", "raw_scores", "recall_games", "recall_manifest"):
        if not Path(config["remote"][name]).exists():
            pending.append(f"missing {name}: {config['remote'][name]}")
    if trim_scores is None or not trim_scores.is_file():
        pending.append("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES: real drift-scores.json required")
    else:
        scores = read(trim_scores)
        if scores.get("schema") != "track-drift-scores-v1" or not scores.get("segments"):
            failures.append("trim scores: wrong schema or empty segments")
        if scores.get("labels_read") is True or scores.get("backend") == "stub":
            failures.append("trim scores: labels/stub cannot be used in a real queue")
    return {
        "status": "FAIL" if failures else ("PENDING" if pending else "PASS"),
        "pending": pending,
        "failures": failures,
        "trim_scores_sha256": sha(trim_scores) if trim_scores and trim_scores.is_file() else None,
    }


def render_pairs(config: dict[str, Any], output: Path, existing: Path | None) -> dict[str, Any]:
    from scripts.build_l2_blind_audit import (
        build_paired_audit_plan,
        load_run_matched_segments,
        render_sheet,
    )

    spec = config["paired"]
    plan, key = spec["plan"], spec["key"]
    generated, generated_key = build_paired_audit_plan(
        load_run_matched_segments(Path(spec["databases"]["baseline"])),
        load_run_matched_segments(Path(spec["databases"]["l2g"])),
        arm_a="baseline",
        arm_b="l2g",
        target_n=80,
        seed=20261202,
    )
    if generated != plan or generated_key != key:
        raise ValueError("build_l2_blind_audit paired plan differs from frozen 79-pair plan")
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "paired-plan.manifest.json", {"plan": plan, "key": key})
    copied, rendered = [], []
    for item, key_row in zip(plan, key, strict=True):
        for slot in (1, 2):
            name = f"{item['pair_id']}_slot{slot}.jpg"
            target = output / name
            source = existing / name if existing is not None else None
            if source is not None and source.is_file():
                # Decode before reuse; do not treat a truncated/empty JPEG as completed.
                import cv2

                if cv2.imread(str(source)) is None:
                    raise ValueError(f"invalid existing sheet: {source}")
                shutil.copyfile(source, target)
                copied.append(name)
                continue
            info = item[f"slot_{slot}"]
            arm = key_row[f"slot_{slot}_arm"]
            row = {
                **info,
                "database": spec["databases"][arm],
                "video_path": spec["videos"][str(item["clip"])],
                "n_obs": 0,
            }
            header = (
                f"{item['pair_id']} slot_{slot} | {info['segment_id']} | "
                f"{info['player_name']} #{info['jersey_number']} | {info['duration_s']:.1f}s"
            )
            render_sheet(row, target, boundary_dense=True, header_override=header)
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"render did not produce {target}")
            rendered.append(name)
    result = {
        "status": "PASS",
        "pairs": len(plan),
        "expected_images": len(plan) * 2,
        "copied": copied,
        "rendered": rendered,
        "source_plan_sha256": spec["plan_file_sha256"],
    }
    write_new(output / "render.manifest.json", result)
    return result


def module_command(module: str, *args: str) -> list[str]:
    # The 4090D currently has Python 3.10; use the repository's existing shim.
    return [sys.executable, str(ROOT / "run_py310_module.py"), module, *args]


def frozen_gallery(directory: Path) -> Path:
    # Queue receipt includes all Phase A artifacts; check it before any label load.
    receipt = directory / "artifacts.manifest.json"
    frozen = manifest_at(receipt)
    if frozen["status"] != "COMPLETE":
        raise FileNotFoundError(f"unfinished step: {directory}")
    verify_hashes(directory, frozen["files"])
    return directory


def purity(database: Path, expected: str, sources: dict[str, Any]) -> dict[str, Any]:
    from app.evaluation.dataset_purity import (
        load_segments_from_sqlite,
        load_track_labels,
        score_dataset_purity,
    )

    if sha(database) != expected:
        raise ValueError(f"database fingerprint mismatch: {database}")
    meta, rows, conflicts = load_segments_from_sqlite(
        database,
        role_team_path=database.parent / "role-team.json"
        if (database.parent / "role-team.json").is_file()
        else None,
    )
    annotations = [ROOT / p for p in sources.get("annotations", [])]
    extra = [ROOT / p for p in sources.get("extra_labels", [])]
    missing = [str(p) for p in annotations + extra if not p.is_file()]
    if missing or not annotations + extra:
        return {"status": "PENDING", "corpus": meta, "reason": f"missing labels: {missing}"}
    labels, hygiene = load_track_labels(annotations, extra)
    report = score_dataset_purity(
        rows, labels, corpus_meta=meta, label_meta=hygiene, hard_conflicts=conflicts
    )
    # Distinguish readiness from effect acceptance. Keep segment and obs metrics separate.
    report["status"] = "PASS" if conflicts["all_passed"] else "FAIL"
    return report


def guard(call: Any) -> dict[str, Any]:
    try:
        return call()
    except FileNotFoundError as exc:
        return {"status": "PENDING", "reason": str(exc)}
    except (ValueError, KeyError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        return {"status": "FAIL", "reason": str(exc)}


def gate_report(games: Path, label_manifest: Path, thresholds: dict[str, Any]) -> dict[str, Any]:
    # Execute the existing CPU evaluator against frozen candidate files, never trust summary counts.
    with tempfile.TemporaryDirectory(prefix="remote-queue-gate-") as temp:
        completed = subprocess.run(
            module_command(
                "scripts.eval_l2_physical_gate",
                "--manifest",
                str(label_manifest),
                "--games-root",
                str(games),
                "--boundary-margin",
                "15",
                "--out",
                temp,
            ),
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            if "FileNotFoundError" in completed.stderr:
                raise FileNotFoundError(completed.stderr[-1500:])
            raise ValueError(completed.stderr[-1500:])
        report = read(Path(temp) / "gate.json")
    s1, s2 = report["stage1_candidate_generation"], report["stage2_arbitration"]
    checks = {
        "scope": (report["positive_n"], report["negative_n"]) == (16, 55),
        "stage1_recall": s1["candidate_recall"] >= thresholds["stage1_min_recall"],
        "stage2_tp": s2["tp"] >= thresholds["stage2_min_tp"],
        "stage2_fp": s2["fp"] <= thresholds["stage2_max_fp"],
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "thresholds": thresholds,
        "report": report,
    }


def recall(config: dict[str, Any], run: Path) -> dict[str, Any]:
    stage = frozen_gallery(run / "02-recall")
    inference = stage / "run/inference"
    outputs = read(inference / "frozen-hashes.json")["outputs"]
    verify_hashes(inference, outputs)
    new = gate_report(
        inference / "games", ROOT / config["evaluation"]["recall_manifest"], config["gates"]
    )
    # Baseline candidates are copied into the queue so return verification is self-contained.
    old = gate_report(
        stage / "baseline-games", ROOT / config["evaluation"]["recall_manifest"], config["gates"]
    )
    return {
        "status": new["status"],
        "calibrated": new,
        "baseline": old,
        "note": "Stage 1 candidate recall and Stage 2 conditional/end-to-end recall are separate.",
    }


def paired_report(
    config: dict[str, Any], directory: Path, *, require_images: bool
) -> dict[str, Any]:
    from scripts.score_blind_audit import score_payload

    spec = config["paired"]
    expected = {f"{p['pair_id']}_slot{i}.jpg" for p in spec["plan"] for i in (1, 2)}
    missing = sorted(name for name in expected if not (directory / name).is_file())
    verdict = directory / "verdicts.json"
    if not verdict.is_file():
        return {
            "status": "PENDING",
            "pairs": len(spec["plan"]),
            "missing_images": len(missing),
            "missing_image_names": missing,
            "reason": "79-pair blind verdicts missing",
        }
    payload = read(verdict)
    if payload.get("plan_sha256") != spec["plan_canonical_sha256"]:
        raise ValueError("verdicts do not identify the frozen 79-pair plan")
    rater2 = directory / "rater2.json"
    report = score_payload(
        payload,
        arm_a="baseline",
        arm_b="l2g",
        blinding_key=spec["key"],
        rater2_payload=read(rater2) if rater2.is_file() else None,
    )
    count = report["paired_comparison"]["n_pairs"]
    complete = count == len(spec["plan"]) and (not require_images or not missing)
    a, b = report["arms"]["baseline"], report["arms"]["l2g"]
    passes = b["identity_error_rate"] <= a["identity_error_rate"]
    return {
        "status": ("PASS" if passes else "FAIL") if complete else "PENDING",
        "expected_pairs": len(spec["plan"]),
        "completed_pairs": count,
        "missing_images": len(missing),
        "report": report,
        "note": "double_bbox is separate from identity_error; old 33-pair scores are not 79-pair results.",
    }


def mupnit(config: dict[str, Any], run: Path) -> dict[str, Any]:
    spec = config["evaluation"]["mupnit"]
    gallery_root = run / "04-mupnit/galleries"
    for game in config["mupnit_games"]:
        frozen_gallery(run / "04-mupnit" / game)
        verify_hashes(gallery_root / game, read(gallery_root / game / "artifact-hashes.json"))
    required = {k: ROOT / v for k, v in spec.items()}
    for p in required.values():
        if not p.exists():
            raise FileNotFoundError(p)
    # Prepare and score in distinct processes: preparation's truth-denial hook stays isolated.
    with tempfile.TemporaryDirectory(prefix="remote-queue-mupnit-") as temp:
        prepared, scored = Path(temp) / "prepared", Path(temp) / "scored"
        args = [
            "--clip-plan",
            str(required["clip_plan"]),
            "--run",
            f"l2g={gallery_root}",
            "--geometry-dir",
            str(required["geometry"]),
            "--truth-receipts",
            str(required["truth_receipts"]),
            "--out",
            str(prepared),
        ]
        subprocess.run(
            module_command("scripts.eval_mupnit_suite", "prepare", *args),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            module_command(
                "scripts.eval_mupnit_suite",
                "score",
                "--prepared",
                str(prepared),
                "--freeze-sha256",
                sha(prepared / "machine-freeze.json"),
                "--vault",
                str(required["vault"]),
                "--out",
                str(scored),
            ),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        summary = read(scored / "summary.json")
    from app.evaluation.four_dataset_suite import _evaluate_mupnit_card

    return _evaluate_mupnit_card(summary, run_name="l2g")


def acceptance(config: dict[str, Any], run: Path | None, existing: bool) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for name in ("test10", "lal_min_162", "okc_den_224"):

        def evaluate(name: str = name) -> dict[str, Any]:
            if run is None:
                raise FileNotFoundError("new queue run not provided")
            rel = {"test10": "01-trim/off", "lal_min_162": "04-lal", "okc_den_224": "04-okc"}[name]
            stage = frozen_gallery(run / rel)
            gallery = stage / "gallery"
            hashes = read(gallery / "artifact-hashes.json")
            verify_hashes(gallery, hashes)
            result = purity(
                gallery / "player-library.sqlite3",
                hashes["player-library.sqlite3"],
                config["evaluation"][name],
            )
            clips = read(stage / "evidence/run-config.json")["clips"]
            required_n = config["remote_inputs"][name]["expected_clips"]
            if len(set(clips)) != required_n:
                result.update(
                    status="PENDING", reason=f"incomplete clips: {len(set(clips))}/{required_n}"
                )
            result["observed_clips"] = len(set(clips))
            result["scope"] = "new cold-start L2g queue"
            target = config["gates"].get(f"{name}_segment_coverage")
            if target is not None and "labeled_segment_level" in result:
                rate = result["corpus"]["segment_assignment_rate"]
                result["coverage_gate"] = {
                    "metric": "segment_assignment_rate",
                    "target": target,
                    "observed": rate,
                    "status": "PASS" if rate >= target else "FAIL",
                }
                if rate < target:
                    result["status"] = "FAIL"
            return result

        datasets[name] = guard(evaluate)
    datasets["mupnit_5games"] = (
        guard(lambda: mupnit(config, run))
        if run
        else {"status": "PENDING", "reason": "new five-game queue outputs missing"}
    )
    trim = {"status": "PENDING", "reason": "new trim A/B outputs missing"}
    if run:

        def check_trim() -> dict[str, Any]:
            off, on = frozen_gallery(run / "01-trim/off"), frozen_gallery(run / "01-trim/on")
            proof = compare_off(config, off / "gallery", off / "evidence")
            if proof != read(off / "off-proof.manifest.json"):
                raise ValueError("off byte-comparison proof was not reproduced")
            for arm in (off, on):
                context = manifest_at(arm / "context.manifest.json")
                if context["arm"] != arm.name:
                    raise ValueError("trim arm context mismatch")
            if manifest_at(off / "context.manifest.json")["trim_scores_sha256"] is not None:
                raise ValueError("off arm inherited trim scores")
            if not manifest_at(on / "context.manifest.json")["trim_scores_sha256"]:
                raise ValueError("on arm did not enable real trim scores")
            return {
                "status": proof["status"],
                "off_byte_proof": proof,
                "on_segment_json_sha256": segment_bytes(on / "gallery/player-library.sqlite3")[0],
            }

        trim = guard(check_trim)
    paired = (
        guard(lambda: paired_report(config, run / "03-paired/sheets", require_images=True))
        if run
        else {"status": "PENDING", "reason": "new render run and blind verdicts missing"}
    )
    result = {
        "schema": "remote-queue-acceptance-v1",
        "run": str(run) if run else None,
        "status": "PENDING",
        "four_dataset_matrix": datasets,
        "trim_ab": trim,
        "two_stage_recall": guard(lambda: recall(config, run))
        if run
        else {"status": "PENDING", "reason": "calibrated OCR inference freeze missing"},
        "paired_mcnemar": paired,
        "benchmark70": {
            "status": "PENDING",
            "reason": "no-leak weight proof and formal frozen score required",
        },
    }
    if existing:
        probes = {}
        for name, spec in config["local_probes"].items():
            probes[name] = guard(
                lambda spec=spec, name=name: purity(
                    ROOT / spec["database"], spec["sha256"], config["evaluation"][name]
                )
            )
            probes[name]["scope"] = spec["scope"]
        result["existing_local_only"] = {
            "note": "Historical heterogeneous inputs, excluded from new queue acceptance.",
            "datasets": probes,
            "legacy_l2_gate": guard(
                lambda: gate_report(
                    ROOT / config["local_gate_games"],
                    ROOT / config["evaluation"]["recall_manifest"],
                    config["gates"],
                )
            ),
            "paired_79": guard(
                lambda: paired_report(
                    config, ROOT / "var/eval-blind/paired-test10", require_images=True
                )
            ),
        }
    cards = [*datasets.values(), trim, result["two_stage_recall"], paired]
    result["status"] = (
        "FAIL"
        if any(c["status"] == "FAIL" for c in cards)
        else ("PASS" if all(c["status"] == "PASS" for c in cards) else "PENDING")
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("verify", "preflight", "freeze", "compare-off", "render", "context")
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--trim-scores", type=Path)
    parser.add_argument("--existing-sheets", type=Path)
    parser.add_argument("--existing-local", action="store_true")
    parser.add_argument("--status", default="COMPLETE")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--arm", choices=("off", "on"))
    args = parser.parse_args()
    try:
        config = manifest_at(args.manifest)
        if args.action == "freeze":
            result = freeze(args.directory, args.status, args.exit_code)
        elif args.action == "preflight":
            result = preflight(config, args.trim_scores)
        elif args.action == "compare-off":
            result = compare_off(config, args.gallery, args.evidence)
        elif args.action == "render":
            result = render_pairs(config, args.directory, args.existing_sheets)
        elif args.action == "context":
            result = {
                "arm": args.arm,
                "trim_scores_sha256": sha(args.trim_scores) if args.trim_scores else None,
                "environment": {
                    k: v for k, v in os.environ.items() if k in config["record_environment"]
                },
                "source_sha256": config["source_sha256"],
            }
        else:
            result = acceptance(config, args.run_dir, args.existing_local)
        if args.out:
            write_new(args.out, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return (
            1
            if result.get("status") == "FAIL"
            else (2 if args.action == "preflight" and result["status"] == "PENDING" else 0)
        )
    except (OSError, ValueError, KeyError) as exc:
        print(
            json.dumps({"status": "FAIL", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
