"""Preflight gate: six checks, the receipt, and the launcher that requires it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import preflight_run as preflight
from scripts import run_with_preflight

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _pinned_batch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every scenario runs with the reproducibility pin, except where removed."""
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "1")
    monkeypatch.setenv("EBQWEN_BATCH_LIMIT", "1")


ARM0_SWITCHES: dict[str, Any] = {
    "PLAYER_LIBRARY_SEGMENT_TRIM_SCORES": None,
    "consistency_gate": False,
    "state_aware_team_rules": False,
    "cross_clip_team_model": True,
    "strict_switch_policy": True,
    "stitch_after_l1a": True,
}

TREE_FILES = {
    "run_real_batches.py": "# entry\n",
    "scripts/ingest_lal_min_162.py": "# ingest\n",
    "app/__init__.py": "",
    "app/features/example.py": "VALUE = 1\n",
}


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=test",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def _make_tree(tmp_path: Path, *, git: bool = True) -> Path:
    tree = tmp_path / "tree"
    for rel, text in TREE_FILES.items():
        _write(tree / rel, text)
    if git:
        _git(tree, "init", "-q", "-b", "main")
        _git(tree, "add", "-A")
        _git(tree, "commit", "-q", "-m", "init")
    return tree


def _fingerprints(tree: Path, tmp_path: Path) -> tuple[dict[str, str], Path]:
    path = tmp_path / "expected-source-fingerprints.json"
    preflight.emit_fingerprints(tree, path)
    return preflight.load_fingerprints(path), path


def _assets(tmp_path: Path) -> dict[str, list[str]]:
    files = {
        "videos": "assets/video-3.mp4",
        "tracks": "assets/track-3.jsonl",
        "video_meta": "assets/video_meta-3.json",
        "model_weights": "assets/vit.pth",
        "drift_scores": "assets/drift-scores.json",
    }
    for rel in files.values():
        _write(tmp_path / rel, f"payload for {rel}\n")
    return {kind: [rel] for kind, rel in files.items()}


def _write_manifest(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "run.manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _passing_payload(tmp_path: Path, tree: Path, *, commit: str | None = None) -> dict[str, Any]:
    _, fingerprint_path = _fingerprints(tree, tmp_path)
    payload: dict[str, Any] = {
        "schema": "test-run-manifest",
        "switches": dict(ARM0_SWITCHES),
        "assets": _assets(tmp_path),
        "source_fingerprints": str(fingerprint_path),
    }
    if commit is not None:
        payload["source"] = {"commit": commit}
    return payload


def _run(
    tmp_path: Path,
    tree: Path,
    payload: dict[str, Any],
    *,
    fingerprints: dict[str, str] | None = None,
    switches: dict[str, Any] | None = None,
    entry: str | None = None,
    min_free_bytes: int = 0,
    run_root: Path | None = None,
) -> dict[str, Any]:
    manifest_path = _write_manifest(tmp_path, payload)
    if fingerprints is None:
        emitted = tmp_path / "expected-source-fingerprints.json"
        if not emitted.exists():
            preflight.emit_fingerprints(tree, emitted)
        fingerprints = preflight.load_fingerprints(emitted)
    return preflight.run_preflight(
        source_root=tree,
        run_root=run_root or (tmp_path / "run"),
        manifest=payload,
        manifest_path=manifest_path,
        manifest_sha=preflight.sha256_file(manifest_path),
        switches=payload.get("switches") if switches is None else switches,
        fingerprints=fingerprints,
        fingerprint_origin=str(tmp_path / "expected-source-fingerprints.json"),
        entry=entry or preflight.DEFAULT_ENTRY,
        asset_root=tmp_path,
        min_free_bytes=min_free_bytes,
    )


def _check(report: dict[str, Any], check_id: str) -> dict[str, Any]:
    return next(check for check in report["checks"] if check["id"] == check_id)


def _assert_failed(report: dict[str, Any], check_id: str, needle: str) -> None:
    check = _check(report, check_id)
    assert check["status"] == "FAIL", check
    assert any(needle in error for error in check["errors"]), check["errors"]
    assert report["status"] == "FAIL"


# --------------------------------------------------------------------------- #
# All five together
# --------------------------------------------------------------------------- #
def test_all_checks_pass_on_a_clean_declared_tree(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    assert report["status"] == "PASS", [c for c in report["checks"] if c["status"] != "PASS"]
    assert [check["id"] for check in report["checks"]] == [
        "tree_identity",
        "tree_clean",
        "switches",
        "batch_pin",
        "assets",
        "run_root",
    ]
    assert report["self_sha256"] == preflight.canonical_sha256(report)


def test_batch_pin_fails_when_the_env_is_not_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PLAYER_LIBRARY_APPEARANCE_BATCH", raising=False)
    monkeypatch.delenv("EBQWEN_BATCH_LIMIT", raising=False)
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    _assert_failed(report, "batch_pin", "expected 1")


# --------------------------------------------------------------------------- #
# 1. Tree identity
# --------------------------------------------------------------------------- #
def test_tree_identity_detects_a_modified_file(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    fingerprints = preflight.load_fingerprints(Path(payload["source_fingerprints"]))
    _write(tree / "app/features/example.py", "VALUE = 2\n")
    report = _run(tmp_path, tree, payload, fingerprints=fingerprints)
    _assert_failed(report, "tree_identity", "source fingerprint mismatch")
    assert _check(report, "tree_identity")["evidence"]["mismatches"][0]["path"] == (
        "app/features/example.py"
    )


def test_tree_identity_detects_missing_and_uncovered_files(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    fingerprints = preflight.load_fingerprints(Path(payload["source_fingerprints"]))
    (tree / "app/features/example.py").unlink()
    _write(tree / "app/features/planted.py", "PATCH = True\n")
    report = _run(tmp_path, tree, payload, fingerprints=fingerprints)
    check = _check(report, "tree_identity")
    assert check["status"] == "FAIL"
    assert any("missing" in error for error in check["errors"])
    assert any("not covered" in error and "planted.py" in error for error in check["errors"])


def test_tree_identity_rejects_a_symlinked_source_file(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    fingerprints = preflight.load_fingerprints(Path(payload["source_fingerprints"]))
    elsewhere = tmp_path / "elsewhere.py"
    _write(elsewhere, "VALUE = 1\n")
    (tree / "app/features/example.py").unlink()
    (tree / "app/features/example.py").symlink_to(elsewhere)
    report = _run(tmp_path, tree, payload, fingerprints=fingerprints)
    _assert_failed(report, "tree_identity", "symlink")


def test_tree_identity_requires_the_fingerprint_list(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), fingerprints={})
    _assert_failed(report, "tree_identity", "no expected source fingerprints declared")


# --------------------------------------------------------------------------- #
# 2. Tree clean
# --------------------------------------------------------------------------- #
def test_tree_clean_detects_an_undeclared_file(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    fingerprints = preflight.load_fingerprints(Path(payload["source_fingerprints"]))
    _write(tree / "app/features/planted.py", "PATCH = True\n")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-q", "-m", "planted")
    report = _run(tmp_path, tree, payload, fingerprints=fingerprints)
    _assert_failed(report, "tree_clean", "absent from the manifest")


def test_tree_clean_detects_a_dirty_work_tree(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    _write(tree / "app/features/example.py", "VALUE = 2\n")
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "tree_clean", "git status is not clean")


def test_tree_clean_requires_a_git_work_tree(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path, git=False)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    _assert_failed(report, "tree_clean", "not a git work tree")


def test_tree_clean_compares_the_declared_commit(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    payload["source"] = {"commit": "0" * 40}
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "tree_clean", "does not match the declared commit")


# --------------------------------------------------------------------------- #
# 3. Switches
# --------------------------------------------------------------------------- #
def test_switches_accept_the_arm_block(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    check = _check(report, "switches")
    assert check["status"] == "PASS", check["errors"]
    assert check["evidence"]["entry"] == preflight.DEFAULT_ENTRY


def test_switches_reject_an_unknown_key(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    switches = {**ARM0_SWITCHES, "consistency_gte": False}
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), switches=switches)
    _assert_failed(report, "switches", "unknown switch")


def test_switches_reject_an_unexposed_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from app.features import switch_registry

    hidden = replace(
        switch_registry.BY_NAME["state_aware_team_rules"],
        exposed=False,
        blocked_by="test-only",
    )
    monkeypatch.setitem(switch_registry.BY_MANIFEST_KEY, "state_aware_team_rules", hidden)
    tree = _make_tree(tmp_path)
    switches = {**ARM0_SWITCHES, "state_aware_team_rules": True}
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), switches=switches)
    _assert_failed(report, "switches", "no entry can set it")


def test_switches_accept_the_exposed_state_aware_switch(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    switches = {**ARM0_SWITCHES, "state_aware_team_rules": True}
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), switches=switches)
    check = _check(report, "switches")
    assert check["status"] == "PASS", check["errors"]


def test_switches_reject_a_flag_the_entry_does_not_have(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    switches = {**ARM0_SWITCHES, "role_team_admission": True}
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), switches=switches)
    _assert_failed(report, "switches", "has no way to set this switch")


def test_switches_reject_an_entry_outside_the_source_root(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    outside = tmp_path / "other-entry.py"
    _write(outside, "")
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), entry=str(outside))
    _assert_failed(report, "switches", "outside the source root")


def test_switches_reject_a_missing_block(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    del payload["switches"]
    manifest_path = _write_manifest(tmp_path, payload)
    fingerprints = preflight.load_fingerprints(Path(payload["source_fingerprints"]))
    report = preflight.run_preflight(
        source_root=tree,
        run_root=tmp_path / "run",
        manifest=payload,
        manifest_path=manifest_path,
        manifest_sha=preflight.sha256_file(manifest_path),
        switches=None,
        fingerprints=fingerprints,
        fingerprint_origin="test",
        entry=preflight.DEFAULT_ENTRY,
        asset_root=tmp_path,
        min_free_bytes=0,
    )
    _assert_failed(report, "switches", "no switches block declared")


# --------------------------------------------------------------------------- #
# 4. Assets
# --------------------------------------------------------------------------- #
def test_assets_accept_all_five_kinds(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    check = _check(report, "assets")
    assert check["status"] == "PASS", check["errors"]
    assert set(check["evidence"]["kinds"]) == set(preflight.ASSET_KINDS)


def test_assets_reject_a_missing_kind(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    del payload["assets"]["drift_scores"]
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "assets", "'drift_scores' is missing or empty")


def test_assets_reject_a_missing_path(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    payload["assets"]["videos"] = ["assets/not-there.mp4"]
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "assets", "missing asset")


def test_assets_reject_a_sha_mismatch(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    payload["assets"]["model_weights"] = [{"path": "assets/vit.pth", "sha256": "0" * 64}]
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "assets", "sha256 mismatch")


def test_assets_reject_an_unknown_kind(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    payload["assets"]["drift_score"] = ["assets/drift-scores.json"]
    report = _run(tmp_path, tree, payload)
    _assert_failed(report, "assets", "unknown asset kind")


# --------------------------------------------------------------------------- #
# 5. Run root
# --------------------------------------------------------------------------- #
def test_run_root_is_created_and_recorded(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    run_root = tmp_path / "fresh" / "run-1"
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), run_root=run_root)
    check = _check(report, "run_root")
    assert check["status"] == "PASS", check["errors"]
    assert check["evidence"]["created"] is True
    assert check["evidence"]["writable"] is True
    assert check["evidence"]["df_before"] and check["evidence"]["df_after"]


def test_run_root_below_the_free_space_threshold_fails(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(
        tmp_path,
        tree,
        _passing_payload(tmp_path, tree),
        min_free_bytes=1 << 62,
    )
    _assert_failed(report, "run_root", "below the threshold")


def test_run_root_that_is_a_file_fails(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    not_a_dir = tmp_path / "run-file"
    _write(not_a_dir, "x")
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree), run_root=not_a_dir)
    _assert_failed(report, "run_root", "not a directory")


# --------------------------------------------------------------------------- #
# Receipt and CLI
# --------------------------------------------------------------------------- #
def _cli_args(tmp_path: Path, tree: Path, payload: dict[str, Any]) -> list[str]:
    manifest_path = _write_manifest(tmp_path, payload)
    return [
        "--manifest",
        str(manifest_path),
        "--run-root",
        str(tmp_path / "run"),
        "--source-root",
        str(tree),
        "--asset-root",
        str(tmp_path),
        "--min-free-gib",
        "0",
    ]


def test_cli_writes_the_receipt_only_on_pass(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    assert preflight.main(_cli_args(tmp_path, tree, payload)) == 0
    receipt = tmp_path / "run" / "preflight.json"
    assert receipt.is_file()
    document = json.loads(receipt.read_text(encoding="utf-8"))
    assert document["status"] == "PASS"
    assert document["self_sha256"] == preflight.canonical_sha256(document)
    capsys.readouterr()


def test_cli_writes_nothing_when_a_check_fails(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    payload["switches"]["playpen_mode"] = True
    assert preflight.main(_cli_args(tmp_path, tree, payload)) == 1
    assert not (tmp_path / "run" / "preflight.json").exists()
    assert "FAILED; no preflight.json written" in capsys.readouterr().err


def test_cli_accepts_inline_switches(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    args = _cli_args(tmp_path, tree, payload)
    args += ["--switches", json.dumps({"unknown_switch": True})]
    assert preflight.main(args) == 1
    assert "unknown switch" in capsys.readouterr().err


def test_emit_fingerprints_covers_the_required_files(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    target = tmp_path / "expected.json"
    document = preflight.emit_fingerprints(tree, target)
    assert document["schema"] == preflight.FINGERPRINT_SCHEMA
    assert set(preflight.REQUIRED_FILES) <= set(document["source_sha256"])
    assert "app/features/example.py" in document["source_sha256"]


def test_cli_emit_fingerprints_needs_no_manifest(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    target = tmp_path / "expected.json"
    code = preflight.main(["--emit-fingerprints", str(target), "--source-root", str(tree)])
    assert code == 0
    assert target.is_file()
    assert "files" in capsys.readouterr().out


ARM_YAML = """\
schema: arm-config-v1
name: arm0
clips: ["3"]
env:
  PLAYER_LIBRARY_DECISION_MODE: legacy
  PLAYER_LIBRARY_APPEARANCE_AGGREGATION: medoid
  PLAYER_LIBRARY_SEGMENT_TRIM_SCORES: null
entries:
  scripts/ingest_lal_min_162.py:
    flags:
      --strict-switch-policy: true
      --consistency-gate: false
      --cross-clip-team-model: false
      --stitch-after-l1a: false
      --number-timeline-rescue: false
      --defer-identity-oscillation: false
"""


def _write_arm(tmp_path: Path) -> Path:
    path = tmp_path / "arm0.yaml"
    path.write_text(ARM_YAML, encoding="utf-8")
    return path


def test_arm_block_is_derived_from_the_arm_flags(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    args = _cli_args(tmp_path, tree, payload) + ["--arm", str(_write_arm(tmp_path))]
    assert preflight.main(args) == 0
    capsys.readouterr()
    receipt = json.loads((tmp_path / "run" / "preflight.json").read_text(encoding="utf-8"))
    assert receipt["arm"]["name"] == "arm0"
    assert receipt["switches"]["strict_switch_policy"] is True
    assert receipt["switches"]["decision_mode"] == "legacy"
    assert receipt["switches"]["segment_trim"] is None


def test_arm_and_switches_are_mutually_exclusive(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    args = _cli_args(tmp_path, tree, payload)
    args += ["--arm", str(_write_arm(tmp_path)), "--switches", "{}"]
    assert preflight.main(args) == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_arm_for_an_entry_it_does_not_declare_is_refused(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    args = _cli_args(tmp_path, tree, payload)
    args += ["--arm", str(_write_arm(tmp_path)), "--entry", "run_real_batches.py"]
    assert preflight.main(args) == 2
    assert "does not declare entry" in capsys.readouterr().err


def test_self_sha256_detects_tampering(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path)
    report = _run(tmp_path, tree, _passing_payload(tmp_path, tree))
    tampered = {**report, "status": "PASS", "run_root": "/somewhere/else"}
    assert preflight.canonical_sha256(tampered) != report["self_sha256"]


# --------------------------------------------------------------------------- #
# Launcher: no receipt, no run
# --------------------------------------------------------------------------- #
def _wrapper(run_root: Path, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_with_preflight.py"),
            "--run-root",
            str(run_root),
            "--",
            *command,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_launcher_refuses_without_an_end_to_end_receipt(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    result = _wrapper(tmp_path / "run", sys.executable, "-c", f"open({str(marker)!r}, 'w').close()")
    assert result.returncode == run_with_preflight.REFUSED
    assert "no preflight.json" in result.stderr
    assert not marker.exists()


def test_launcher_runs_after_a_passing_preflight(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    assert preflight.main(_cli_args(tmp_path, tree, payload)) == 0
    capsys.readouterr()

    result = _wrapper(tmp_path / "run", sys.executable, "-c", "print('BATCH-RAN')")
    assert result.returncode == 0, result.stderr
    assert "BATCH-RAN" in result.stdout


def test_launcher_refuses_a_tampered_receipt(tmp_path: Path, capsys) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    assert preflight.main(_cli_args(tmp_path, tree, payload)) == 0
    capsys.readouterr()
    receipt = tmp_path / "run" / "preflight.json"
    document = json.loads(receipt.read_text(encoding="utf-8"))
    document["checks"][0]["errors"] = []
    document["checks"][0]["status"] = "FAIL"
    receipt.write_text(json.dumps(document), encoding="utf-8")

    result = _wrapper(tmp_path / "run", sys.executable, "-c", "print('SHOULD-NOT-RUN')")
    assert result.returncode == run_with_preflight.REFUSED
    assert "SHOULD-NOT-RUN" not in result.stdout


@pytest.mark.parametrize("field", ["run_root", "status", "schema"])
def test_launcher_verifies_receipt_fields(tmp_path: Path, capsys, field: str) -> None:
    tree = _make_tree(tmp_path)
    payload = _passing_payload(tmp_path, tree)
    assert preflight.main(_cli_args(tmp_path, tree, payload)) == 0
    capsys.readouterr()
    receipt = tmp_path / "run" / "preflight.json"
    document = json.loads(receipt.read_text(encoding="utf-8"))
    document[field] = "other" if field != "status" else "FAIL"
    document["self_sha256"] = preflight.canonical_sha256(document)
    receipt.write_text(json.dumps(document), encoding="utf-8")

    errors = run_with_preflight.verify_preflight(receipt, tmp_path / "run")
    assert errors
