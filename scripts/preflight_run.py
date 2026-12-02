#!/usr/bin/env python3
"""Hard gate in front of a batch run: prove tree, switches, assets and run root.

Five checks run in order; any failure exits non-zero and writes **no**
``preflight.json``:

1. ``tree_identity`` -- every file declared in the expected-source-fingerprints
   list has the declared SHA-256, and the list covers ``app/**``,
   ``run_real_batches.py`` and ``scripts/ingest_lal_min_162.py``.
2. ``tree_clean`` -- the run tree contains no file inside the declared scope
   that the manifest does not list (a hand patch is a failure), and
   ``git status --porcelain`` is empty (HEAD must match a declared commit).
3. ``switches`` -- the manifest's ``switches`` block passes
   ``switch_registry.validate_manifest_switches`` for the entry; unknown keys
   and switches the entry cannot set fail.
4. ``assets`` -- videos / tracks / video_meta / model weights / drift scores
   all exist and carry a SHA-256 (declared values must match).
5. ``run_root`` -- the run root is writable and has at least
   ``--min-free-gib`` free (default 10 GiB); ``df`` is recorded before/after.

On success the report is written atomically to ``<run_root>/preflight.json``
with every check's evidence and its own canonical SHA-256.
``scripts/run_with_preflight.py`` refuses to launch a batch without it.

Examples::

    uv run python scripts/preflight_run.py --manifest run.manifest.json \\
        --run-root var/my-task/run-20261202T120000Z
    uv run python scripts/preflight_run.py --manifest run.manifest.json \\
        --switches '{"strict_switch_policy": true}' --run-root /tmp/run
    uv run python scripts/preflight_run.py --emit-fingerprints expected.json

``--switches`` accepts an inline JSON object or a path to a JSON/YAML file.
``--arm`` takes a ``configs/arms/*.yaml`` path (or a bare arm name) and derives
the switches block from the arm's flags and environment; combine it with
``--manifest`` for the declared file list, assets and commit.  A preflight with
only ``--switches`` cannot prove checks 1 and 4 and therefore fails; it is a
switch-reachability probe.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "preflight-run-v1"
FINGERPRINT_SCHEMA = "expected-source-fingerprints-v1"
SELF_SHA_RULE = (
    "sha256 over canonical JSON (sort_keys=True, separators=(',', ':'), "
    "ensure_ascii=False) of this document with self_sha256 removed"
)

REQUIRED_FILES = ("run_real_batches.py", "scripts/ingest_lal_min_162.py")
DEFAULT_SCOPE = ("app/**", *REQUIRED_FILES)
DEFAULT_ENTRY = "scripts/ingest_lal_min_162.py"
DEFAULT_MIN_FREE_GIB = 10.0

ASSET_KINDS = ("videos", "tracks", "video_meta", "model_weights", "drift_scores")
IGNORED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
IGNORED_NAMES = {".DS_Store"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}

MAX_LISTED = 50


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(document: Mapping[str, Any]) -> str:
    body = {key: value for key, value in document.items() if key != "self_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_ignored(rel: Path) -> bool:
    return (
        any(part in IGNORED_DIRS for part in rel.parts)
        or rel.name in IGNORED_NAMES
        or rel.suffix in IGNORED_SUFFIXES
    )


def iter_scope_files(source_root: Path, scope: Sequence[str]) -> dict[str, Path]:
    """Map repo-relative POSIX path -> absolute path for every scoped file."""
    files: dict[str, Path] = {}
    for pattern in scope:
        if pattern.endswith("/**"):
            base = source_root / pattern[: -len("/**")]
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                rel = path.relative_to(source_root)
                if (path.is_file() or path.is_symlink()) and not is_ignored(rel):
                    files[rel.as_posix()] = path
        else:
            path = source_root / pattern
            if path.exists() or path.is_symlink():
                files[Path(pattern).as_posix()] = path
    return files


def _read_json_or_yaml(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text)
    return json.loads(text)


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _summarize(errors: list[str], limit: int = MAX_LISTED) -> list[str]:
    if len(errors) <= limit:
        return list(errors)
    return [*errors[:limit], f"... {len(errors) - limit} more"]


# --------------------------------------------------------------------------- #
# Inputs: manifest, switches, expected fingerprints
# --------------------------------------------------------------------------- #
def load_manifest(path: Path) -> tuple[dict[str, Any], str]:
    """Return (manifest, sha256). A YAML arm file is accepted like JSON."""
    data = _read_json_or_yaml(path)
    if not _is_mapping(data):
        raise ValueError(f"manifest must be a mapping: {path}")
    return dict(data), sha256_file(path)


def load_switches_argument(value: str) -> dict[str, Any]:
    """Parse ``--switches``: inline JSON object or a JSON/YAML file path."""
    stripped = value.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
    else:
        data = _read_json_or_yaml(Path(value).expanduser())
    if not _is_mapping(data):
        raise ValueError("switches must be a JSON/YAML object")
    return dict(data)


def load_fingerprints(path: Path) -> dict[str, str]:
    """Read a declared ``{relative path: sha256}`` map from any known shape."""
    data = _read_json_or_yaml(path)
    if not _is_mapping(data):
        raise ValueError(f"fingerprints must be a mapping: {path}")
    for key in ("source_sha256", "file_sha256", "files", "sha256"):
        candidate = data.get(key)
        if _is_mapping(candidate):
            return _normalize_fingerprints(candidate, path)
    if all(isinstance(value, str) for value in data.values()):
        return _normalize_fingerprints(data, path)
    raise ValueError(f"no file->sha256 mapping found in {path}")


def _normalize_fingerprints(raw: Mapping[Any, Any], path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for rel, digest in raw.items():
        if not isinstance(rel, str) or not isinstance(digest, str):
            raise ValueError(f"bad fingerprint entry in {path}: {rel!r}")
        value = digest.lower()
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"bad sha256 for {rel!r} in {path}: {digest!r}")
        result[Path(rel).as_posix()] = value
    return result


def declared_commit(manifest: Mapping[str, Any]) -> str | None:
    source = manifest.get("source")
    if _is_mapping(source):
        for key in ("commit", "head"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    value = manifest.get("commit")
    return value.strip() if isinstance(value, str) and value.strip() else None


def resolve_scope(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    scope = manifest.get("scope")
    if isinstance(scope, str):
        return (scope,)
    if isinstance(scope, list) and all(isinstance(item, str) for item in scope):
        return tuple(scope)
    return DEFAULT_SCOPE


# --------------------------------------------------------------------------- #
# Check 1: tree identity
# --------------------------------------------------------------------------- #
def check_tree_identity(
    source_root: Path, fingerprints: Mapping[str, str] | None, origin: str
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    declared = dict(fingerprints or {})

    if not declared:
        errors.append(
            "no expected source fingerprints declared "
            "(pass --expected-fingerprints or set manifest.source_fingerprints)"
        )

    for required in REQUIRED_FILES:
        if required not in declared:
            errors.append(f"declared fingerprints do not cover required file {required}")

    present = iter_scope_files(source_root, ("app/**",))
    if declared:
        for rel in sorted(present):
            if rel not in declared:
                errors.append(f"app file not covered by declared fingerprints: {rel}")

    mismatches: list[dict[str, str]] = []
    symlinks: list[str] = []
    checked = 0
    for rel, expected in sorted(declared.items()):
        path = source_root / rel
        if path.is_symlink():
            symlinks.append(rel)
            errors.append(f"declared file is a symlink: {rel}")
            continue
        if not path.is_file():
            errors.append(f"declared file is missing: {rel}")
            continue
        try:
            actual = sha256_file(path)
        except OSError as exc:
            errors.append(f"cannot hash {rel}: {exc}")
            continue
        checked += 1
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual})
            errors.append(f"source fingerprint mismatch: {rel}")

    evidence = {
        "source_root": str(source_root),
        "fingerprints_origin": origin,
        "declared_files": len(declared),
        "checked_files": checked,
        "required_files_declared": {rel: rel in declared for rel in REQUIRED_FILES},
        "app_files_present": len(present),
        "mismatches": mismatches[:25],
        "symlinks": symlinks[:25],
    }
    return errors, evidence


# --------------------------------------------------------------------------- #
# Check 2: tree clean
# --------------------------------------------------------------------------- #
def _git(source_root: Path, *args: str) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(source_root), *args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def check_tree_clean(
    source_root: Path,
    scope: Sequence[str],
    declared: Mapping[str, str] | None,
    commit: str | None,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    known = set(declared or {})
    files = iter_scope_files(source_root, scope)
    undeclared = sorted(rel for rel in files if rel not in known)
    for rel in undeclared:
        errors.append(f"file inside the declared scope but absent from the manifest: {rel}")

    inside_rc, inside_out, inside_err = _git(source_root, "rev-parse", "--is-inside-work-tree")
    head: str | None = None
    porcelain: list[str] = []
    if inside_rc != 0 or inside_out.strip() != "true":
        detail = (inside_err or inside_out).strip()
        errors.append(f"not a git work tree, cannot prove the tree is clean: {detail}")
    else:
        head_rc, head_out, head_err = _git(source_root, "rev-parse", "HEAD")
        if head_rc != 0:
            errors.append(f"cannot read HEAD: {head_err.strip()}")
        else:
            head = head_out.strip()
        status_rc, status_out, status_err = _git(
            source_root, "status", "--porcelain", "--untracked-files=normal"
        )
        if status_rc != 0:
            errors.append(f"git status failed: {status_err.strip()}")
        else:
            porcelain = [line for line in status_out.splitlines() if line.strip()]
            for line in porcelain:
                errors.append(f"git status is not clean: {line}")
        if commit and head and head != commit:
            errors.append(f"HEAD {head[:12]} does not match the declared commit {commit[:12]}")

    evidence = {
        "source_root": str(source_root),
        "scope": list(scope),
        "scoped_files": len(files),
        "declared_files": len(known),
        "undeclared_files": undeclared[:MAX_LISTED],
        "git_head": head,
        "declared_commit": commit,
        "git_status_entries": len(porcelain),
        "git_status": porcelain[:MAX_LISTED],
    }
    return errors, evidence


# --------------------------------------------------------------------------- #
# Check 3: switch reachability
# --------------------------------------------------------------------------- #
def check_switches(
    switches: Mapping[str, Any] | None,
    entry: str,
    source_root: Path,
) -> tuple[list[str], dict[str, Any]]:
    from app.features.switch_registry import validate_manifest_switches

    errors: list[str] = []
    if switches is None:
        errors.append("no switches block declared (--switches or manifest.switches)")
        switches = {}
    if not _is_mapping(switches):
        errors.append("switches must be a mapping")
        switches = {}

    entry_path = Path(entry)
    resolved = entry_path if entry_path.is_absolute() else source_root / entry_path
    entry_rel = entry
    try:
        entry_rel = resolved.resolve().relative_to(source_root.resolve()).as_posix()
    except ValueError:
        entry_rel = entry.replace(os.sep, "/")
        errors.append(f"entry {entry} is outside the source root {source_root}")
    if not resolved.is_file():
        errors.append(f"declared entry does not exist: {entry}")

    errors.extend(validate_manifest_switches(switches, entry=entry_rel))

    evidence = {
        "entry": entry_rel,
        "entry_path": str(resolved),
        "entry_exists": resolved.is_file(),
        "switches": dict(switches),
        "switch_count": len(switches),
    }
    return errors, evidence


# --------------------------------------------------------------------------- #
# Check 4: assets
# --------------------------------------------------------------------------- #
def _aggregate_directory_sha(directory: Path) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        rel = path.relative_to(directory).as_posix()
        file_digest = sha256_file(path)
        digest.update(f"{rel}:{file_digest}\n".encode())
        count += 1
        total_bytes += path.stat().st_size
    return digest.hexdigest(), count, total_bytes


def _asset_item(item: Any) -> tuple[str | None, str | None, list[str]]:
    """Return (path_text, declared_sha256, errors)."""
    if isinstance(item, str):
        return item, None, []
    if _is_mapping(item):
        path_text = item.get("path")
        declared = item.get("sha256")
        errors: list[str] = []
        if not isinstance(path_text, str) or not path_text.strip():
            return None, None, ["asset entry has no path"]
        if declared is not None and not isinstance(declared, str):
            errors.append(f"asset {path_text}: sha256 must be a string")
            declared = None
        return path_text, (declared.lower() if declared else None), errors
    return None, None, [f"asset entry must be a path or a mapping, got {type(item).__name__}"]


def check_assets(
    assets: Mapping[str, Any] | None, asset_root: Path
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    inventory: dict[str, list[dict[str, Any]]] = {}
    if not _is_mapping(assets) or not assets:
        errors.append("manifest declares no assets block")
        assets = {}

    for kind in assets:
        if kind not in ASSET_KINDS:
            errors.append(f"unknown asset kind {kind!r}; expected one of {', '.join(ASSET_KINDS)}")

    for kind in ASSET_KINDS:
        entries = assets.get(kind)
        if not entries:
            errors.append(f"asset kind {kind!r} is missing or empty")
            continue
        items = entries if isinstance(entries, list) else [entries]
        records: list[dict[str, Any]] = []
        for item in items:
            path_text, declared, item_errors = _asset_item(item)
            errors.extend(item_errors)
            if path_text is None:
                continue
            path = Path(path_text).expanduser()
            if not path.is_absolute():
                path = asset_root / path
            matches = (
                sorted(Path(match) for match in glob.glob(str(path), recursive=True))
                if glob.has_magic(path_text)
                else [path]
            )
            if not matches:
                errors.append(f"{kind}: no file matches {path}")
                continue
            if declared and len(matches) != 1:
                errors.append(
                    f"{kind}: a declared sha256 needs exactly one match, {path} matched {len(matches)}"
                )
            for match in matches:
                record: dict[str, Any] = {"path": str(match), "kind": kind}
                if match.is_dir():
                    try:
                        digest, count, total = _aggregate_directory_sha(match)
                    except OSError as exc:
                        errors.append(f"{kind}: cannot read {match}: {exc}")
                        continue
                    record.update(
                        type="directory",
                        file_count=count,
                        bytes=total,
                        sha256=digest,
                        sha256_kind="directory-aggregate",
                    )
                elif match.is_file():
                    try:
                        record.update(
                            type="file", bytes=match.stat().st_size, sha256=sha256_file(match)
                        )
                    except OSError as exc:
                        errors.append(f"{kind}: cannot hash {match}: {exc}")
                        continue
                else:
                    errors.append(f"{kind}: missing asset {match}")
                    continue
                if declared:
                    record["declared_sha256"] = declared
                    record["sha_match"] = record["sha256"] == declared
                    if not record["sha_match"]:
                        errors.append(
                            f"{kind}: sha256 mismatch for {match} "
                            f"(declared {declared[:12]}..., actual {record['sha256'][:12]}...)"
                        )
                records.append(record)
        inventory[kind] = records
        if not records and not any(f"asset kind {kind!r}" in error for error in errors):
            errors.append(f"asset kind {kind!r} resolved to no readable asset")

    evidence = {
        "asset_root": str(asset_root),
        "kinds": {kind: len(records) for kind, records in inventory.items()},
        "inventory": inventory,
    }
    return errors, evidence


# --------------------------------------------------------------------------- #
# Check 5: run root
# --------------------------------------------------------------------------- #
def df_snapshot(path: Path) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"path": str(path)}
    try:
        usage = shutil.disk_usage(path)
        snapshot.update(total_bytes=usage.total, used_bytes=usage.used, free_bytes=usage.free)
    except OSError as exc:
        snapshot["error"] = str(exc)
    try:
        proc = subprocess.run(
            ["df", "-Pk", str(path)], capture_output=True, text=True, timeout=30, check=False
        )
        snapshot["df"] = proc.stdout.strip()
        if proc.returncode != 0:
            snapshot["df_error"] = proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        snapshot["df_error"] = str(exc)
    return snapshot


def check_batch_pin(
    environ: Mapping[str, str] | None,
    source_root: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Read the constructed encoders, not the manifest: batch must really be 1.

    A manifest can claim ``appearance_batch: 1`` while a subclass still passes a
    literal 32 to the base initialiser (that happened once).  Only constructing
    the objects under the effective environment proves the pin.
    """
    errors: list[str] = []
    evidence: dict[str, Any] = {"environ": dict(environ or {})}
    saved = dict(os.environ)
    added_path = str(source_root)
    inserted = added_path not in sys.path
    if inserted:
        sys.path.insert(0, added_path)
    try:
        for key, value in (environ or {}).items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        import numpy as np

        from app.features.appearance import AppearanceExtractor, ViTAppearanceExtractor

        base = AppearanceExtractor(
            model_name="preflight",
            encoder=lambda image: np.zeros(512, dtype=np.float32),
        )._batch_size
        vit = ViTAppearanceExtractor(
            encoder=lambda image: np.zeros(768, dtype=np.float32), device="cpu"
        )._batch_size
        from app.features.ebqwen_jersey import batch_limit

        evidence.update(appearance_batch=base, vit_batch=vit, ebqwen_batch_limit=batch_limit())
        for label, value in (("appearance", base), ("vit", vit), ("ebqwen", batch_limit())):
            if value != 1:
                errors.append(f"{label} batch is {value}, expected 1 for reproducible runs")
    except Exception as exc:  # noqa: BLE001 - the gate must report, not crash
        errors.append(f"cannot verify the batch pin: {exc}")
    finally:
        os.environ.clear()
        os.environ.update(saved)
        if inserted:
            try:
                sys.path.remove(added_path)
            except ValueError:
                pass
    return errors, evidence


def check_run_root(run_root: Path, min_free_bytes: int) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    before = df_snapshot(run_root.parent if run_root.parent.exists() else run_root)
    created = False
    if run_root.exists() and not run_root.is_dir():
        errors.append(f"run root exists and is not a directory: {run_root}")
    elif not run_root.exists():
        try:
            run_root.mkdir(parents=True)
            created = True
        except OSError as exc:
            errors.append(f"cannot create run root {run_root}: {exc}")

    writable = False
    probe_error: str | None = None
    if run_root.is_dir():
        try:
            handle, probe_name = tempfile.mkstemp(prefix=".preflight-probe-", dir=run_root)
            os.close(handle)
            Path(probe_name).unlink()
            writable = True
        except OSError as exc:
            probe_error = str(exc)
            errors.append(f"run root is not writable: {exc}")
        usage = df_snapshot(run_root) if run_root.exists() else {}
        free_bytes = usage.get("free_bytes")
        if isinstance(free_bytes, int) and free_bytes < min_free_bytes:
            errors.append(
                f"run root free space {free_bytes / 1024**3:.2f} GiB "
                f"is below the threshold {min_free_bytes / 1024**3:.2f} GiB"
            )
    else:
        usage = {}
        free_bytes = None

    after = df_snapshot(run_root if run_root.exists() else run_root.parent)
    evidence = {
        "run_root": str(run_root),
        "created": created,
        "writable": writable,
        "probe_error": probe_error,
        "free_bytes": free_bytes,
        "free_gib": None if free_bytes is None else round(free_bytes / 1024**3, 3),
        "min_free_bytes": min_free_bytes,
        "min_free_gib": round(min_free_bytes / 1024**3, 3),
        "df_before": before,
        "df_after": after,
    }
    return errors, evidence


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
CheckFn = Callable[[], tuple[list[str], dict[str, Any]]]


def _run_check(check_id: str, title: str, fn: CheckFn) -> dict[str, Any]:
    started = time.monotonic()
    try:
        errors, evidence = fn()
    except Exception as exc:  # a crashing check is a failed check, never a skip
        errors = [f"check crashed: {type(exc).__name__}: {exc}"]
        evidence = {}
    return {
        "id": check_id,
        "title": title,
        "status": "FAIL" if errors else "PASS",
        "errors": _summarize(errors),
        "error_count": len(errors),
        "evidence": evidence,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
    }


def run_preflight(
    *,
    source_root: Path,
    run_root: Path,
    manifest: Mapping[str, Any] | None,
    manifest_path: Path | None,
    manifest_sha: str | None,
    switches: Mapping[str, Any] | None,
    fingerprints: Mapping[str, str] | None,
    fingerprint_origin: str,
    entry: str,
    asset_root: Path,
    min_free_bytes: int,
    arm: Mapping[str, Any] | None = None,
    arm_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    run_root = run_root.expanduser().resolve()
    manifest = manifest or {}
    scope = resolve_scope(manifest)
    commit = declared_commit(manifest)

    checks = [
        _run_check(
            "tree_identity",
            "Declared source files match their SHA-256 and cover app/**",
            lambda: check_tree_identity(source_root, fingerprints, fingerprint_origin),
        ),
        _run_check(
            "tree_clean",
            "No undeclared file in scope and git status is clean",
            lambda: check_tree_clean(source_root, scope, fingerprints, commit),
        ),
        _run_check(
            "switches",
            "Every declared switch is exposed by the entry",
            lambda: check_switches(switches, entry, source_root),
        ),
        _run_check(
            "batch_pin",
            "Constructed encoders really run at batch 1 (not just the manifest claim)",
            lambda: check_batch_pin(arm_env, source_root),
        ),
        _run_check(
            "assets",
            "Videos, tracks, video_meta, model weights and drift scores exist with SHA-256",
            lambda: check_assets(manifest.get("assets"), asset_root),
        ),
        _run_check(
            "run_root",
            "Run root is writable with enough free space",
            lambda: check_run_root(run_root, min_free_bytes),
        ),
    ]

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at_utc": utc_now(),
        "host": socket.gethostname(),
        "platform": sys.platform,
        "source_root": str(source_root),
        "run_root": str(run_root),
        "entry": entry,
        "manifest": {
            "path": None if manifest_path is None else str(manifest_path),
            "sha256": manifest_sha,
            "scope": list(scope),
            "declared_commit": commit,
        },
        "arm": dict(arm) if arm is not None else None,
        "switches": dict(switches) if switches is not None else None,
        "thresholds": {
            "min_free_bytes": min_free_bytes,
            "min_free_gib": round(min_free_bytes / 1024**3, 3),
        },
        "checks": checks,
        "status": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL",
        "self_sha256_rule": SELF_SHA_RULE,
    }
    document["self_sha256"] = canonical_sha256(document)
    return document


def write_preflight(run_root: Path, document: Mapping[str, Any]) -> Path:
    target = run_root / "preflight.json"
    temporary = run_root / ".preflight.json.tmp"
    payload = json.dumps(document, indent=2, ensure_ascii=False, sort_keys=False, default=str)
    temporary.write_text(payload + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return target


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-root", type=Path, help="directory the batch will run in")
    parser.add_argument("--manifest", type=Path, help="JSON/YAML run manifest")
    parser.add_argument(
        "--arm", help="arm config path or name (configs/arms); derives the switches block"
    )
    parser.add_argument(
        "--switches", help="inline JSON object or a JSON/YAML file with the switches block"
    )
    parser.add_argument("--expected-fingerprints", type=Path, help="declared {path: sha256} file")
    parser.add_argument(
        "--entry", help=f"entry path for switch validation (default {DEFAULT_ENTRY})"
    )
    parser.add_argument(
        "--source-root", type=Path, default=ROOT, help="tree to fingerprint (default: repo root)"
    )
    parser.add_argument(
        "--asset-root", type=Path, help="base for relative asset paths (default: manifest dir)"
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=DEFAULT_MIN_FREE_GIB,
        help=f"required free space on the run root (default {DEFAULT_MIN_FREE_GIB})",
    )
    parser.add_argument(
        "--emit-fingerprints",
        type=Path,
        help="freeze the current tree into an expected-source-fingerprints file and exit",
    )
    return parser


def emit_fingerprints(source_root: Path, target: Path) -> dict[str, Any]:
    files = iter_scope_files(source_root.resolve(), DEFAULT_SCOPE)
    hashes = {rel: sha256_file(path) for rel, path in sorted(files.items())}
    document = {
        "schema": FINGERPRINT_SCHEMA,
        "created_at_utc": utc_now(),
        "source_root": str(source_root.resolve()),
        "scope": list(DEFAULT_SCOPE),
        "source_sha256": hashes,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(document, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return document


def resolve_arm_path(value: str, source_root: Path) -> Path:
    """An arm is a path (``configs/arms/arm0.yaml``) or a bare name in configs/arms."""
    path = Path(value).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.append(source_root / path)
        if "/" not in value and not value.endswith((".yaml", ".yml", ".json")):
            candidates.append(source_root / "configs" / "arms" / f"{value}.yaml")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return path.resolve()


def arm_switches(arm: Mapping[str, Any], entry: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive an entry's switches block from an ``arm-config-v1`` file.

    The arm lists every behaviour flag and the environment it expects; the
    manifest ``switches`` block is generated from those, never copied by hand.
    Only the arm's own environment counts, so an ambient variable cannot make
    preflight disagree with the run the arm describes.
    """
    from app.features.switch_registry import manifest_switches

    if arm.get("schema") != "arm-config-v1":
        raise ValueError(f"arm schema is {arm.get('schema')!r}, not 'arm-config-v1'")
    entries = arm.get("entries")
    if not _is_mapping(entries) or entry not in entries:
        raise ValueError(f"arm does not declare entry {entry!r}")
    entry_config = entries[entry]
    if not _is_mapping(entry_config) or not _is_mapping(entry_config.get("flags")):
        raise ValueError(f"arm entry {entry!r} has no flags block")
    flags = entry_config["flags"]
    values = {flag.removeprefix("--").replace("-", "_"): value for flag, value in flags.items()}
    environ = {
        key: value
        for key, value in (arm.get("env") or {}).items()
        if isinstance(key, str) and isinstance(value, str)
    }
    return manifest_switches(entry, values, environ), {"flags": dict(flags), "env": environ}


def _config_from_args(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    manifest: dict[str, Any] = {}
    manifest_path: Path | None = None
    manifest_sha: str | None = None
    origins: list[str] = []

    if args.manifest is not None:
        manifest_path = args.manifest.expanduser().resolve()
        manifest, manifest_sha = load_manifest(manifest_path)
        origins.append(f"manifest {manifest_path}")

    switches: Mapping[str, Any] | None = manifest.get("switches") if manifest else None
    arm_info: dict[str, Any] | None = None
    if args.arm is not None:
        arm_path = resolve_arm_path(args.arm, args.source_root.expanduser().resolve())
        arm = load_manifest(arm_path)[0]
        entry_for_arm = (
            args.entry
            or (manifest.get("entry") if isinstance(manifest.get("entry"), str) else None)
            or DEFAULT_ENTRY
        )
        derived, arm_evidence = arm_switches(arm, entry_for_arm)
        if args.switches is not None:
            errors.append("--arm and --switches are mutually exclusive: the arm owns the switches")
        switches = derived
        arm_info = {
            "path": str(arm_path),
            "sha256": sha256_file(arm_path) if arm_path.is_file() else None,
            "name": arm.get("name"),
            "env": dict(arm.get("env") or {}),
            **arm_evidence,
        }
        origins.append(f"arm {arm_path}")
    elif args.switches is not None:
        switches = load_switches_argument(args.switches)
        origins.append("--switches")

    fingerprints: dict[str, str] | None = None
    fingerprint_origin = "none"
    if args.expected_fingerprints is not None:
        fingerprints = load_fingerprints(args.expected_fingerprints.expanduser().resolve())
        fingerprint_origin = str(args.expected_fingerprints.expanduser().resolve())
    elif manifest:
        inline = manifest.get("source_sha256") or manifest.get("file_sha256")
        if _is_mapping(inline):
            fingerprints = _normalize_fingerprints(inline, manifest_path or Path("<manifest>"))
            fingerprint_origin = f"inline in {manifest_path}"
        else:
            for key in ("source_fingerprints", "expected_source_fingerprints"):
                declared = manifest.get(key)
                if isinstance(declared, str):
                    declared_path = Path(declared).expanduser()
                    if not declared_path.is_absolute() and manifest_path is not None:
                        declared_path = manifest_path.parent / declared_path
                    fingerprints = load_fingerprints(declared_path.resolve())
                    fingerprint_origin = str(declared_path.resolve())
                    break
                if _is_mapping(declared):
                    fingerprints = _normalize_fingerprints(
                        declared, manifest_path or Path("<manifest>")
                    )
                    fingerprint_origin = f"inline in {manifest_path}"
                    break
    if not manifest and switches is None:
        errors.append("nothing to validate: pass --manifest, --arm or --switches")

    entry = (
        args.entry
        or (manifest.get("entry") if isinstance(manifest.get("entry"), str) else None)
        or DEFAULT_ENTRY
    )
    source_root = args.source_root.expanduser().resolve()
    asset_root = args.asset_root
    if asset_root is None:
        asset_root = manifest_path.parent if manifest_path is not None else source_root
    asset_root = asset_root.expanduser().resolve()

    config = {
        "source_root": source_root,
        "run_root": args.run_root,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha": manifest_sha,
        "switches": switches,
        "fingerprints": fingerprints,
        "fingerprint_origin": fingerprint_origin,
        "entry": entry,
        "asset_root": asset_root,
        "min_free_bytes": int(max(args.min_free_gib, 0.0) * 1024**3),
        "origins": origins,
        "arm": arm_info,
    }
    return config, errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.emit_fingerprints is not None:
        try:
            document = emit_fingerprints(
                args.source_root.expanduser().resolve(), args.emit_fingerprints.expanduser()
            )
        except (OSError, ValueError) as exc:
            print(f"preflight: cannot emit fingerprints: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "emitted": str(args.emit_fingerprints),
                    "files": len(document["source_sha256"]),
                    "schema": FINGERPRINT_SCHEMA,
                },
                ensure_ascii=False,
            )
        )
        return 0

    try:
        config, config_errors = _config_from_args(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"preflight: invalid input: {exc}", file=sys.stderr)
        return 2

    if config_errors:
        for error in config_errors:
            print(f"preflight: {error}", file=sys.stderr)
        return 2
    if args.run_root is None:
        print("preflight: --run-root is required", file=sys.stderr)
        return 2

    document = run_preflight(
        source_root=config["source_root"],
        run_root=config["run_root"],
        manifest=config["manifest"],
        manifest_path=config["manifest_path"],
        manifest_sha=config["manifest_sha"],
        switches=config["switches"],
        fingerprints=config["fingerprints"],
        fingerprint_origin=config["fingerprint_origin"],
        entry=config["entry"],
        asset_root=config["asset_root"],
        min_free_bytes=config["min_free_bytes"],
        arm=config["arm"],
        arm_env=(config["arm"] or {}).get("env"),
    )
    print(json.dumps(document, indent=2, ensure_ascii=False, default=str))

    failed = [check for check in document["checks"] if check["status"] != "PASS"]
    for check in failed:
        for error in check["errors"]:
            print(f"preflight: FAIL {check['id']}: {error}", file=sys.stderr)

    if document["status"] != "PASS":
        target = config["run_root"].expanduser().resolve() / "preflight.json"
        if target.exists():
            print(
                f"preflight: stale {target} left untouched; delete it before launching a batch",
                file=sys.stderr,
            )
        print("preflight: FAILED; no preflight.json written", file=sys.stderr)
        return 1

    target = write_preflight(config["run_root"].expanduser().resolve(), document)
    print(f"preflight: PASS; wrote {target}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
