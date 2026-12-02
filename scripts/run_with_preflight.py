#!/usr/bin/env python3
"""Run a batch command only behind a passing ``<run_root>/preflight.json``.

The launcher never touches the pipeline's algorithm: it verifies the receipt
that ``scripts/preflight_run.py`` wrote, then execs the command unchanged.

Refuses (exit 3) when the receipt is missing, is not ``preflight-run-v1``, is
not ``PASS``, has any failed check, has a broken ``self_sha256``, or names a
different run root.  Usage errors exit 2; otherwise the command's exit code is
returned.

Example::

    uv run python scripts/run_with_preflight.py --run-root var/task/run-123 \\
        -- uv run python scripts/ingest_lal_min_162.py --data ... --out ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "preflight-run-v1"
REFUSED = 3


def canonical_sha256(document: dict[str, Any]) -> str:
    body = {key: value for key, value in document.items() if key != "self_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_preflight(path: Path, run_root: Path) -> list[str]:
    """Return one message per reason the receipt does not authorize a run."""
    if not path.is_file():
        return [f"no preflight.json at {path}; run scripts/preflight_run.py first"]

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {path}: {exc}"]
    if not isinstance(document, dict):
        return [f"{path} is not a preflight report object"]

    errors: list[str] = []
    if document.get("schema") != SCHEMA:
        errors.append(f"schema {document.get('schema')!r} is not {SCHEMA!r}")
    if document.get("status") != "PASS":
        errors.append(f"preflight status is {document.get('status')!r}, not 'PASS'")
    recorded = document.get("self_sha256")
    actual = canonical_sha256(document)
    if not isinstance(recorded, str) or recorded != actual:
        errors.append("self_sha256 does not match the report contents")
    checks = document.get("checks")
    if not isinstance(checks, list) or not checks:
        errors.append("report has no checks")
    else:
        for check in checks:
            if not isinstance(check, dict) or check.get("status") != "PASS":
                name = check.get("id") if isinstance(check, dict) else check
                errors.append(f"check {name!r} did not pass")
    recorded_root = document.get("run_root")
    if not isinstance(recorded_root, str):
        errors.append("report does not name its run_root")
    elif Path(recorded_root).expanduser().resolve() != run_root.resolve():
        errors.append(f"report is for run root {recorded_root}, not {run_root}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--preflight", type=Path, help="receipt path (default: <run_root>/preflight.json)"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("run_with_preflight: no command given (use -- CMD ...)", file=sys.stderr)
        return 2

    run_root = args.run_root.expanduser().resolve()
    receipt = args.preflight or (run_root / "preflight.json")
    errors = verify_preflight(receipt.expanduser(), run_root)
    if errors:
        for error in errors:
            print(f"run_with_preflight: {error}", file=sys.stderr)
        print("run_with_preflight: refusing to launch", file=sys.stderr)
        return REFUSED

    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
