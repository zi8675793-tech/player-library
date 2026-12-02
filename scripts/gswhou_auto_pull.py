"""Pull this pilot independently of the chat, and make a final one-hour attempt.

Intermediate SQLite files are excluded. Consistent online backups are kept
separately; a completed gallery is accepted only after frozen hashes verify.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sqlite3
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

REMOTE = "root@connect.bjb1.seetacloud.com"
WORK = "/dev/shm/gswhou-pilot/var/run-20261202T204747Z"
ARCHIVE = "/root/autodl-tmp/runs/gswhou-pilot"
SSH = ["ssh", "-p", "18002", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def verify(destination: Path) -> dict:
    gallery = destination / "remote" / "gallery"
    hashes = json.loads((gallery / "artifact-hashes.json").read_text())
    for rel, expected in hashes.items():
        path = (gallery / rel).resolve()
        if not path.is_relative_to(gallery.resolve()):
            raise ValueError(f"Unsafe artifact path: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen artifact hash mismatch: {rel}")
    database = gallery / "player-library.sqlite3"
    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    return {
        "status": "verified_complete",
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "artifact_count": len(hashes),
        "summary": json.loads((gallery / "summary.json").read_text()),
        "machine_checks": json.loads((gallery / "machine-checks.json").read_text()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--duration-s", type=int, default=3600)
    args = parser.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.duration_s
    (root / "auto-pull-started.json").write_text(
        json.dumps({"started_at_utc": datetime.now(UTC).isoformat(), "duration_s": args.duration_s})
    )
    transport = shlex.join(SSH)
    completed = False
    while True:
        last = time.monotonic() >= deadline
        try:
            proc = subprocess.run(
                [*SSH, REMOTE, f"cat {WORK}/stage.txt"],
                capture_output=True,
                text=True,
                timeout=25,
                check=True,
            )
            stage = proc.stdout.strip()
            (root / "auto-pull-status.json").write_text(
                json.dumps({"utc": datetime.now(UTC).isoformat(), "remote_stage": stage}) + "\n"
            )
            # Consistent checkpoints even while native ingestion is still running.
            backup = (
                "import pathlib,sqlite3,os; "
                f"s=pathlib.Path({WORK!r})/'evidence/machine-evidence.sqlite3'; "
                f"d=pathlib.Path({ARCHIVE!r})/'checkpoints'; d.mkdir(exist_ok=True); "
                'exec("if s.is_file():\\n '
                "a=sqlite3.connect(s.as_uri()+'?mode=ro',uri=True,timeout=15); "
                "b=sqlite3.connect(d/'machine-evidence.tmp.sqlite3'); a.backup(b); "
                "b.close(); a.close(); "
                "os.replace(d/'machine-evidence.tmp.sqlite3',d/'machine-evidence.sqlite3')\")"
            )
            subprocess.run(
                [*SSH, REMOTE, "/root/miniconda3/bin/python -c " + shlex.quote(backup)],
                timeout=45,
                check=True,
            )
            command = ["rsync", "-a", "--partial", "--timeout=90", "-e", transport]
            if stage != "complete":
                command += ["--exclude=*.sqlite3", "--exclude=*.sqlite3-*"]
            subprocess.run(
                [*command, f"{REMOTE}:{WORK}/", str(root / "remote") + "/"],
                timeout=300,
                check=True,
            )
            subprocess.run(
                [
                    "rsync",
                    "-a",
                    "--partial",
                    "--timeout=90",
                    "-e",
                    transport,
                    f"{REMOTE}:{ARCHIVE}/checkpoints/",
                    str(root / "checkpoints") + "/",
                ],
                timeout=120,
                check=True,
            )
            if stage == "complete":
                result = verify(root)
                (root / "return-verification.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
                )
                (root / "handoff.txt").write_text(
                    "GSW-HOU 10-clip pilot returned and frozen hashes verified.\n"
                    + json.dumps(result["summary"], ensure_ascii=False, indent=2)
                    + "\nMachine checks: "
                    + json.dumps(result["machine_checks"])
                    + "\nIdentity accuracy and contamination: not independently reviewed.\n"
                    + "View: uv run python show_gallery.py --database "
                    + shlex.quote(str(root / "remote/gallery/player-library.sqlite3"))
                    + " --match-id 20250429_GSW_HOU\n"
                )
                completed = True
        except Exception as exc:
            print(datetime.now(UTC).isoformat(), type(exc).__name__, str(exc), flush=True)
        if last:
            break
        # After success, retain the requested final attempt without repeated syncing.
        time.sleep(max(1, min(deadline - time.monotonic(), 3600 if completed else 120)))
    print("Final pull attempted; verified_complete=" + str(completed), flush=True)


if __name__ == "__main__":
    main()
