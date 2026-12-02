"""Bundle committed code for a remote run; the remote never edits code.

The remote box executes from a bundle cut at a local commit.  Editing on the
remote breaks reproducibility and is exactly how the 2026-12-02 phase-1 arm1
run ended up on a tree this repository cannot rebuild
(``docs/non-reproducible-artifacts.md``).  The rule is:

    local change -> commit -> bundle -> sync -> remote executes

``make`` refuses a dirty tracked tree, so only a commit can be bundled.  The
receipt next to the archive names the commit and the archive digest; the remote
verifies the digest before extracting into a fresh directory.

Examples:
  uv run python scripts/bundle_remote.py make
  uv run python scripts/bundle_remote.py make --out /tmp/bundles
  uv run python scripts/bundle_remote.py verify var/bundles/player-library-<sha>.tar.gz
  uv run python scripts/bundle_remote.py sync var/bundles/player-library-<sha>.tar.gz \
      --remote root@host:/root/autodl-tmp/bundles
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_SCHEMA = "remote-bundle-v1"
ARCHIVE_PREFIX = "player-library/"


def _git(*args: str, repo: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=str(repo), text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _receipt_path(bundle: Path) -> Path:
    return bundle.with_suffix(bundle.suffix + ".json")


def tracked_changes(repo: Path) -> list[str]:
    status = _git("status", "--porcelain", "--untracked-files=no", repo=repo)
    return [line for line in status.splitlines() if line.strip()]


def make(out: Path = ROOT / "var" / "bundles", repo: Path = ROOT) -> Path:
    """Cut ``git archive`` at HEAD; refuse if any tracked file is uncommitted."""
    dirty = tracked_changes(repo)
    if dirty:
        raise SystemExit(
            "refusing to bundle a dirty tree; commit first, then bundle. Uncommitted:\n  "
            + "\n  ".join(dirty)
        )
    commit = _git("rev-parse", "HEAD", repo=repo)
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / f"player-library-{commit[:12]}.tar.gz"
    receipt = _receipt_path(bundle)
    if bundle.exists() and receipt.exists():
        recorded = json.loads(receipt.read_text(encoding="utf-8"))
        if recorded.get("sha256") == sha256(bundle) and recorded.get("commit") == commit:
            print(f"bundle already exists and verifies: {bundle}")
            return bundle
        raise SystemExit(f"existing bundle does not match its receipt: {bundle}")

    with tempfile.NamedTemporaryFile(dir=out, suffix=".tar.gz", delete=False) as stream:
        staging = Path(stream.name)
    try:
        subprocess.check_call(
            [
                "git",
                "archive",
                "--format=tar.gz",
                f"--prefix={ARCHIVE_PREFIX}",
                "-o",
                str(staging),
                commit,
            ],
            cwd=str(repo),
        )
        os.replace(staging, bundle)
    finally:
        staging.unlink(missing_ok=True)

    digest = sha256(bundle)
    receipt.write_text(
        json.dumps(
            {
                "schema": BUNDLE_SCHEMA,
                "commit": commit,
                "bundle": bundle.name,
                "sha256": digest,
                "bytes": bundle.stat().st_size,
                "archive_prefix": ARCHIVE_PREFIX,
                "tracked_changes": 0,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "remote_extract": (
                    f"verify sha256 of {bundle.name}, then "
                    f"`tar xzf {bundle.name} -C <fresh empty directory>`"
                ),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    receipt.with_suffix(receipt.suffix + ".sha256").write_text(
        f"{sha256(receipt)}  {receipt.name}\n", encoding="utf-8"
    )
    print(f"wrote {bundle} ({bundle.stat().st_size} bytes, commit {commit})")
    print(f"wrote {receipt}")
    print(
        "sync (remote receives the archive, never a working tree):\n"
        f"  rsync -av {bundle} {receipt} <remote>:/root/autodl-tmp/bundles/\n"
        "then on the remote, into a fresh directory:\n"
        f"  sha256sum {bundle.name} && tar xzf {bundle.name} -C /root/autodl-tmp/runs\n"
    )
    return bundle


def verify(bundle: Path, repo: Path = ROOT) -> dict[str, Any]:
    receipt = _receipt_path(bundle)
    if not bundle.is_file() or not receipt.is_file():
        raise SystemExit(f"bundle or receipt missing: {bundle} / {receipt}")
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    if recorded.get("schema") != BUNDLE_SCHEMA:
        raise SystemExit(f"{receipt}: not a {BUNDLE_SCHEMA} receipt")
    if recorded.get("sha256") != sha256(bundle):
        raise SystemExit(f"{bundle}: sha256 does not match the receipt")
    commit = recorded["commit"]
    try:
        _git("cat-file", "-e", f"{commit}^{{commit}}", repo=repo)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"commit {commit} is not reachable in {repo}") from error
    print(f"ok: {bundle.name} -> {commit}")
    return recorded


def sync(bundle: Path, remote: str, *, dry_run: bool = False) -> None:
    """Copy archive + receipt to ``remote:/dir``. Never writes source files."""
    receipt = _receipt_path(bundle)
    verify(bundle)
    if not shutil.which("rsync"):
        raise SystemExit("rsync not found; copy the archive and receipt by hand")
    command = ["rsync", "-av"]
    if dry_run:
        command.append("--dry-run")
    command.extend([str(bundle), str(receipt), remote.rstrip("/") + "/"])
    print(" ".join(command))
    subprocess.check_call(command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    make_parser = sub.add_parser("make", help="cut a bundle from the current commit")
    make_parser.add_argument("--out", type=Path, default=ROOT / "var" / "bundles")
    make_parser.add_argument("--repo", type=Path, default=ROOT)

    verify_parser = sub.add_parser("verify", help="check a bundle against its receipt")
    verify_parser.add_argument("bundle", type=Path)
    verify_parser.add_argument("--repo", type=Path, default=ROOT)

    sync_parser = sub.add_parser("sync", help="rsync a verified bundle to the remote")
    sync_parser.add_argument("bundle", type=Path)
    sync_parser.add_argument("--remote", required=True, help="user@host:/directory")
    sync_parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "make":
        make(args.out, args.repo)
    elif args.command == "verify":
        verify(args.bundle, args.repo)
    else:
        sync(args.bundle, args.remote, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
