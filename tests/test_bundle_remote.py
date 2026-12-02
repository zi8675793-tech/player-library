"""A bundle only ever contains a commit; a dirty tree is refused."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.bundle_remote import make, verify


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.email=test@example.com", "-c", "user.name=test", *args],
        cwd=str(repo),
        text=True,
    ).strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")
    return repo


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_bundle_is_cut_from_a_commit_and_verifies(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    commit = _git(repo, "rev-parse", "HEAD")
    bundle = make(tmp_path / "bundles", repo)

    assert bundle.name == f"player-library-{commit[:12]}.tar.gz"
    receipt = json.loads((tmp_path / "bundles" / (bundle.name + ".json")).read_text())
    assert receipt["schema"] == "remote-bundle-v1"
    assert receipt["commit"] == commit
    assert receipt["sha256"] == _sha(bundle)
    assert verify(bundle, repo)["commit"] == commit

    listing = subprocess.check_output(["tar", "tzf", str(bundle)], text=True)
    assert "player-library/app.py" in listing


def test_dirty_tracked_tree_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "app.py").write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="dirty tree"):
        make(tmp_path / "bundles", repo)
    assert not (tmp_path / "bundles").exists()


def test_untracked_files_are_not_bundled_and_do_not_block(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "scratch.py").write_text("x = 1\n", encoding="utf-8")
    bundle = make(tmp_path / "bundles", repo)
    listing = subprocess.check_output(["tar", "tzf", str(bundle)], text=True)
    assert "player-library/scratch.py" not in listing
    assert "player-library/app.py" in listing


def test_tampered_bundle_fails_verification(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    bundle = make(tmp_path / "bundles", repo)
    bundle.write_bytes(bundle.read_bytes() + b"tamper")
    with pytest.raises(SystemExit, match="sha256 does not match"):
        verify(bundle, repo)
