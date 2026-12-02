"""The unattended collector must reject a changed or corrupt gallery artifact."""

import hashlib
import json
import sqlite3

import pytest

from scripts.gswhou_auto_pull import verify


def test_collector_checks_frozen_artifacts_and_database(tmp_path):
    root = tmp_path / "remote/gallery"
    root.mkdir(parents=True)
    with sqlite3.connect(root / "player-library.sqlite3") as db:
        db.execute("CREATE TABLE evidence (id INTEGER PRIMARY KEY)")
    (root / "summary.json").write_text('{"clips": 10}')
    (root / "machine-checks.json").write_text('{"all_passed": true}')
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    (root / "artifact-hashes.json").write_text(json.dumps(hashes))
    result = verify(tmp_path)
    assert result["status"] == "verified_complete"
    assert result["summary"]["clips"] == 10
    (root / "summary.json").write_text('{"clips": 9}')
    with pytest.raises(ValueError, match="hash mismatch"):
        verify(tmp_path)


def test_collector_rejects_paths_outside_frozen_gallery(tmp_path):
    root = tmp_path / "remote/gallery"
    root.mkdir(parents=True)
    (root / "artifact-hashes.json").write_text(json.dumps({"../escape": "0" * 64}))
    with pytest.raises(ValueError, match="Unsafe artifact path"):
        verify(tmp_path)
