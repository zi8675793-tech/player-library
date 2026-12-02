from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "diff_segment_sets", ROOT / "scripts" / "diff_segment_sets.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_run(root: Path, rows: list[tuple[str, int, float, float]]) -> Path:
    root.mkdir()
    con = sqlite3.connect(root / "machine-evidence.sqlite3")
    con.execute(
        "CREATE TABLE segments (clip_id TEXT, track_id INTEGER, start_s REAL, end_s REAL, active INTEGER)"
    )
    con.executemany(
        "INSERT INTO segments VALUES (?, ?, ?, ?, 1)",
        rows,
    )
    con.commit()
    con.close()
    return root


def test_diff_counts_removed_and_added(tmp_path: Path) -> None:
    mod = _load()
    base = _make_run(
        tmp_path / "base",
        [("1", 0, 0.0, 2.0), ("1", 0, 2.0, 4.0), ("1", 1, 0.0, 4.0)],
    )
    cand = _make_run(
        tmp_path / "cand",
        [("1", 0, 0.0, 2.0), ("1", 0, 2.0, 3.5), ("1", 1, 0.0, 4.0)],
    )
    diff = mod.build(base, cand)
    assert diff["base"]["segments"] == 3
    assert diff["cand"]["segments"] == 3
    assert diff["kept"] == 2
    assert diff["removed"] == 1
    assert diff["added"] == 1
    assert diff["net"] == 0
    row = diff["per_clip"][0]
    assert (row["removed"], row["added"], row["kept"]) == (1, 1, 2)
