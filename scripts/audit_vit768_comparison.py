"""Read-only checks for comparisons of frozen ReID runs; never runs inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(root: Path, name: str, expected: str | None = None) -> dict:
    """Fail closed on changed receipts, missing files, or escaping paths."""
    root = root.resolve()
    receipt = root / name
    digest = sha256(receipt)
    if expected is not None and digest != expected:
        raise ValueError(f"Receipt hash mismatch: {receipt}")
    manifest = json.loads(receipt.read_text())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f"Empty or invalid manifest: {receipt}")
    for relative, checksum in manifest.items():
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes root: {relative}")
        if sha256(path) != checksum:
            raise ValueError(f"Artifact hash mismatch: {path}")
    return {"root": str(root), "receipt": name, "sha256": digest, "verified": len(manifest)}


def database_facts(path: Path) -> dict:
    """Inspect immutable SQLite bytes without migration or sidecar writes."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        foreign_keys = conn.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != [("ok",)] or foreign_keys:
            raise ValueError(f"Invalid frozen database: {path}")
        conn.row_factory = sqlite3.Row
        configs = [dict(row) for row in conn.execute("SELECT * FROM dual_stream_revision_configs")]
        dimensions = [
            dict(row)
            for row in conn.execute(
                "SELECT shape_json, length(vector_blob) AS bytes, count(*) AS count "
                "FROM dual_stream_segments GROUP BY shape_json, length(vector_blob)"
            )
        ]
        models = [
            dict(row)
            for row in conn.execute(
                "SELECT json_extract(feature_json, '$.appearance.model_name') AS model_name, "
                "count(*) AS count FROM dual_stream_segments GROUP BY model_name"
            )
        ]
        return {
            "integrity": "ok",
            "foreign_key_errors": 0,
            "configs": configs,
            "dimensions": dimensions,
            "models": models,
        }


def compare_panel_rows(old: list[dict], new: list[dict]) -> dict:
    """Only compare the same exact-frame labels; never extrapolate to whole tracks."""

    def index(rows):
        result = {row["sample_id"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate panel sample")
        return result

    left, right = index(old), index(new)
    if left.keys() != right.keys():
        raise ValueError("Different fixed panel samples")
    for sid in left:
        for field in ("truth", "status", "clip_id", "track_id", "frame_idx", "bbox_xyxy"):
            if left[sid].get(field) != right[sid].get(field):
                raise ValueError(f"Different panel {field}: {sid}")
    return {
        "same_exact_frame_labels": True,
        "samples": len(left),
        "known_denominator": sum(bool(row["truth"]) for row in old),
        "geometry_old": {
            key: sum(row["geometry"] == key for row in old)
            for key in {row["geometry"] for row in old}
        },
        "geometry_new": {
            key: sum(row["geometry"] == key for row in new)
            for key in {row["geometry"] for row in new}
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text())
    report = {}
    for key, source in sources.items():
        root = Path(source["root"])
        checks = [verify_manifest(root, "artifact-hashes.json", source.get("expected"))]
        for receipt in source.get("extra_receipts", []):
            checks.append(verify_manifest(root, receipt))
        report[key] = {
            "manifests": checks,
            "database": database_facts(root / "player-library.sqlite3"),
        }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
