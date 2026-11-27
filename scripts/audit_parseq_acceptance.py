"""Read-only provenance and OCR acceptance checks, separate from model inference.

Manifest auditing never opens evaluation labels. Evaluation summaries consume only
already frozen predictions; exact-frame truth is handled by the existing firewall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SOURCES = {"ebard", "ebard_neg", "svhn", "synthetic", "synthetic_neg"}
FORBIDDEN = (
    "/test/",
    "annotations.csv",
    "/target/",
    "lal-min-gold",
    "okc-den-gold",
    "blind-audit",
    "data_lal_min",
    "pl-nba-okc-den",
    "parseq-triple-bench",
    "vit-triple-bench",
    "lal-min-v3-acceptance",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_training_path(path: Path) -> None:
    # Check the stated location and the resolved location, including symlink aliases.
    for spelling in (path.absolute().as_posix(), path.resolve().as_posix()):
        if any(token in spelling.lower() for token in FORBIDDEN):
            raise ValueError(f"Evaluation path is forbidden for training: {path}")


def copy_machine_sources(source: Path, destination: Path) -> dict[str, str]:
    """Copy executable sources without importing review JSON into a blind run.

    Source files outside the repository through symlinks are refused. This is
    deliberately a source whitelist, not a list of known answer filenames.
    """
    root = source.resolve()
    selected = [
        path
        for folder in ("app", "scripts")
        for path in (root / folder).rglob("*")
        if path.is_file() and path.suffix in {".py", ".sql"} and "__pycache__" not in path.parts
    ]
    selected.extend(
        root / name
        for name in ("pyproject.toml", "uv.lock", "run_real_batches.py", "run_py310_module.py")
        if (root / name).is_file()
    )
    for path in selected:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Source symlink escapes repository: {path}")
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in sorted(selected):
        relative = path.relative_to(root)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(target)
    return hashes


def audit_manifests(train: Path, val: Path) -> dict[str, Any]:
    summaries = {}
    memberships: dict[str, dict[str, set[str]]] = {}
    for split, manifest in (("train", train), ("val", val)):
        clean_training_path(manifest)
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"Empty {split} manifest")
        groups: dict[str, set[str]] = defaultdict(set)
        source_counts: Counter[str] = Counter()
        negative_count = existing = 0
        for row in rows:
            source, label = row["source"], row["label"]
            if source not in SOURCES or row["split"] != split:
                raise ValueError("Unexpected source or split")
            if not isinstance(label, str) or re.fullmatch(r"[0-9]{0,2}", label) is None:
                raise ValueError("Labels must be empty or one/two ASCII digits")
            if source.endswith("_neg") != (label == ""):
                raise ValueError("Negative source and label disagree")
            seq = row["seq_id"]
            if not isinstance(seq, str) or not seq:
                raise ValueError("Missing sequence identifier")
            image = Path(row["image_path"])
            if not image.is_absolute():
                image = manifest.parent / image
            clean_training_path(image)
            key = str(image.resolve())
            if key in groups["images"]:
                raise ValueError("Duplicate image in manifest")
            groups["images"].add(key)
            groups["sequences"].add(seq)
            if source.startswith("ebard"):
                game = row.get("game_id")
                if not isinstance(game, str) or not game or not seq.startswith(f"ebard_{game}_"):
                    raise ValueError("E-BARD sequence/game identifiers disagree")
                groups["games"].add(game)
            source_counts[source] += 1
            negative_count += label == ""
            existing += image.is_file()
        memberships[split] = groups
        summaries[split] = {
            "rows": len(rows),
            "by_source": dict(source_counts),
            "empty_labels": negative_count,
            "sequences": len(groups["sequences"]),
            "games": sorted(groups["games"]),
            "image_files_present": existing,
            "manifest_sha256": sha256(manifest),
        }
    for kind in ("images", "sequences", "games"):
        if memberships["train"][kind] & memberships["val"][kind]:
            raise ValueError(f"Train/validation {kind} overlap")
    return {
        "splits": summaries,
        "image_path_overlap": 0,
        "sequence_overlap": 0,
        "game_overlap": 0,
        "pixel_leakage_certified": False,
        "limitation": "Manifests prove declared groups and paths only; historical image bytes and player IDs are not recorded.",
    }


def verify_frozen(root: Path, expected_manifest_sha256: str) -> dict[str, Any]:
    """Validate a previously recorded external digest before opening frozen data."""
    manifest = root / "artifact-hashes.json"
    if sha256(manifest) != expected_manifest_sha256:
        raise ValueError("External freeze digest mismatch")
    hashes = json.loads(manifest.read_text())
    if not hashes:
        raise ValueError("Empty freeze manifest")
    resolved_root = root.resolve()
    for relative, checksum in hashes.items():
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(resolved_root):
            raise ValueError("Frozen path escapes run directory")
        if sha256(path) != checksum:
            raise ValueError(f"Frozen file mismatch: {relative}")
    return {"manifest_sha256": expected_manifest_sha256, "verified_files": len(hashes)}


def summarize_ocr_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Acceptance precision includes misread positives and accepted negatives.

    Expected columns: truth (str), number (int or None). Every input stays in
    its fixed positive/negative denominator, including abstentions.
    """
    if any(re.fullmatch(r"[0-9]{0,2}", r["truth"]) is None for r in records):
        raise ValueError("Invalid OCR truth")
    positives = [r for r in records if r["truth"]]
    negatives = [r for r in records if not r["truth"]]
    accepted = [r for r in records if r["number"] is not None]
    correct = sum(r["number"] == int(r["truth"]) for r in positives)
    false_positive = sum(r["number"] is not None for r in negatives)
    two_digit = [r for r in positives if len(r["truth"]) == 2]
    truncated = sum(
        r["number"] is not None and 0 <= r["number"] <= 9 and str(r["number"]) in r["truth"]
        for r in two_digit
    )

    def ratio(a: int, b: int) -> float | None:
        return a / b if b else None

    return {
        "samples": len(records),
        "positives": len(positives),
        "negatives": len(negatives),
        "accepted": len(accepted),
        "correct": correct,
        "precision": ratio(correct, len(accepted)),
        "recall": ratio(correct, len(positives)),
        "negative_false_positives": false_positive,
        "negative_fpr": ratio(false_positive, len(negatives)),
        "two_digit_count": len(two_digit),
        "two_to_one": truncated,
        "two_to_one_rate": ratio(truncated, len(two_digit)),
    }


def segment_confirmation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report machine-predicted team/role groups without calling them truth."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups["all_segments"].append(row)
        if not row["is_transition"]:
            groups["nontransition"].append(row)
            groups[f"role:{row['role']}"].append(row)
            if row["role"] == "player":
                groups[f"predicted_player_team:{row['team']}"].append(row)
    return {
        key: {
            "denominator": len(items),
            "confirmed": sum(r["number"] is not None for r in items),
            "rate": sum(r["number"] is not None for r in items) / len(items),
        }
        for key, items in sorted(groups.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit_manifests(args.train, args.val)
    # An audit must not overwrite a previous signed record.
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
