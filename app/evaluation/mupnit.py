"""Independent MuPNIT scoring. No inference, appearance, OCR, or gallery imports.

A row represents one frozen machine detection, geometrically matched at most
once to the manually verified ground truth. Profiles are predicted archive IDs.
Labels are read only by this independent scoring stage after external hash gates.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(root: Path, files: dict[str, str]) -> None:
    root = root.resolve()
    for name, expected in files.items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Frozen artifact escapes root: {name}")
        if file_sha(path) != expected:
            raise ValueError(f"Frozen artifact hash mismatch: {name}")


def read_gt(path: Path) -> list[dict]:
    rows = []
    with path.open() as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            frame, identity = int(row[0]), int(row[1])
            x, y, width, height = map(float, row[2:6])
            if frame < 1 or not 1 <= identity <= 211 or width <= 0 or height <= 0:
                raise ValueError("Invalid MuPNIT ground truth")
            rows.append(
                {"frame_idx": frame - 1, "gt": str(identity), "bbox": [x, y, x + width, y + height]}
            )
    return rows


def match_boxes(predicted: list, truth: list, threshold: float = 0.5) -> list[tuple]:
    """Maximum-cardinality IoU correspondence; then maximize IoU among ties."""
    if not 0 < threshold <= 1:
        raise ValueError("Invalid IoU threshold")
    if not predicted or not truth:
        return []
    from scipy.optimize import linear_sum_assignment

    p, t = np.asarray(predicted, dtype=float), np.asarray(truth, dtype=float)
    intersection = np.prod(
        np.maximum(
            0,
            np.minimum(p[:, None, 2:], t[None, :, 2:]) - np.maximum(p[:, None, :2], t[None, :, :2]),
        ),
        axis=2,
    )
    area_p = np.prod(np.maximum(0, p[:, 2:] - p[:, :2]), axis=1)
    area_t = np.prod(np.maximum(0, t[:, 2:] - t[:, :2]), axis=1)
    iou = intersection / np.maximum(1e-12, area_p[:, None] + area_t[None, :] - intersection)
    valid = iou >= threshold
    weight = valid.astype(float) + np.where(valid, iou / (min(iou.shape) + 1), 0)
    rr, cc = linear_sum_assignment(weight, maximize=True)
    return [(int(a), int(b), float(iou[a, b])) for a, b in zip(rr, cc, strict=True) if valid[a, b]]


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_clusters(rows: list[dict], gt_counts: dict[str, int]) -> dict:
    """Report mixture, one-to-one identity accuracy, coverage and fragmentation."""
    from scipy.optimize import linear_sum_assignment

    table: dict[str, Counter] = defaultdict(Counter)
    output = raw_matched = archive_matched = unknown = multiple = 0
    all_profiles, raw_gt_counts = set(), Counter()
    for row in rows:
        profiles = sorted(set(row["profiles"]))
        all_profiles.update(profiles)
        identity = row["gt"]
        if identity is not None and identity not in gt_counts:
            raise ValueError("Machine correspondence refers to absent ground truth")
        output += len(profiles)
        multiple += len(profiles) > 1
        if identity is None:
            unknown += len(profiles)
            continue
        raw_matched += 1
        raw_gt_counts[identity] += 1
        archive_matched += bool(profiles)
        for profile in profiles:
            table[profile][identity] += 1
    total = sum(gt_counts.values())
    if raw_matched > total or any(raw_gt_counts[g] > n for g, n in gt_counts.items()):
        raise ValueError("Geometry correspondence double counts ground truth")
    profiles, identities = sorted(table), sorted(gt_counts)
    correct, mapping = 0, {}
    if profiles and identities:
        matrix = np.array([[table[p][g] for g in identities] for p in profiles], dtype=np.int64)
        rr, cc = linear_sum_assignment(matrix, maximize=True)
        for a, b in zip(rr, cc, strict=True):
            if matrix[a, b]:
                correct += int(matrix[a, b])
                mapping[profiles[a]] = identities[b]
    matched = sum(sum(counts.values()) for counts in table.values())
    contamination = sum(sum(c.values()) - max(c.values()) for c in table.values())
    pairs = sum(math.comb(sum(c.values()), 2) for c in table.values())
    false_pairs = pairs - sum(math.comb(n, 2) for c in table.values() for n in c.values())
    gt_profiles = {g: [p for p in profiles if table[p][g]] for g in identities}
    return {
        "truth_observations": total,
        "raw_detection_observations": len(rows),
        "raw_gt_matched_observations": raw_matched,
        "raw_detection_coverage": _rate(raw_matched, total),
        "output_assignment_observations": output,
        "output_without_gt_match": unknown,
        "matched_archive_observations": archive_matched,
        "archive_coverage": _rate(archive_matched, total),
        "one_to_one_correct_observations": correct,
        "correct_archive_coverage": _rate(correct, total),
        "archive_precision": _rate(correct, output),
        "majority_contaminating_observations": contamination,
        "gt_matched_assignment_observations": matched,
        "majority_contamination_rate": _rate(contamination, matched),
        "gt_supported_profiles": len(profiles),
        "all_output_profiles": len(all_profiles),
        "profiles_without_gt_match": len(all_profiles - set(profiles)),
        "strict_mixed_profiles": sum(len(c) > 1 for c in table.values()),
        "sustained_mixed_profiles": sum(
            sum(n >= max(5, 0.01 * sum(c.values())) for n in c.values()) > 1 for c in table.values()
        ),
        "strict_mixed_profile_rate": _rate(sum(len(c) > 1 for c in table.values()), len(profiles)),
        "false_merge_pairs": false_pairs,
        "within_profile_pairs": pairs,
        "false_merge_pair_rate": _rate(false_pairs, pairs),
        "gt_identities": len(identities),
        "gt_identities_without_archive": sum(not ps for ps in gt_profiles.values()),
        "fragmented_gt_identities": sum(len(ps) > 1 for ps in gt_profiles.values()),
        "extra_profiles_for_known_identities": sum(
            max(0, len(ps) - 1) for ps in gt_profiles.values()
        ),
        "multiple_profile_detections": multiple,
        "profile_to_gt_one_to_one": mapping,
        "profile_confusion": {p: dict(c) for p, c in table.items()},
    }
