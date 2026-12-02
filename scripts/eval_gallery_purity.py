"""Score gallery purity / fragmentation on human-labeled tracks.

Reads a gallery ``segments.csv`` (clip_id, track_id, player_id, outcome) and
joins it with human labels keyed by ``(clip_id, track_id)``. Only labeled
tracks are scored; unlabeled segments still count toward coverage.

Metrics:
  * labeled coverage: labeled segments with an assignment / labeled segments
  * purity: 1 - (labeled assigned segments that disagree with their profile's
    majority identity / labeled assigned segments)
  * fragmentation: extra profiles per true identity = sum(max(0, k - 1))
  * pair errors: same profile + different identity (mixed), same identity +
    different profile (split)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def normalize_identity(raw: str) -> str:
    """Canonicalize ``20250501_LAL_MIN:LAL:23`` and ``LAL 23`` to ``LAL:23``."""
    text = (raw or "").strip()
    if not text:
        return ""
    if ":" in text:
        parts = [part for part in text.split(":") if part]
        if len(parts) >= 2:
            return f"{parts[-2]}:{parts[-1]}"
    parts = text.split()
    if len(parts) == 2:
        return f"{parts[0]}:{parts[1]}"
    return text


def load_annotations(path: Path) -> dict[tuple[str, int], set[str]]:
    labels: dict[tuple[str, int], set[str]] = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("status") != "identified":
                continue
            gt = normalize_identity(row.get("person_gt_id") or "")
            if not gt:
                continue
            labels[(str(row["video_id"]), int(row["track_id"]))].add(gt)
    return labels


def load_extra(path: Path) -> dict[tuple[str, int], set[str]]:
    payload = json.loads(path.read_text())
    labels: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in payload.get("rows", []):
        if row.get("flag"):
            continue
        identity = normalize_identity(row.get("identity") or "")
        if not identity:
            continue
        labels[(str(row["clip"]), int(row["track"]))].add(identity)
    return labels


def load_segments(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def score(segments: list[dict], labels: dict[tuple[str, int], set[str]]) -> dict:
    per_segment = []
    for row in segments:
        key = (str(row["clip_id"]), int(row["track_id"]))
        identities = labels.get(key)
        if not identities or len(identities) != 1:
            continue
        per_segment.append(
            {
                "clip": key[0],
                "track": key[1],
                "segment_id": row["segment_id"],
                "identity": next(iter(identities)),
                "player_id": (row.get("player_id") or "").strip() or None,
                "outcome": row.get("outcome", ""),
            }
        )

    assigned = [item for item in per_segment if item["player_id"]]
    profile_to_identities: dict[str, Counter[str]] = defaultdict(Counter)
    identity_to_profiles: dict[str, set[str]] = defaultdict(set)
    for item in assigned:
        profile_to_identities[item["player_id"]][item["identity"]] += 1
        identity_to_profiles[item["identity"]].add(item["player_id"])

    majority_correct = 0
    mixed_pairs = 0
    per_profile = {}
    for pid, counts in profile_to_identities.items():
        total = sum(counts.values())
        top_identity, top_count = counts.most_common(1)[0]
        majority_correct += top_count
        mixed_pairs += total * (total - 1) // 2 - top_count * (top_count - 1) // 2
        per_profile[pid] = {
            "segments": total,
            "majority_identity": top_identity,
            "majority_share": round(top_count / total, 4),
            "identities": dict(counts),
        }

    split_pairs = 0
    per_identity = {}
    for identity, pids in identity_to_profiles.items():
        members = sum(sum(profile_to_identities[p].values()) for p in pids)
        split_pairs += members * (members - 1) // 2 - sum(
            sum(profile_to_identities[p].values())
            * (sum(profile_to_identities[p].values()) - 1)
            // 2
            for p in pids
        )
        per_identity[identity] = {
            "profiles": len(pids),
            "extra_profiles": max(0, len(pids) - 1),
            "segments": members,
        }

    labeled_total = len(per_segment)
    assigned_total = len(assigned)
    return {
        "labeled_tracks": len({(i["clip"], i["track"]) for i in per_segment}),
        "labeled_segments": labeled_total,
        "labeled_assigned": assigned_total,
        "labeled_deferred": labeled_total - assigned_total,
        "labeled_coverage": round(assigned_total / labeled_total, 4) if labeled_total else None,
        "purity": round(majority_correct / assigned_total, 4) if assigned_total else None,
        "impurity": round(1 - majority_correct / assigned_total, 4) if assigned_total else None,
        "mixed_pairs": mixed_pairs,
        "split_pairs": split_pairs,
        "extra_profiles": sum(v["extra_profiles"] for v in per_identity.values()),
        "profiles_with_labels": len(profile_to_identities),
        "identities_with_labels": len(identity_to_profiles),
        "per_profile": per_profile,
        "per_identity": per_identity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, action="append", default=[])
    parser.add_argument("--extra-labels", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels: dict[tuple[str, int], set[str]] = defaultdict(set)
    for path in args.annotations:
        for key, values in load_annotations(path).items():
            labels[key] |= values
    for path in args.extra_labels:
        for key, values in load_extra(path).items():
            labels[key] |= values

    report = score(load_segments(args.segments), labels)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    summary = {k: v for k, v in report.items() if k not in ("per_profile", "per_identity")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
