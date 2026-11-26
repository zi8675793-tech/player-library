"""Export frozen player assignments that have direct, repeated number evidence for review."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from app.evaluation.golden_freeze import blind_inputs, read_json, sha, write_json
from scripts.lal_min_gold_benchmark import verify

REVIEW_FIELDS = (
    "match_id",
    "clip_id",
    "track_id",
    "start_frame",
    "end_frame",
    "segment_id",
    "team",
    "profile_number",
    "player_id",
    "ocr_confidence",
    "ocr_vote_weight",
    "review_status",
)
UNKNOWN_TEAMS = {"", "UNKNOWN", "NONE"}
REQUIRED_ARTIFACTS = {"player-library.sqlite3", "segments.csv", "summary.json"}


def _number_evidence(jersey: dict | None, number: str) -> tuple[float, float] | None:
    if not jersey or not jersey["legible"] or jersey["number"] != int(number):
        return None
    confidence = jersey["confidence"]
    votes = jersey["votes"]
    weight = votes.get(number, 0.0)
    # Each observation contributes at most one vote of weight <= 1.
    if confidence < 0.8 or weight <= 1.0:
        return None
    if any(other != number and vote >= 0.8 for other, vote in votes.items()):
        return None
    return confidence, weight


def _select_candidates(rows: list[dict], jerseys: dict, match_id: str) -> list[dict]:
    profiles = defaultdict(set)
    teams = defaultdict(set)
    player_rows = []
    for row in rows:
        team, number, profile = row["team"], row["profile_number"], row["player_id"]
        if row["role"] != "player" or team.upper() in UNKNOWN_TEAMS or not number or not profile:
            continue
        profiles[(team, number)].add(profile)
        teams[profile].add(team)
        player_rows.append(row)

    candidates = defaultdict(list)
    for row in player_rows:
        team, number, profile = row["team"], row["profile_number"], row["player_id"]
        if (
            len(profiles[(team, number)]) != 1
            or len(teams[profile]) != 1
            or row["is_transition"].lower() != "false"
            or int(row["observations"]) < 2
        ):
            continue
        evidence = _number_evidence(jerseys[row["segment_id"]], number)
        if evidence:
            confidence, weight = evidence
            candidates[profile].append(
                {
                    **row,
                    "match_id": match_id,
                    "ocr_confidence": confidence,
                    "ocr_vote_weight": weight,
                    "review_status": "needs_review",
                }
            )
    return sorted(
        (
            row
            for group in candidates.values()
            if len({row["clip_id"] for row in group}) >= 2
            for row in group
        ),
        key=lambda row: (
            row["team"],
            int(row["profile_number"]),
            int(row["clip_id"]),
            int(row["start_frame"]),
            int(row["track_id"]),
        ),
    )


def export(gallery: Path, expected_gallery_hash: str, out: Path) -> None:
    with blind_inputs():
        manifest_hash = verify(gallery, "artifact-hashes.json", expected_gallery_hash)
        if not REQUIRED_ARTIFACTS <= read_json(gallery / "artifact-hashes.json").keys():
            raise ValueError("Frozen gallery must include its database and segment export")
        match_id = read_json(gallery / "summary.json")["match_id"]
        with (gallery / "segments.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        uri = (gallery / "player-library.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            jerseys = {
                sid: json.loads(feature)["jersey"]
                for sid, feature in connection.execute(
                    "SELECT segment_id, feature_json FROM dual_stream_segments WHERE match_id=?",
                    (match_id,),
                )
            }
        if len(rows) != len(jerseys) or {row["segment_id"] for row in rows} != jerseys.keys():
            raise ValueError("Segment export and database disagree on segment IDs")
        selected = _select_candidates(rows, jerseys, match_id)
        out.mkdir()
        candidate_path = out / "review-candidates.csv"
        with candidate_path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(selected)
        write_json(
            out / "review-summary.json",
            {
                "match_id": match_id,
                "source_gallery_sha256": manifest_hash,
                "source_segments": len(rows),
                "review_candidates": len(selected),
                "review_profiles": len({row["player_id"] for row in selected}),
                "review_status": "needs_review",
            },
        )
        write_json(
            out / "candidate-hashes.json",
            {name: sha(out / name) for name in ("review-candidates.csv", "review-summary.json")},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--expected-gallery-hash", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.gallery, args.expected_gallery_hash, args.out)


if __name__ == "__main__":
    main()
