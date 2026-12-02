"""Freeze geometry, assemble visual review labels, and score a basketball anchor panel."""

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np

from app.evaluation.golden_freeze import blind_inputs, contained, read_json, sha, write_json

FIELDS = ("sample_id", "status", "team", "number", "role", "visible_evidence")
STATUSES = {"identified", "referee", "other", "unresolved"}
MATCH_ID = "20250501_LAL_MIN"
TEAM_IDS = ("LAL", "MIN")


def verify(root, receipt_name, expected=None):
    receipt = root / receipt_name
    digest = sha(receipt)
    if expected is not None and expected != digest:
        raise ValueError(f"Unexpected freeze receipt: {receipt}")
    for path, checksum in read_json(receipt).items():
        if sha(contained(root, path)) != checksum:
            raise ValueError(f"Frozen artifact changed: {path}")
    return digest


def read_panel(panel):
    digest = verify(panel, "sample-hashes.json")
    plan = read_json(panel / "sample-plan.json")
    match_id = plan.get("match_id", MATCH_ID)
    team_ids = plan.get("team_ids", TEAM_IDS)
    if not isinstance(match_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", match_id):
        raise ValueError("Invalid panel match ID")
    if (
        not isinstance(team_ids, (list, tuple))
        or len(team_ids) != 2
        or any(
            not isinstance(team, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", team)
            for team in team_ids
        )
        or team_ids[0] == team_ids[1]
    ):
        raise ValueError("The panel must declare two distinct team IDs")
    anchors = {a["sample_id"]: a for a in plan["anchors"]}
    if len(anchors) != len(plan["anchors"]) or not anchors:
        raise ValueError("Sample IDs must be distinct and nonempty")
    if len({(a["clip_id"], a["track_id"]) for a in anchors.values()}) != len(anchors):
        raise ValueError("The panel permits one fixed point per raw track and clip")
    return digest, anchors, match_id, team_ids


def freeze_truth(panel, reviews, out):
    panel_digest, anchors, match_id, team_ids = read_panel(panel)
    labels = {}
    identities_by_frame = set()
    for filename in reviews:
        with filename.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if tuple(reader.fieldnames or []) != FIELDS:
                raise ValueError(f"Invalid label columns in {filename}")
            for row in reader:
                sid = row["sample_id"]
                if sid not in anchors or sid in labels or row["status"] not in STATUSES:
                    raise ValueError(f"Unexpected or duplicate label: {sid}")
                if not row["visible_evidence"].strip():
                    raise ValueError(f"Label must cite a visual observation: {sid}")
                if row["status"] == "identified":
                    if (
                        row["team"] not in team_ids
                        or row["role"] != "player"
                        or not re.fullmatch(r"[0-9]{1,2}", row["number"])
                    ):
                        raise ValueError(f"Invalid known identity: {sid}")
                    anchor = anchors[sid]
                    key = (anchor["clip_id"], anchor["frame_idx"], row["team"], row["number"])
                    if key in identities_by_frame:
                        raise ValueError(f"Same visible identity twice in one source frame: {sid}")
                    identities_by_frame.add(key)
                elif row["status"] == "referee" and row["role"] != "referee":
                    raise ValueError(f"Referee status requires referee role: {sid}")
                labels[sid] = row
    if labels.keys() != anchors.keys():
        raise ValueError(f"Missing verdicts: {sorted(anchors.keys() - labels.keys())}")
    out.mkdir()
    columns = (
        *FIELDS,
        "video_id",
        "filename",
        "track_id",
        "frame_idx",
        "bbox_xyxy",
        "target_frame_ranges",
        "person_gt_id",
        "team_id",
        "jersey_number",
    )
    with (out / "annotations.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for sid, anchor in anchors.items():
            label = labels[sid]
            is_known = label["status"] == "identified"
            num = label["number"] if is_known else ""
            writer.writerow(
                {
                    **label,
                    "video_id": anchor["clip_id"],
                    "filename": anchor["filename"],
                    "track_id": anchor["track_id"],
                    "frame_idx": anchor["frame_idx"],
                    "bbox_xyxy": json.dumps(anchor["bbox_xyxy"]),
                    "target_frame_ranges": json.dumps([[anchor["frame_idx"], anchor["frame_idx"]]]),
                    "person_gt_id": f"{match_id}:{label['team']}:{num}" if is_known else "",
                    "team_id": label["team"],
                    "jersey_number": num,
                }
            )
    write_json(
        out / "truth-metadata.json",
        {
            "panel_sha256": panel_digest,
            "match_id": match_id,
            "team_ids": list(team_ids),
            "reviews_sha256": {str(p): sha(p) for p in reviews},
            "label_counts": dict(Counter(r["status"] for r in labels.values())),
            "scope": "Exact-frame visually reviewed identity proxy; no event time or trajectory-wide identity asserted",
        },
    )
    write_json(
        out / "truth-hashes.json",
        {name: sha(out / name) for name in ("annotations.csv", "truth-metadata.json")},
    )


def frame_matches(connection, anchor, *, match_id=MATCH_ID):
    clip, track, frame = anchor["clip_id"], anchor["track_id"], anchor["frame_idx"]
    prefix = f"{clip}_{track}_"
    if not clip.isdecimal() or type(track) is not int or track < 0:
        raise ValueError("Panel clip/track must be numeric")
    matches = []
    for sid, raw, feature_json, vector in connection.execute(
        "SELECT segment_id,segment_json,feature_json,vector_blob FROM dual_stream_segments WHERE match_id=? AND segment_id GLOB ?",
        (match_id, prefix + "*"),
    ):
        segment = json.loads(raw)
        if segment["video_id"] != clip or segment["local_track_id"] != track:
            raise ValueError(f"Raw key disagrees with segment: {sid}")
        if not segment["start_frame"] <= frame <= segment["end_frame"]:
            continue
        for obs in segment["observations"]:
            if obs["frame_idx"] == frame:
                matches.append((sid, obs["bbox_xyxy"], feature_json, vector))
    if len(matches) != 1:
        return {
            "geometry": "missing" if not matches else "ambiguous",
            "segment_id": None,
            "profile_id": None,
            "appearance": None,
            "ocr_number": None,
        }
    sid, bbox, feature_json, vector = matches[0]
    if bbox != anchor["bbox_xyxy"]:
        return {
            "geometry": "bbox_changed",
            "segment_id": sid,
            "profile_id": None,
            "appearance": None,
            "ocr_number": None,
        }
    (decision_json,) = connection.execute(
        "SELECT json FROM dual_stream_decisions WHERE match_id=? AND segment_id=? ORDER BY revision DESC LIMIT 1",
        (match_id, sid),
    ).fetchone()
    decision = json.loads(decision_json)
    profile_id = decision.get("target_player_id")
    if decision["outcome"] == "created_new_identity":
        profile_id = decision["evidence"]["new_player_id"]
    appearance = np.frombuffer(vector, dtype="<f4")
    if (
        appearance.ndim != 1
        or appearance.shape[0] not in (512, 768)
        or not np.isfinite(appearance).all()
        or not np.isclose(np.linalg.norm(appearance), 1)
    ):
        raise ValueError(f"Invalid embedding on {sid}")
    jersey = json.loads(feature_json)["jersey"]
    return {
        "geometry": "matched",
        "segment_id": sid,
        "profile_id": profile_id,
        "appearance": appearance.tolist(),
        "ocr_number": jersey["number"] if jersey else None,
    }


def prepare(panel, gallery, expected, out):
    with blind_inputs():
        panel_digest, anchors, match_id, _ = read_panel(panel)
        gallery_digest = verify(gallery, "artifact-hashes.json", expected)
        if "player-library.sqlite3" not in read_json(gallery / "artifact-hashes.json"):
            raise ValueError("The input SQLite database must be frozen")
        uri = (gallery / "player-library.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            if (
                connection.execute("SELECT 1 FROM matches WHERE match_id=?", (match_id,)).fetchone()
                is None
            ):
                raise ValueError(f"Frozen gallery does not contain panel match {match_id}")
            rows = {
                sid: {"clip_id": a["clip_id"], **frame_matches(connection, a, match_id=match_id)}
                for sid, a in anchors.items()
            }
        out.mkdir()
        write_json(
            out / "machine.json",
            {
                "panel_sha256": panel_digest,
                "match_id": match_id,
                "gallery_sha256": gallery_digest,
                "gallery": str(gallery.resolve()),
                "rows": rows,
                "labels_read": False,
            },
        )
        write_json(out / "machine-hashes.json", {"machine.json": sha(out / "machine.json")})


def ratio(a, b):
    return a / b if b else None


def same_profile(left, right):
    return bool(left["profile_id"] and left["profile_id"] == right["profile_id"])


def independent(left, right):
    return abs(int(left["clip_id"]) - int(right["clip_id"])) > 1


def pair_scores(rows):
    overall, same_team = Counter(), Counter()
    wrong_pairs = []
    for a, b in combinations(rows, 2):
        if not independent(a, b):
            continue
        pred = same_profile(a, b)
        if pred:
            overall["all_same_profile"] += 1
        if not a["truth"] or not b["truth"]:
            if pred:
                overall["unjudged_same_profile"] += 1
                if {a["role"], b["role"]} == {"player", "referee"}:
                    overall["player_referee_same_profile"] += 1
            continue
        truth = a["truth"] == b["truth"]
        outcome = {
            (True, True): "tp",
            (False, True): "fp",
            (True, False): "fn",
            (False, False): "tn",
        }[truth, pred]
        overall[outcome] += 1
        if a["team"] == b["team"]:
            same_team[outcome] += 1
        if outcome == "fp":
            wrong_pairs.append(
                {
                    "left": a["sample_id"],
                    "right": b["sample_id"],
                    "left_truth": a["truth"],
                    "right_truth": b["truth"],
                    "profile_id": a["profile_id"],
                }
            )

    def summarize(count):
        tp, fp, fn, tn = (count[k] for k in ("tp", "fp", "fn", "tn"))
        return {
            **dict(count),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "false_merge_rate": ratio(fp, tp + fp),
        }

    return {
        "overall": summarize(overall),
        "within_team": summarize(same_team),
        "false_pairs": wrong_pairs,
    }


def retrieval(rows):
    query_results = []
    empty_queries = missing_queries = 0
    for query in rows:
        gallery = [g for g in rows if independent(query, g)]
        positives = sum(g["truth"] == query["truth"] for g in gallery)
        if positives == 0:
            empty_queries += 1
            continue
        if query["appearance"] is None:
            missing_queries += 1
            query_results.append(
                {"query": query["sample_id"], "valid_positives": positives, "rank": None, "ap": 0.0}
            )
            continue
        vector = np.asarray(query["appearance"], dtype=np.float32)
        distances = [
            (
                float(1 - np.dot(vector, g["appearance"])),
                g["sample_id"],
                g["truth"] == query["truth"],
            )
            for g in gallery
            if g["appearance"] is not None
        ]
        ranks = [rank for rank, (_, _, same) in enumerate(sorted(distances), 1) if same]
        query_results.append(
            {
                "query": query["sample_id"],
                "valid_positives": positives,
                "rank": ranks[0] if ranks else None,
                "ap": sum((i + 1) / rank for i, rank in enumerate(ranks)) / positives,
            }
        )
    n = len(query_results)
    return {
        "queries_scored": n,
        "queries_without_valid_positive": empty_queries,
        "queries_missing_embedding": missing_queries,
        "mAP": ratio(sum(q["ap"] for q in query_results), n),
        "rank_1": ratio(sum(q["rank"] == 1 for q in query_results), n),
        "rank_5": ratio(sum(q["rank"] is not None and q["rank"] <= 5 for q in query_results), n),
        "per_query": query_results,
    }


def score(prepared, machine_hash, truth, truth_hash, out):
    from app.evaluation.golden_score import align_identities

    verify(prepared, "machine-hashes.json", machine_hash)
    verify(truth, "truth-hashes.json", truth_hash)
    machine = read_json(prepared / "machine.json")
    truth_metadata = read_json(truth / "truth-metadata.json")
    if machine["panel_sha256"] != truth_metadata["panel_sha256"]:
        raise ValueError("Labels and frozen geometry refer to different samples")
    match_id = machine.get("match_id", MATCH_ID)
    if truth_metadata.get("match_id", MATCH_ID) != match_id:
        raise ValueError("Labels and frozen geometry refer to different matches")
    with (truth / "annotations.csv").open(newline="", encoding="utf-8") as stream:
        rows = [
            {**label, **machine["rows"][label["sample_id"]], "truth": label["person_gt_id"]}
            for label in csv.DictReader(stream)
        ]
    if {r["sample_id"] for r in rows} != machine["rows"].keys() or len(rows) != len(
        machine["rows"]
    ):
        raise ValueError("Answers do not cover the declared sample IDs exactly once")
    known = [r for r in rows if r["truth"]]
    aligned = align_identities([{**r, "identity": r["profile_id"]} for r in known])
    correct = sum(
        r["profile_id"] is not None and r["profile_id"] == aligned[r["truth"]] for r in known
    )
    split = defaultdict(set)
    for r in known:
        if r["profile_id"]:
            split[r["truth"]].add(r["profile_id"])
    ranked = retrieval(known)
    out.mkdir()
    write_json(
        out / "summary.json",
        {
            "gallery": machine["gallery"],
            "match_id": match_id,
            "samples": len(rows),
            "geometry": dict(Counter(r["geometry"] for r in rows)),
            "truth_statuses": dict(Counter(r["status"] for r in rows)),
            "identified_players": len({r["truth"] for r in known}),
            "all_assigned": sum(bool(r["profile_id"]) for r in rows),
            "known_assigned": sum(bool(r["profile_id"]) for r in known),
            "known_deferred": sum(
                r["geometry"] == "matched" and not r["profile_id"] for r in known
            ),
            "known_correct_injective": correct,
            "known_denominator": len(known),
            "correct_over_all_fixed_anchors_lower_bound": ratio(correct, len(rows)),
            "known_identities_with_split_profiles": sum(len(v) > 1 for v in split.values()),
            "pair_scores": pair_scores(rows),
            "tracklet_retrieval": ranked,
        },
    )
    write_json(
        out / "anchor-results.json",
        [{k: v for k, v in r.items() if k != "appearance"} for r in rows],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    seal = sub.add_parser("seal-labels")
    seal.add_argument("--panel", type=Path, required=True)
    seal.add_argument("--reviews", type=Path, nargs="+", required=True)
    machine = sub.add_parser("prepare")
    machine.add_argument("--panel", type=Path, required=True)
    machine.add_argument("--gallery", type=Path, required=True)
    machine.add_argument("--expected-gallery-hash", required=True)
    grading = sub.add_parser("score")
    grading.add_argument("--prepared", type=Path, required=True)
    grading.add_argument("--expected-machine-hash", required=True)
    grading.add_argument("--truth", type=Path, required=True)
    grading.add_argument("--expected-truth-hash", required=True)
    for command in (seal, machine, grading):
        command.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.stage == "seal-labels":
        freeze_truth(args.panel, args.reviews, args.out)
    elif args.stage == "prepare":
        prepare(args.panel, args.gallery, args.expected_gallery_hash, args.out)
    else:
        score(
            args.prepared,
            args.expected_machine_hash,
            args.truth,
            args.expected_truth_hash,
            args.out,
        )


if __name__ == "__main__":
    main()
