"""Read-only CPU audit of *stored* OCR; never instantiates an OCR/ReID backend.

Run with ``uv run python scripts/audit_ocr_readability.py`` from the repository.
Inputs are opened read-only, videos are SHA-256 checked against frozen manifests,
and every output is exclusive-created in a new run directory. Missing pixel or
OCR evidence remains unknown. No labels or identity seeds are read.

The mode is a reproducible noise PROXY, not a ground-truth jersey number. A
nonmodal read can be a real identity switch; the report separates that hypothesis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.features.jersey_number import (  # noqa: E402
    _is_border_truncated_single_digit,
    _torso,
    assess_image_quality,
    bbox_iou,
    prepare_jersey_torso_roi,
)

REPO = Path(__file__).resolve().parents[1]
LAL = REPO / (
    "var/remote-queue-20261202/phase1-d/run-20261202T204051Z-sequential-random5/"
    "safety-return/safety-pull-20261202T214255Z"
)
GSW = REPO / "var/gswhou-pilot/run-20261202T204747Z"
CASES = ("3_4_0", "30_0_0", "43_8_117")
CLASSES = ("unreadable", "neighbor_digit", "digit_confusion", "suspected_switch", "unresolved")
CLASS_NAMES = {
    "unreadable": "不可读/遮挡代理",
    "neighbor_digit": "邻人数字嫌疑（几何重叠且邻轨同帧同号）",
    "digit_confusion": "数字混淆嫌疑（余项，非已证实误读）",
    "suspected_switch": "疑似真实换人",
    "unresolved": "像素证据缺失，未归因",
}
POLICY = {
    "version": "ocr-readability-audit-v1",
    "base": "existing assess_image_quality > 0 + prepare_jersey_torso_roi + border digit guard",
    "expanded": "base + h>=96,w>=40,torso h/w>=24 + no frame-edge clipping + overlap IoU<=0.20",
    "overlap_iou": 0.20,  # Existing select_ocr_recheck_candidates default, not fitted here.
    "min_crop_height": 96,
    "min_crop_width": 40,
    "min_torso_side": 24,
    "switch_min_support_per_side": 3,
    "switch_min_span_frames": 8,
    "switch_min_side_purity": 0.90,
    "switch_fallback": "non-overlapping repeated number ranges; each side's modal number differs",
    "warning": "Expanded geometry thresholds are an uncalibrated simulation, not production defaults.",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def readonly_db(path):
    path = Path(path).resolve(strict=True)
    # Reject active WAL: immutable=1 must only read a self-contained frozen snapshot.
    if Path(str(path) + "-wal").exists() and Path(str(path) + "-wal").stat().st_size:
        raise ValueError(f"Nonempty WAL beside snapshot: {path}")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only=ON")
    return conn


def load_audits(path):
    frames, audits = {}, {}
    with readonly_db(path) as conn:
        for request_id, raw in conn.execute(
            "SELECT request_id,payload_json FROM workflow_operations ORDER BY request_id"
        ):
            audit = json.loads(raw).get("segment_consistency")
            if audit is None:
                continue
            sid = audit["source_segment_id"]
            clip, track, _ = sid.rsplit("_", 2)
            keys = []
            # Deliberately ignore decisions/candidates: they contain repeated frame copies.
            for item in audit["evidence"]["frames"]:
                key = (clip, int(track), int(item["frame_idx"]))
                record = {
                    "number": item.get("number"),
                    "number_confidence": item.get("number_confidence"),
                    "votes": item.get("votes"),
                    "stored_number_conflict": item.get("number_conflict"),
                    "stored_reasons": item.get("reasons", []),
                    "team_posterior": item.get("team_posterior"),
                }
                if key in frames:
                    old = {k: v for k, v in frames[key].items() if k != "source_ids"}
                    if old != record:
                        raise ValueError(f"Conflicting frame evidence: {key}")
                    frames[key]["source_ids"].append(sid)
                else:
                    frames[key] = {**record, "source_ids": [sid]}
                keys.append(key)
            audits[sid] = {
                "keys": keys,
                "request_id": request_id,
                "version": audit.get("version"),
                "status": audit.get("status"),
                "policy_sha256": audit.get("policy_sha256"),
            }
    return frames, audits


def load_observations(db, raw_root=None, clips=None):
    rows = {}
    with readonly_db(db) as conn:
        for clip, track, frame, raw in conn.execute(
            "SELECT clip_id,track_id,frame_idx,json FROM track_observations"
        ):
            if frame is not None:
                rows[(clip, int(track), frame)] = json.loads(raw)
    if raw_root is not None:
        for path in sorted(Path(raw_root).glob("*/tracks.jsonl")):
            if clips is not None and path.parent.name not in clips:
                continue
            with path.open() as stream:
                for line in stream:
                    item = json.loads(line)
                    key = (path.parent.name, int(item["track_id"]), item["frame_idx"])
                    if key in rows and not np.allclose(
                        rows[key]["bbox_xyxy"], item["bbox_xyxy"], atol=1e-6, rtol=0
                    ):
                        raise ValueError(f"Raw/DB bbox mismatch: {key}")
                    rows.setdefault(key, item)
    return rows


def intersect(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def rectangle_union_area(rectangles):
    """Exact union, avoiding double counting two overlapping neighbors."""
    xs = sorted({x for r in rectangles for x in (r[0], r[2])})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        ys = sorted((r[1], r[3]) for r in rectangles if r[0] < right and r[2] > left)
        length, end = 0.0, -math.inf
        for low, high in ys:
            length += max(0.0, high - max(low, end))
            end = max(end, high)
        area += (right - left) * length
    return area


def geometry(box, frame_shape, neighbors):
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    torso = (x1 + 0.15 * w, y1 + 0.16 * h, x1 + 0.85 * w, y1 + 0.62 * h)
    area = max(1.0, (torso[2] - torso[0]) * (torso[3] - torso[1]))
    intersections = [
        (max(torso[0], b[0]), max(torso[1], b[1]), min(torso[2], b[2]), min(torso[3], b[3]))
        for _, b in neighbors
        if intersect(torso, b) > 0
    ]
    overlaps = [(track, bbox_iou(box, b)) for track, b in neighbors]
    overlap = max((v for _, v in overlaps), default=0.0)
    return {
        "bbox_height": h,
        "bbox_width": w,
        "max_neighbor_iou": overlap,
        "overlap_track_ids": [t for t, v in overlaps if v > POLICY["overlap_iou"]],
        "suspected_double": overlap > POLICY["overlap_iou"],
        "torso_unoccluded_ratio": max(0.0, 1 - rectangle_union_area(intersections) / area),
        "frame_border_truncated": (
            x1 <= 1 or y1 <= 1 or x2 >= frame_shape[1] - 1 or y2 >= frame_shape[0] - 1
        ),
    }


def measure_crop(rgb, box, frame_shape, neighbors, number, confidence):
    geo = geometry(box, frame_shape, neighbors)
    height, width = rgb.shape[:2]
    torso = _torso(rgb)
    gray = torso.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    sharpness = float(lap.var()) if lap.size else 0.0
    quality = assess_image_quality(rgb)
    roi = prepare_jersey_torso_roi(rgb, bbox_xyxy=box, frame_height=frame_shape[0])
    truncated = bool(
        number is not None
        and _is_border_truncated_single_digit(torso, str(number), float(confidence or 0))
    )
    reasons = []
    if quality == 0:
        reasons.append("quality")
    elif roi is None:
        reasons.append("hud")
    if truncated:
        reasons.append("digit_border")
    base_pass = not reasons
    if (
        height < POLICY["min_crop_height"]
        or width < POLICY["min_crop_width"]
        or min(torso.shape[:2]) < POLICY["min_torso_side"]
    ):
        reasons.append("small_crop_or_torso")
    if geo["frame_border_truncated"]:
        reasons.append("frame_border")
    if geo["suspected_double"]:
        reasons.append("overlap")
    return {
        **geo,
        "crop_available": True,
        "crop_height": height,
        "crop_width": width,
        "height_width_ratio": height / width,
        "sharpness_laplacian": sharpness,
        "quality": quality,
        "torso_roi_area_ratio": torso.shape[0] * torso.shape[1] / (height * width),
        "digit_border_truncated": truncated,
        "base_gate_pass": base_pass,
        "gate_pass": not reasons,
        "gate_reasons": reasons,
    }


def reference_number(rows):
    counts = Counter(r["number"] for r in rows if r.get("number") is not None)
    ordered = sorted(counts, key=lambda n: (-counts[n], n))
    return (
        ordered[0] if ordered else None,
        len(ordered) > 1 and counts[ordered[0]] == counts[ordered[1]],
    )


def temporal_switches(rows):
    """Find a supported, persistent two-regime timeline; no interleaved alternation."""
    good = sorted(
        (r for r in rows if r.get("number") is not None and r.get("gate_pass") is True),
        key=lambda r: r["frame_idx"],
    )
    minimum = POLICY["switch_min_support_per_side"]
    if len(good) < minimum * 2:
        return []
    right = Counter(r["number"] for r in good)
    left = Counter()
    candidates = []
    for i, row in enumerate(good[:-1], 1):
        n = row["number"]
        left[n] += 1
        right[n] -= 1
        ln, lc = left.most_common(1)[0]
        rn, rc = right.most_common(1)[0]
        if (
            ln == rn
            or suffix_ambiguous(ln, rn)
            or min(lc, rc) < minimum
            or min(lc / i, rc / (len(good) - i)) < POLICY["switch_min_side_purity"]
        ):
            continue
        a = [r["frame_idx"] for r in good[:i] if r["number"] == ln]
        b = [r["frame_idx"] for r in good[i:] if r["number"] == rn]
        if min(a[-1] - a[0], b[-1] - b[0]) < POLICY["switch_min_span_frames"]:
            continue
        candidates.append(
            {
                "left_number": ln,
                "right_number": rn,
                "left_frame": row["frame_idx"],
                "right_frame": good[i]["frame_idx"],
                "left_support": lc,
                "right_support": rc,
                "left_purity": lc / i,
                "right_purity": rc / (len(good) - i),
                "correct_proxy": lc + rc,
                "method": "two_pure_regimes",
            }
        )
    if not candidates:
        # A real switch may coexist with substantial later OCR confusion. Look
        # for repeated number ranges that never interleave, and require each
        # number to remain its side's mode. This proposes an interval for split.py,
        # never a confirmed switch or an accepted cut.
        groups = defaultdict(list)
        for row in good:
            groups[row["number"]].append(row["frame_idx"])
        stable = {
            n: fs
            for n, fs in groups.items()
            if len(fs) >= minimum and fs[-1] - fs[0] >= POLICY["switch_min_span_frames"]
        }
        for ln, a in stable.items():
            for rn, b in stable.items():
                if ln == rn or suffix_ambiguous(ln, rn) or a[-1] >= b[0]:
                    continue
                left = Counter(r["number"] for r in good if r["frame_idx"] <= a[-1])
                right = Counter(r["number"] for r in good if r["frame_idx"] >= b[0])
                if left[ln] != max(left.values()) or right[rn] != max(right.values()):
                    continue
                candidates.append(
                    {
                        "left_number": ln,
                        "right_number": rn,
                        "left_frame": a[-1],
                        "right_frame": b[0],
                        "left_support": len(a),
                        "right_support": len(b),
                        "left_purity": left[ln] / sum(left.values()),
                        "right_purity": right[rn] / sum(right.values()),
                        "correct_proxy": len(a) + len(b),
                        "method": "separated_repeated_number_ranges",
                    }
                )
    if not candidates:
        return []
    best = max(
        candidates,
        key=lambda x: (
            x["correct_proxy"],
            min(x["left_purity"], x["right_purity"]),
            -x["left_frame"],
        ),
    )
    return [best]


def suffix_ambiguous(a, b):
    left, right = sorted((str(a), str(b)), key=len)
    return len(left) < len(right) and right.endswith(left)


def classify_entity(rows):
    reference, _ = reference_number(rows)
    switches = temporal_switches(rows)
    for row in rows:
        n = row.get("number")
        if n is None:
            kind = "no_stored_read"
        elif n == reference:
            kind = "reference"
        elif not row.get("crop_available"):
            kind = "unresolved"
        elif row.get("neighbor_number_match"):
            kind = "neighbor_digit"
        elif (
            any(
                (n == s["left_number"] and row["frame_idx"] <= s["left_frame"])
                or (n == s["right_number"] and row["frame_idx"] >= s["right_frame"])
                for s in switches
            )
            and row.get("gate_pass") is True
        ):
            kind = "suspected_switch"
        elif row.get("gate_pass") is False:
            kind = "unreadable"
        else:
            kind = "digit_confusion"
        row["noise_class"] = kind
    return switches


def summarize_entity(dataset, entity_id, rows):
    rows = sorted(rows, key=lambda r: r["frame_idx"])
    reference, tied = reference_number(rows)
    numbers = {}
    for n in sorted({r["number"] for r in rows if r.get("number") is not None}):
        selected = [r for r in rows if r.get("number") == n]
        numbers[str(n)] = {
            "frames": len(selected),
            "max_confidence": max((r.get("number_confidence") or 0) for r in selected),
            "first_frame": selected[0]["frame_idx"],
            "last_frame": selected[-1]["frame_idx"],
            "after": sum(r.get("gate_pass") is True for r in selected),
            "unknown_gate": sum(r.get("gate_pass") is None for r in selected),
        }
    reads = [r for r in rows if r.get("number") is not None]
    noise = [r for r in reads if r["number"] != reference]

    def count_after(field, upper):
        return len(
            {r["number"] for r in reads if r.get(field) is True or (upper and r.get(field) is None)}
        )

    classes = {k: sum(r.get("noise_class") == k for r in noise) for k in CLASSES}
    return {
        "dataset": dataset,
        "entity_id": entity_id,
        "observations": len(rows),
        "audited_frames": sum(bool(r.get("source_ids")) for r in rows),
        "missing_coordinate_frames": sum(
            r.get("physical_observation_status") == "missing_in_raw_and_db" for r in rows
        ),
        "ocr_read_frames": len(reads),
        "reference_number": reference,
        "reference_tied": tied,
        "number_count_before": len(numbers),
        "number_count_after": count_after("gate_pass", True),
        "number_count_after_lower": count_after("gate_pass", False),
        "number_count_base_after": count_after("base_gate_pass", True),
        "noise_proxy_frames": len(noise),
        "noise_proxy_removed": sum(r.get("gate_pass") is False for r in noise),
        "noise_proxy_base_removed": sum(r.get("base_gate_pass") is False for r in noise),
        "reference_frames_removed": sum(
            r.get("gate_pass") is False for r in reads if r["number"] == reference
        ),
        "gate_unknown_reads": sum(r.get("gate_pass") is None for r in reads),
        "numbers": numbers,
        "classes": classes,
        "suspected_switches": temporal_switches(rows),
    }


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (dict, list, tuple))
                    else v
                    for k, v in row.items()
                }
            )


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def dataset_specs(args):
    selection = read_json(args.gsw_root / "selection.json")
    gsw_video_root = args.gsw_video_root or Path(selection["source"])
    return [
        {
            "name": "LAL_MIN",
            "db": args.lal_root / "machine-evidence.sqlite3",
            "evidence_root": args.lal_root,
            "raw_root": args.lal_track_root,
            "clips": [p.stem.removeprefix("input-") for p in args.lal_root.glob("input-*.json")],
            "crop_root": args.lal_root / "crops",
            "video_root": args.lal_video_root,
            "selection": None,
        },
        {
            "name": "GSW_HOU",
            "db": args.gsw_root / "returned/checkpoints/machine-evidence.sqlite3",
            "evidence_root": args.gsw_root / "returned/remote/evidence",
            "raw_root": args.gsw_root / "raw-track",
            "crop_root": args.gsw_root / "raw-track",
            "video_root": gsw_video_root,
            "selection": selection,
            "clips": [x["clip_id"] for x in selection["clips"]],
        },
    ]


def video_spec(spec, clip):
    if spec["selection"] is not None:
        item = next(x for x in spec["selection"]["clips"] if x["clip_id"] == clip)
        return spec["video_root"] / item["name"], item["sha256"]
    manifest = read_json(spec["evidence_root"] / f"input-{clip}.json")
    item = next(x for x in manifest["inputs"] if x["path"] == f"video/{clip}.mp4")
    return spec["video_root"] / f"{clip}.mp4", item["sha256"]


def make_sheet(out, sid, rows, images):
    """Small visual appendix: evenly spread actual read frames, no new OCR."""
    reads = [r for r in rows if r.get("number") is not None]
    indices = np.linspace(0, len(reads) - 1, min(32, len(reads)), dtype=int) if reads else []
    selected = [reads[i] for i in indices]
    if not selected:
        return
    sheet = Image.new("RGB", (8 * 170, math.ceil(len(selected) / 8) * 230), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(selected):
        x, y = (i % 8) * 170, (i // 8) * 230
        rgb = images.get((sid, row["frame_idx"]))
        if rgb is not None:
            thumb = Image.fromarray(rgb)
            thumb.thumbnail((164, 180))
            sheet.paste(thumb, (x + (170 - thumb.width) // 2, y))
        draw.text((x + 3, y + 182), f"F{row['frame_idx']} OCR={row['number']}", fill="black")
        draw.text(
            (x + 3, y + 197),
            f"p={row['number_confidence']:.3f} gate={row['gate_pass']}",
            fill="black",
        )
        draw.text((x + 3, y + 212), row.get("noise_class", ""), fill="black")
    sheet.save(out / f"appendix-{sid}.jpg")


def audit_dataset(spec, out, provenance):
    db = spec["db"]
    provenance[str(db.resolve())] = digest(db)
    evidence, audits = load_audits(db)
    observations = load_observations(db, spec["raw_root"], spec["clips"])
    segment_votes = []
    with readonly_db(db) as conn:
        for sid, raw in conn.execute("SELECT segment_id,feature_json FROM dual_stream_segments"):
            jersey = json.loads(raw).get("jersey")
            if jersey:
                segment_votes.append({"dataset": spec["name"], "segment_id": sid, **jersey})
    by_clip_frame = defaultdict(lambda: defaultdict(list))
    for (clip, track, f), obs in observations.items():
        by_clip_frame[clip][f].append((track, obs["bbox_xyxy"]))
    all_rows, images = {}, {}
    # Keep only the frames required by the three contact sheets in memory.
    sheet_keys = set()
    for sid in CASES if spec["name"] == "LAL_MIN" else ():
        items = [k for k in audits[sid]["keys"] if evidence[k]["number"] is not None]
        if items:
            sheet_keys.update(
                (sid, items[i][2])
                for i in np.linspace(0, len(items) - 1, min(32, len(items)), dtype=int)
            )
    for clip, frames in sorted(by_clip_frame.items(), key=lambda x: int(x[0])):
        video, expected_hash = video_spec(spec, clip)
        capture = None
        if video.exists():
            actual = digest(video)
            if actual != expected_hash:
                raise ValueError(f"Video hash mismatch: {video}")
            provenance[str(video.resolve())] = actual
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise ValueError(f"Cannot decode {video}")
            shape = (
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            )
        else:
            meta_path = spec["raw_root"] / clip / "video_meta.json" if spec["raw_root"] else None
            meta = read_json(meta_path) if meta_path else {}
            shape = (meta.get("height", 1080), meta.get("width", 1920))
        try:
            for f in range(max(frames) + 1):
                bgr = None
                if capture is not None:
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError(f"Premature video end: {video}, frame {f}")
                for track, box in frames.get(f, []):
                    key = (clip, track, f)
                    ev = evidence.get(key, {})
                    neighbors = [(t, b) for t, b in frames[f] if t != track]
                    row = {
                        "dataset": spec["name"],
                        "clip_id": clip,
                        "track_id": track,
                        "frame_idx": f,
                        "bbox_xyxy": box,
                        "physical_observation_status": "available",
                        "source_ids": ev.get("source_ids", []),
                        "number": ev.get("number"),
                        "number_confidence": ev.get("number_confidence"),
                        "votes": ev.get("votes"),
                        "vote_evidence_status": "stored"
                        if ev.get("votes") is not None
                        else "not_persisted",
                        "stored_number_conflict": ev.get("stored_number_conflict"),
                        "stored_reasons": ev.get("stored_reasons", []),
                        "team_posterior": ev.get("team_posterior"),
                    }
                    rgb = None
                    if bgr is not None:
                        x1, y1 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
                        x2, y2 = min(shape[1], math.ceil(box[2])), min(shape[0], math.ceil(box[3]))
                        if x2 > x1 and y2 > y1:
                            rgb = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                            row["crop_source"] = "sha256_verified_video"
                    if rgb is None:
                        crop = spec["crop_root"] / clip / "samples" / f"T{track:05d}-F{f:06d}.png"
                        if crop.exists():
                            with Image.open(crop) as im:
                                rgb = np.array(im.convert("RGB"))
                            provenance[str(crop.resolve())] = digest(crop)
                            row["crop_source"] = "returned_sample"
                    if rgb is not None:
                        row.update(
                            measure_crop(
                                rgb, box, shape, neighbors, row["number"], row["number_confidence"]
                            )
                        )
                        for sid in row["source_ids"]:
                            if (sid, f) in sheet_keys:
                                images[(sid, f)] = rgb.copy()
                    else:
                        row.update(geometry(box, shape, neighbors))
                        row.update(
                            crop_available=False,
                            base_gate_pass=None,
                            gate_pass=None,
                            gate_reasons=["missing_pixels"],
                            crop_source="missing",
                        )
                    row["neighbor_number_match"] = bool(
                        row["number"] is not None
                        and any(
                            evidence.get((clip, t, f), {}).get("number") == row["number"]
                            for t in row["overlap_track_ids"]
                        )
                    )
                    all_rows[key] = row
        finally:
            if capture is not None:
                capture.release()
        print(
            f"{spec['name']} clip {clip}: {sum(len(v) for v in frames.values())} frames", flush=True
        )
    # Historical stitching can leave a source ID whose later frames belong to
    # another raw track. Keep audit rows unknown; never guess the other ID.
    for clip, track, f in sorted(set(evidence) - set(observations)):
        ev = evidence[(clip, track, f)]
        all_rows[(clip, track, f)] = {
            "dataset": spec["name"],
            "clip_id": clip,
            "track_id": track,
            "frame_idx": f,
            **ev,
            "bbox_xyxy": None,
            "physical_observation_status": "missing_in_raw_and_db",
            "crop_available": False,
            "crop_source": "missing",
            "gate_pass": None,
            "base_gate_pass": None,
            "gate_reasons": ["missing_coordinates"],
            "suspected_double": None,
            "neighbor_number_match": False,
            "vote_evidence_status": "stored" if ev.get("votes") is not None else "not_persisted",
        }
    tracks = defaultdict(list)
    for (clip, track, _), row in all_rows.items():
        tracks[f"{clip}_T{track}"].append(row)
    track_summaries = []
    for tid, rows in sorted(tracks.items()):
        classify_entity(rows)
        track_summaries.append(summarize_entity(spec["name"], tid, rows))
    write_csv(out / f"frames-{spec['name']}.csv", all_rows.values())
    source_summaries = []
    for sid, audit in audits.items():
        rows = [dict(all_rows[k]) for k in audit["keys"]]
        classify_entity(rows)
        result = summarize_entity(spec["name"], sid, rows)
        result["audit"] = {k: v for k, v in audit.items() if k != "keys"}
        source_summaries.append(result)
        if spec["name"] == "LAL_MIN" and sid in CASES:
            write_csv(out / f"appendix-{sid}.csv", rows)
            make_sheet(out, sid, rows, images)
    return track_summaries, source_summaries, segment_votes


def totals(summaries):
    sums = {
        k: sum(s[k] for s in summaries)
        for k in (
            "observations",
            "audited_frames",
            "missing_coordinate_frames",
            "ocr_read_frames",
            "number_count_before",
            "number_count_after",
            "number_count_after_lower",
            "number_count_base_after",
            "noise_proxy_frames",
            "noise_proxy_removed",
            "noise_proxy_base_removed",
            "reference_frames_removed",
            "gate_unknown_reads",
        )
    }
    sums["entities"] = len(summaries)
    sums["entities_with_ocr"] = sum(s["ocr_read_frames"] > 0 for s in summaries)
    sums["classes"] = {k: sum(s["classes"][k] for s in summaries) for k in CLASSES}
    sums["noise_removal_fraction"] = (
        sums["noise_proxy_removed"] / sums["noise_proxy_frames"]
        if sums["noise_proxy_frames"]
        else None
    )
    sums["base_noise_removal_fraction"] = (
        sums["noise_proxy_base_removed"] / sums["noise_proxy_frames"]
        if sums["noise_proxy_frames"]
        else None
    )
    ref = sums["ocr_read_frames"] - sums["noise_proxy_frames"]
    sums["reference_loss_fraction"] = sums["reference_frames_removed"] / ref if ref else None
    sums["noise_removal_excluding_switch_suspects"] = (
        sums["noise_proxy_removed"]
        / (sums["noise_proxy_frames"] - sums["classes"]["suspected_switch"])
        if sums["noise_proxy_frames"] > sums["classes"]["suspected_switch"]
        else None
    )
    sums["excess_number_count_before"] = sum(
        max(0, s["number_count_before"] - 1) for s in summaries
    )
    sums["excess_number_count_after"] = sum(max(0, s["number_count_after"] - 1) for s in summaries)
    sums["suspected_switch_entities"] = [
        f"{s['dataset']}:{s['entity_id']}" for s in summaries if s["suspected_switches"]
    ]
    return sums


def render_report(out, tracks, sources, provenance):
    overall = totals(tracks)
    source_total = totals(sources)
    groups = {
        name: totals([s for s in tracks if s["dataset"] == name])
        for name in sorted({s["dataset"] for s in tracks})
    }
    report = {
        "policy": POLICY,
        "raw_track_totals": overall,
        "source_segment_totals": source_total,
        "datasets": groups,
        "provenance": provenance,
    }
    write_json(out / "summary.json", report)
    lines = [
        "# OCR 可读性只读审计（2026-12-03）",
        "",
        "只读已存 OCR；CPU 像素守卫模拟，无模型重推、无人工标签。",
        "逐帧 number 是旧一致性审计筛过的强读数，number=null 不等于模型未读数字；"
        "低置信原始解码与逐帧 votes 未持久化，不能恢复或伪造。"
        "segment-votes.csv 另列段级累计权重票，不能当逐帧票数。",
        "",
        "## 汇总（同一 dataset/clip/track 去重；号码总数为轨迹-号码对数）",
        "",
        "| 数据 | 原始轨迹 | 有号码轨迹 | 审计帧 | 强读数帧 | 号码数 N→M | 噪声代理剔除 | 参照号读数损失 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in [*groups.items(), ("合计", overall)]:
        frac = s["noise_removal_fraction"] or 0
        lines.append(
            f"| {name} | {s['entities']} | {s['entities_with_ocr']} | "
            f"{s['audited_frames']} | {s['ocr_read_frames']} | "
            f"{s['number_count_before']}→{s['number_count_after']} | "
            f"{s['noise_proxy_removed']}/{s['noise_proxy_frames']} ({frac:.1%}) | "
            f"{s['reference_loss_fraction'] or 0:.1%} |"
        )
    lines += [
        "",
        "## 噪声分解",
        "",
        "分母固定为每条原始轨迹的非众数强读数帧；众数只作参照，平票取较小号码。"
        "以下均为机器证据支持的嫌疑类别，不是已标注真错率。分类优先级：邻轨同号、"
        "稳定双时段、门控失败、余项混淆；缺像素单列。",
        "",
        "| 类别 | 帧数 | 占非众数读数 |",
        "|---|---:|---:|",
    ]
    denom = overall["noise_proxy_frames"]
    for kind, count in overall["classes"].items():
        lines.append(f"| {CLASS_NAMES[kind]} | {count} | {count / denom if denom else 0:.1%} |")
    lines += [
        "",
        "## 门控模拟与 70% 结论",
        "",
        f"现有质量/HUD/边缘守卫：号码对 {overall['number_count_before']}→"
        f"{overall['number_count_base_after']}；非众数剔除 "
        f"{overall['base_noise_removal_fraction'] or 0:.1%}。",
        "",
        f"扩展可读性门（预先声明、未经校准的尺寸/双人重叠/触边几何）：号码对 "
        f"{overall['number_count_before']}→{overall['number_count_after']}；"
        f"非众数剔除 {overall['noise_removal_fraction'] or 0:.1%}；"
        f"参照号帧也损失 {overall['reference_loss_fraction'] or 0:.1%}。"
        f"多余号码对（每轨第一个以外）{overall['excess_number_count_before']}→"
        f"{overall['excess_number_count_after']}。",
        "",
        f"若从分母排除疑似真实换人的非众数读数，扩展门控剔除比例为 "
        f"{overall['noise_removal_excluding_switch_suspects'] or 0:.1%}；"
        "这也是条件代理，不能升级为有真值的噪声召回率。",
        "",
        "空轨不算解决混号；缺像素保留在保守 M，另报仅已知通过的 M 下界。"
        "被拒帧读数不会重新 OCR，因此这是已存读数的删票模拟。",
        "",
        (
            "按本审计非众数代理，扩展门控达到 70%；但无真值且有参照号损失，不能据此宣称真实噪声已解决。"
            if (overall["noise_removal_fraction"] or 0) >= 0.70
            else "结论：第一层门控未达到 ≥70% 的非众数噪声代理剔除；更不能证明解决 ≥70% 真实噪声。"
        ),
        "",
        "## 三条病灶轨迹（源段口径）",
        "",
        "| 源段 | 每号帧数/最高置信 | 原数→现有门→扩展门 | 非众数剔除 | 时序嫌疑 |",
        "|---|---|---:|---:|---|",
    ]
    for sid in CASES:
        s = next(x for x in sources if x["dataset"] == "LAL_MIN" and x["entity_id"] == sid)
        numbers = "; ".join(
            f"{n}:{v['frames']}/{v['max_confidence']:.4f}" for n, v in s["numbers"].items()
        )
        lines.append(
            f"| {sid} | {numbers} | {s['number_count_before']}→"
            f"{s['number_count_base_after']}→{s['number_count_after']} | "
            f"{s['noise_proxy_removed']}/{s['noise_proxy_frames']} | "
            f"{json.dumps(s['suspected_switches'], ensure_ascii=False)} |"
        )
    lines += [
        "",
        "逐帧 CSV 包含所有观测帧（含无号码帧）、守卫、拒绝原因和审计源 ID；"
        "同名 JPG 是号码读数帧的均匀抽样，供肉眼复核，不反馈算法。",
        "",
        "## 疑似真实换人：交给 split.py 号码时序",
        "",
        "要求门后两侧各≥3 读数、各跨度≥8帧、号码不同；先找纯度各≥90%的双时段，"
        "否则找互不交叠的重复号码时间范围，要求各为相应时间侧的众数。"
        "后缀截断对（如17/7）不单独作为换人证据。混淆读数可能与真实换人共存，"
        "这种宽区间须交 split.py 验证来源；仅报告嫌疑，不生成切点、不改一致性门。",
    ]
    for s in sources:
        if s["suspected_switches"]:
            lines.append(
                f"- {s['dataset']}:{s['entity_id']} "
                f"{json.dumps(s['suspected_switches'], ensure_ascii=False)}"
            )
    lines += [
        "",
        "## 证据边界与复现",
        "",
        "GSW raw-track 的未摄入片段也列入轨迹表；无审计/无 OCR 是未覆盖，不能当干净样本。"
        "当前 GSW 回传仅含部分摄入结果，不能代表完整十片段图库。",
        "",
        f"历史源段 ID 与原始/落库轨迹未能对齐的审计帧有 "
        f"{overall['missing_coordinate_frames']} 帧，保留为 missing_coordinates；"
        f"有号码但无法检查像素的读数 {overall['gate_unknown_reads']} 帧，不算门控剔除。",
        "",
        "躯干面积比是既有 _torso 矩形占 crop 的比例（近常数约32.2%），不是可读号码概率。"
        "torso_unoccluded_ratio 只度量别的检测框占用；重叠并不证明框内有两个人。"
        "邻轨同号也可能是相关 OCR 错误，须视为邻人数字嫌疑。",
        "",
        "数字混淆是剩余解释，清晰度守卫通过仍可能侧身/无号/遮挡，不能把通过当可读真值。"
        "无独立真值时无法精确区分数字混淆与可读性失败，≥70% 只可做代理检验。",
        "",
        "精确命令与输入 SHA-256 见 handoff.txt / input-sha256.json；"
        "汇总明细见 tracks.csv、source-segments.csv、segment-votes.csv。",
        "",
    ]
    with (out / "report.md").open("x") as stream:
        stream.write("\n".join(lines))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lal-root", type=Path, default=LAL)
    parser.add_argument("--lal-track-root", type=Path, default=REPO.parent / "data_lal_min/track")
    parser.add_argument("--lal-video-root", type=Path, default=REPO.parent / "test/video")
    parser.add_argument("--gsw-root", type=Path, default=GSW)
    parser.add_argument("--gsw-video-root", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO
        / "var/ocr-readability-20261203"
        / datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ"),
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cv2.setNumThreads(1)
    provenance = {str(Path(__file__).resolve()): digest(__file__)}
    for path in (
        "app/features/jersey_number.py",
        "app/features/role_team.py",
        "app/features/stitch.py",
        "tests/test_ocr_readability_audit.py",
    ):
        provenance[str(REPO / path)] = digest(REPO / path)
    tracks, sources, votes = [], [], []
    for spec in dataset_specs(args):
        manifests = list(spec["evidence_root"].glob("input-*.json"))
        if spec["raw_root"]:
            for clip in spec["clips"]:
                for name in ("tracks.jsonl", "video_meta.json"):
                    path = spec["raw_root"] / clip / name
                    manifest_path = spec["evidence_root"] / f"input-{clip}.json"
                    if manifest_path.exists():
                        expected = next(
                            (
                                x["sha256"]
                                for x in read_json(manifest_path)["inputs"]
                                if x["path"] == f"track/{clip}/{name}"
                            ),
                            None,
                        )
                        if expected is not None and digest(path) != expected:
                            raise ValueError(f"Raw input hash mismatch: {path}")
                    manifests.append(path)
        if spec["selection"]:
            manifests.append(args.gsw_root / "selection.json")
        for path in manifests:
            provenance[str(path.resolve())] = digest(path)
        t, s, v = audit_dataset(spec, args.out, provenance)
        tracks.extend(t)
        sources.extend(s)
        votes.extend(v)
    write_csv(args.out / "tracks.csv", tracks)
    write_csv(args.out / "source-segments.csv", sources)
    write_csv(args.out / "segment-votes.csv", votes)
    changed = [p for p, sha in provenance.items() if digest(p) != sha]
    if changed:
        raise ValueError(f"Inputs changed during audit: {changed}")
    write_json(args.out / "input-sha256.json", provenance)
    write_json(
        args.out / "invocation.json",
        {"argv": sys.argv, "policy": POLICY, "input_hashes_unchanged": True},
    )
    report = render_report(args.out, tracks, sources, provenance)
    with (args.out / "handoff.txt").open("x") as stream:
        stream.write(
            "Read-only CPU OCR readability audit; no model inference or labels.\n"
            "No production/docs changes. No commit. Inputs verified unchanged by SHA-256.\n"
            f"Command: uv run python scripts/audit_ocr_readability.py --out '{args.out}'\n"
            "Verification: uv run pytest tests/test_ocr_readability_audit.py; uv run ruff check .\n"
            "Test/check actual results: see validation.txt produced at delivery.\n"
            "Next: validate readability/number localization independently; send stable number "
            "regimes to split.py. Keep consistency gate report-only.\n"
        )
    print(
        json.dumps(
            {"output": str(args.out), "totals": report["raw_track_totals"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
