#!/usr/bin/env python
"""Offline truthbench: replay saved reads through unchanged production functions.

Only stdlib and production modules are imported. No OCR/model/image input is
opened. split._number_timeline_change_points receives inert placeholder pixels
and a replay extractor returning stored predictions; no production globals are
patched. Its candidates are checked against detect_number_switches(min_support=3).
The split rescue arm is primary; the detector's defaults are a separate arm.
Predictions (including all raw proposals) are frozen before loading visual truth.

Reproduce, without dependency resolution or bytecode/cache writes:
    UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
        scripts/eval_number_timeline_truthbench.py
    UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest \
        -p no:cacheprovider tests/test_number_timeline_truthbench.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import sqlite3
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.features import split  # noqa: E402
from app.features.number_timeline import (  # noqa: E402
    NumberReading,
    _stable_runs,
    _valid_readings,
    detect_number_switches,
)

REPO = Path(__file__).resolve().parents[1]
LAL = REPO / (
    "var/remote-queue-20261202/phase1-d/run-20261202T204051Z-sequential-random5/"
    "safety-return/safety-pull-20261202T214255Z"
)
GSW = REPO / "var/gswhou-pilot/run-20261202T204747Z"
DATABASES = {
    "LAL": LAL / "machine-evidence.sqlite3",
    "GSW": GSW / "returned/checkpoints/machine-evidence.sqlite3",
}
TRACKS = REPO / "var/ocr-readability-20261203/run-20261203T053628Z/tracks.csv"
TRUTH = REPO / "var/ocr-truth-20261203/truth-switches.json"
OUTPUT = REPO / "var/number-truthbench-20261203"
SCOPE = (
    ("LAL", "3_3_0", "number_switch"),
    ("LAL", "30_0_0", "number_switch"),
    ("GSW", "1_4_0", "number_switch"),
    ("GSW", "1_16_289", "role_switch"),
    ("LAL", "3_19_567", "negative_switch"),
    ("LAL", "3_4_0", "control"),
    ("LAL", "43_8_117", "control"),
)
MODES = ("split_rescue", "detector_default")
RULES = (
    "预注册规则：命中=候选过渡闭区间与真值闭区间重叠（含端点，不另加号码一致、"
    "完全包含或侧共识条件）；召回分母=3；误报=负样本/同人对照的任何候选"
    "+号码正样本中与真值不重叠的区间外候选，逐候选计数；决策线 ≥2/3 且 0 误报 → "
    "机制可用，≤1/3 → 进第 2 层（识别器/区域检测）；≥2/3 但有误报仍为机制不可用；"
    "区间宽度必须与命中数并列。宽度=end-start，同时报告闭区间帧数=宽度+1。"
    "主判据固定为 split.py 号码时序 rescue 路径；检测器默认参数单独报告，不合并计数。"
    "role_switch 应由角色分离处理，不计号码召回或号码误报。锚点缺失标 unverifiable，"
    "保留样本且分母仍为3，不把不可验证样本记为已验证命中。"
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def distinct_readings(readings):
    by_frame = {}
    for reading in readings:
        if type(reading.frame) is not int or reading.frame < 0:
            raise ValueError(f"Invalid original frame: {reading.frame}")
        if reading.frame in by_frame and by_frame[reading.frame] != reading:
            raise ValueError(f"Conflicting duplicate frame: {reading.frame}")
        by_frame[reading.frame] = reading
    return [by_frame[f] for f in sorted(by_frame)]


def load_stored_readings(path, segment_id):
    """Read only audit evidence.frames; historical candidates/decisions are ignored."""
    path = Path(path).resolve(strict=True)
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Nonempty WAL beside snapshot: {path}")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute(
            "SELECT payload_json FROM workflow_operations WHERE request_id=?",
            (f"segment-consistency:{segment_id}",),
        ).fetchall()
    finally:
        conn.close()
    if len(rows) != 1:
        raise ValueError(f"Missing audit or ambiguous scope: {segment_id} ({len(rows)} rows)")
    audit = json.loads(rows[0][0])["segment_consistency"]
    if audit["source_segment_id"] != segment_id:
        raise ValueError(f"Audit source mismatch: {segment_id}")
    readings = distinct_readings(
        NumberReading(
            frame=item["frame_idx"],
            number=item.get("number"),
            confidence=float(item.get("number_confidence") or 0.0),
            raw_text=item.get("raw_text"),
            legible=item.get("legible", True),
            digit_confidences=tuple(item.get("digit_confidences") or ()),
            raw_score=item.get("raw_score"),
        )
        for item in audit["evidence"]["frames"]
    )
    if not readings:
        raise ValueError(f"Empty audit: {segment_id}")
    return readings, {
        "database": str(path),
        "request_id": f"segment-consistency:{segment_id}",
        "audit_version": audit.get("version"),
        "frame_basis": "original pipeline frame_idx; no offsets/rescaling",
        "stored_frame_count": len(readings),
        "stored_window": [readings[0].frame, readings[-1].frame],
        "missing_optional_fields": [
            key
            for key in ("raw_text", "legible", "digit_confidences", "raw_score")
            if all(key not in item for item in audit["evidence"]["frames"])
        ],
    }


def load_track_reads(path):
    """Whole-track raw read aggregates only; no classes, gates, proxies or cuts."""
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["entity_id"])
            if key in result:
                raise ValueError(f"Duplicate track aggregate: {key}")
            result[key] = {
                number: {
                    k: values[k] for k in ("frames", "first_frame", "last_frame", "max_confidence")
                }
                for number, values in json.loads(row["numbers"]).items()
            }
    return result


def check_track_scope(dataset, segment_id, readings, tracks):
    clip, track, _ = map(int, segment_id.split("_"))
    key = ({"LAL": "LAL_MIN", "GSW": "GSW_HOU"}[dataset], f"{clip}_T{track}")
    aggregate = tracks[key]
    counts = Counter(r.number for r in readings if r.number is not None)
    for number, count in counts.items():
        raw = aggregate[str(number)]
        support = [r for r in readings if r.number == number]
        if not (
            count <= raw["frames"]
            and raw["first_frame"] <= min(r.frame for r in support)
            and max(r.frame for r in support) <= raw["last_frame"]
            and max(r.confidence for r in support) <= raw["max_confidence"] + 1e-12
        ):
            raise ValueError(f"Track read aggregate contradicts segment audit: {key}:{number}")
    return {
        "dataset": key[0],
        "entity_id": key[1],
        "raw_number_reads": aggregate,
        "scope_check": "segment reads contained in whole-track raw aggregates",
        "usage": "cross-check only; whole-track reads outside segment are not extra votes",
    }


class StoredPredictionReplay:
    """Return saved predictions once; pixels are never inspected or recognized."""

    def __init__(self, readings):
        self.readings = readings
        self.calls = 0

    def extract_batch(self, images, *, batch_size):
        if self.calls or len(images) != len(self.readings) or batch_size != 16:
            raise ValueError("Unexpected production replay batch/order")
        self.calls += 1
        return [
            SimpleNamespace(number=r.number, confidence=r.confidence, raw_text=r.raw_text)
            for r in self.readings
        ]


def infer_track(readings):
    readings = distinct_readings(readings)
    valid = _valid_readings(readings)
    raw = [asdict(s) for s in detect_number_switches(readings)]
    # Match the NumberReading fields actually consumed by the production rescue path.
    replay_reads = [NumberReading(r.frame, r.number, r.confidence, r.raw_text) for r in readings]
    strict = [asdict(s) for s in detect_number_switches(replay_reads, min_support=3)]
    replay = StoredPredictionReplay(readings)
    # Use the production module's existing array dependency; never load real images.
    pixel = split.np.zeros((1, 1, 3), dtype=split.np.uint8)
    points = split._number_timeline_change_points([(r.frame, pixel, 1.0) for r in readings], replay)
    expected = [
        (c["transition_start"], c["transition_end"], c["left_number"], c["right_number"])
        for c in strict
    ]
    actual = [(c.transition_start, c.transition_end, c.left_number, c.right_number) for c in points]
    if actual != expected or replay.calls != 1:
        raise AssertionError("Production split path disagrees with detector replay")
    for candidate, point in zip(strict, points, strict=True):
        if point.ocr_support != min(candidate["left_support"], candidate["right_support"]):
            raise AssertionError("Production split support disagrees with detector replay")
        candidate["split_change_point"] = asdict(point)
    return {
        "audit_frames": [asdict(r) for r in readings],
        "number_counts": dict(sorted(Counter(r.number for r in valid).items())),
        "stable_runs": [
            {
                "number": run[0].number,
                "support": len(run),
                "interval": [run[0].frame, run[-1].frame],
                "span": run[-1].frame - run[0].frame,
                "mean_confidence": sum(r.confidence for r in run) / len(run),
            }
            for run in _stable_runs(_valid_readings(replay_reads), min_support=3)
        ],
        "split_replay_verified": True,
        "detector_default": raw,
        "split_rescue": strict,
    }


def load_visual_truth(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "ocr-visual-switch-truth-v1":
        raise ValueError("Unexpected truth schema")
    expected = {f"{d}:{s}": k for d, s, k in SCOPE if k != "control"}
    result = {}
    for record in payload["switches"]:
        case = f"{record['dataset']}:{record['source_segment']}"
        kind = record["kind"]
        if case in result or expected.get(case) != kind:
            raise ValueError(f"Truth kind/scope violation: {case}")
        negative = kind == "negative_switch"
        left, right = record["last_old_frame"], record["first_new_frame"]
        if negative:
            if left is not None or right is not None:
                raise ValueError("Negative truth cannot acquire a positive interval")
            bracket = None
        else:
            if record["interval_kind"] != "confirmed" or not (
                type(left) is int and type(right) is int and 0 <= left <= right
            ):
                raise ValueError(f"Invalid confirmed truth interval: {case}")
            old = {c["frame"] for c in record["evidence_crops"] if c["side"] == "old"}
            new = {c["frame"] for c in record["evidence_crops"] if c["side"] == "new"}
            if len(old) < 2 or len(new) < 2 or max(old) != left or min(new) != right:
                raise ValueError(f"Need two endpoint-consistent anchors per side: {case}")
            bracket = [left, right]
        anchors = {c["frame"] for c in record["evidence_crops"]}
        if not negative:
            anchors.update((left, right))
        if not anchors or any(type(f) is not int or f < 0 for f in anchors):
            raise ValueError(f"Invalid/missing truth anchor: {case}")
        result[case] = {
            "kind": kind,
            "truth_interval": bracket,
            "truth_pair": [int(record["old_label"]), int(record["new_label"])],
            "truth_confidence": record.get("confidence"),
            "truth_anchors": sorted(anchors),
        }
    if result.keys() != expected.keys():
        raise ValueError("Truth file must retain all five cases")
    for dataset, sid, kind in SCOPE:
        if kind == "control":
            result[f"{dataset}:{sid}"] = {
                "kind": kind,
                "truth_interval": None,
                "truth_pair": None,
                "truth_anchors": [],
            }
    return result


def interval_distance(left, right):
    """Distance between closed intervals; zero includes a shared endpoint."""
    if left[0] > left[1] or right[0] > right[1]:
        raise ValueError("Reversed interval")
    return max(0, left[0] - right[1], right[0] - left[1])


def align_anchors(prediction, truth):
    frames = {r["frame"]: r for r in prediction["audit_frames"]}
    anchors = [
        {
            "frame": frame,
            "status": "verified" if frame in frames else "unverifiable",
            "stored_read": frames.get(frame),
        }
        for frame in truth["truth_anchors"]
    ]
    missing = [a["frame"] for a in anchors if a["status"] == "unverifiable"]
    return {
        "status": "unverifiable" if missing else "verified" if anchors else "not_applicable",
        "missing_anchors": missing,
        "anchors": anchors,
        "assertion": "all truth endpoints/evidence_crops frame indices must exist in audit frames",
    }


def assess_case(prediction, truth, *, mode="split_rescue"):
    alignment = align_anchors(prediction, truth)
    bracket = truth["truth_interval"]
    scored = []
    for candidate in prediction[mode]:
        interval = [candidate["transition_start"], candidate["transition_end"]]
        distance = interval_distance(interval, bracket) if bracket is not None else None
        inside = bracket is not None and bracket[0] <= interval[0] <= interval[1] <= bracket[1]
        fp = truth["kind"] in ("negative_switch", "control") or (
            truth["kind"] == "number_switch" and distance != 0 and alignment["status"] == "verified"
        )
        scored.append(
            {
                **candidate,
                "interval": interval,
                "interval_width_frames": interval[1] - interval[0],
                "closed_interval_frame_count": interval[1] - interval[0] + 1,
                "overlaps_truth": distance == 0 if bracket is not None else None,
                "contained_in_truth": inside if bracket is not None else None,
                "pair_matches_truth": [candidate["left_number"], candidate["right_number"]]
                == truth["truth_pair"]
                if bracket is not None
                else None,
                "position_relation": "inside"
                if inside
                else "overlap"
                if distance == 0
                else "outside"
                if bracket is not None
                else "not_applicable",
                "distance_to_truth_frames": distance,
                "false_positive": fp,
                "scoring_status": alignment["status"],
            }
        )
    hit = None
    if truth["kind"] == "number_switch" and alignment["status"] == "verified":
        hit = any(c["overlaps_truth"] for c in scored)
    distances = [
        c["distance_to_truth_frames"] for c in scored if c["distance_to_truth_frames"] is not None
    ]
    return {
        **truth,
        "frame_alignment": alignment,
        "candidate_count": len(scored),
        "hit": hit,
        "truth_interval_width_frames": bracket[1] - bracket[0] if bracket else None,
        "truth_closed_interval_frame_count": bracket[1] - bracket[0] + 1 if bracket else None,
        "nearest_candidate_distance_frames": min(distances, default=None),
        "false_positive_count": sum(c["false_positive"] for c in scored),
        "candidates": scored,
    }


def summarize(rows):
    if [(r["case"], r["kind"]) for r in rows] != [(f"{d}:{s}", k) for d, s, k in SCOPE]:
        raise ValueError("Summary requires all seven preregistered cases in fixed order")
    positives = [r for r in rows if r["kind"] == "number_switch"]
    hits = sum(r["hit"] is True for r in positives)
    by_kind = {
        kind: sum(r["false_positive_count"] for r in rows if r["kind"] == kind)
        for kind in ("number_switch", "negative_switch", "control")
    }
    fp = sum(by_kind.values())
    return {
        "hits": hits,
        "recall_denominator": 3,
        "recall": hits / 3,
        "interval_widths_frames": {r["case"]: r["truth_interval_width_frames"] for r in positives},
        "unverifiable_number_cases": [
            r["case"] for r in positives if r["frame_alignment"]["status"] == "unverifiable"
        ],
        "false_positive_candidates": fp,
        "false_positive_breakdown": {
            "outside_truth": by_kind["number_switch"],
            "negative": by_kind["negative_switch"],
            "controls": by_kind["control"],
        },
        "false_positive_cases": sum(r["false_positive_count"] > 0 for r in rows),
        "role_candidate_count": sum(
            r["candidate_count"] for r in rows if r["kind"] == "role_switch"
        ),
        "conclusion": "机制可用" if hits >= 2 and fp == 0 else "机制不可用",
        "next_step": "进第 2 层（识别器/区域检测）"
        if hits <= 1
        else "先消除误报再评测"
        if fp
        else "达到本次离线候选机制决策线",
    }


def diagnose(prediction, truth):
    """Descriptive scoring-side evidence only; never tune/re-run candidate thresholds."""
    if truth["kind"] != "number_switch":
        return None
    if align_anchors(prediction, truth)["status"] == "unverifiable":
        return {"category": "窗口不在采样", "evidence": "真值锚点不在对应审计中，不能验证定位"}
    if assess_case(prediction, truth)["hit"]:
        return None
    left, right = truth["truth_interval"]
    old, new = truth["truth_pair"]
    runs = prediction["stable_runs"]
    left_runs = [r for r in runs if r["number"] == old and r["interval"][0] <= left]
    right_runs = [r for r in runs if r["number"] == new and r["interval"][1] >= right]
    lrun = min(left_runs, key=lambda r: abs(r["interval"][1] - left), default=None)
    rrun = min(right_runs, key=lambda r: abs(r["interval"][0] - right), default=None)
    limits = {k: p.default for k, p in inspect.signature(detect_number_switches).parameters.items()}
    if lrun is None or rrun is None:
        return {"category": "无稳定读数", "evidence": "真值一侧未形成生产 support=3 稳定读数"}
    gap = rrun["interval"][0] - lrun["interval"][1]
    intervening = [
        r
        for r in runs
        if lrun["interval"][1] < r["interval"][0] and r["interval"][1] < rrun["interval"][0]
    ]
    if gap > limits["max_boundary_gap_frames"]:
        category = "无稳定读数"
        evidence = (
            f"真值号码的相邻稳定侧为 {lrun['interval']}→{rrun['interval']}，"
            f"边界读数间隔 {gap} > 生产上限 {limits['max_boundary_gap_frames']}；"
            "锚点帧存在，但不足以形成允许间隔内的双侧读数。"
        )
    elif intervening:
        category = "数字混淆"
        evidence = (
            f"真值两侧读数之间插入号码段 {intervening}；"
            "这些是读数段而非已产出的候选，短 span 会阻断相邻候选。"
            "类别为读数层诊断，不能仅凭号码排除邻人污染。"
        )
    else:
        category = "无稳定读数"
        evidence = "锚点存在；双侧读数的 span/置信或生产数字兼容约束未形成可定位候选。"
    return {
        "category": category,
        "evidence": evidence,
        "left_run": lrun,
        "right_run": rrun,
        "boundary_read_gap_frames": gap,
        "intervening_runs": intervening,
    }


def run_benchmark(truth_path=TRUTH, tracks_path=TRACKS, databases=None):
    databases = DATABASES if databases is None else databases
    sources = {
        Path(p).resolve()
        for p in [
            truth_path,
            tracks_path,
            *databases.values(),
            Path(__file__),
            REPO / "app/features/number_timeline.py",
            REPO / "app/features/split.py",
        ]
    }
    hashes = {str(p): sha256(p) for p in sorted(sources)}
    tracks = load_track_reads(tracks_path)
    predictions = {}
    for dataset, sid, _ in SCOPE:
        readings, metadata = load_stored_readings(databases[dataset], sid)
        predictions[f"{dataset}:{sid}"] = {
            **infer_track(readings),
            "source": metadata,
            "track_read_crosscheck": check_track_scope(dataset, sid, readings, tracks),
        }
    prediction_hash = freeze(predictions)
    truth = load_visual_truth(truth_path)
    arms = {}
    for mode in MODES:
        rows = [
            {
                "case": case,
                **assess_case(p, truth[case], mode=mode),
                "diagnosis": diagnose(p, truth[case]),
            }
            for case, p in predictions.items()
        ]
        arms[mode] = {"summary": summarize(rows), "rows": rows}
    if freeze(predictions) != prediction_hash:
        raise AssertionError("Prediction changed during scoring")
    if any(sha256(Path(p)) != digest for p, digest in hashes.items()):
        raise ValueError("Input changed during evaluation")
    return {
        "preregistered_rules": RULES,
        "schema": "number-timeline-truthbench-v3",
        "primary_arm": "split_rescue",
        "input_sha256": hashes,
        "prediction_sha256": prediction_hash,
        "inputs_unchanged": True,
        "timeline_defaults": {
            k: p.default
            for k, p in inspect.signature(detect_number_switches).parameters.items()
            if k not in ("readings", "calibration")
        },
        "interpretation": "Stored audit numbers were already filtered by the historical producer. "
        "Null is not proof of raw OCR abstention. Missing raw_text/legibility/digit scores are "
        "left at production defaults, never fabricated. tracks.csv contributes only raw numbers "
        "aggregates, never classes/after/proxy/suspected_switches or extra frame votes. "
        "This calls the production number candidate path, not the full splitter/arbiter; "
        "candidate false positives are not claims of accepted production splits.",
        "constraints": {
            "ocr_recomputed": False,
            "gpu": False,
            "production_modified": False,
            "commit": False,
            "truth_loaded_after_prediction_freeze": True,
        },
        "predictions": predictions,
        "arms": arms,
    }


def interval_text(interval):
    return f"[{interval[0]}, {interval[1]}]" if interval is not None else "—"


def render_report(result):
    lines = [RULES, "", "# 号码时序离线真值评测", "", result["interpretation"], ""]
    for mode in MODES:
        arm = result["arms"][mode]
        summary = arm["summary"]
        lines += [
            f"## {'主判据：split.py rescue 实际调用' if mode == 'split_rescue' else '独立检查：检测器默认参数'}",
            "",
            f"**命中 {summary['hits']}/3；真值区间宽度（帧）"
            f" {', '.join(str(w) for w in summary['interval_widths_frames'].values())}；"
            f"误报 {summary['false_positive_candidates']} 个候选；{summary['conclusion']}。**",
            "",
            "### 三条 number_switch 命中/距离表",
            "",
            "| 样本 | 真值号码 | 真值闭区间 | 宽度 / 闭区间帧数 | 候选数 | 命中 | 最近距离（帧） | 帧基 |",
            "|---|---|---|---:|---:|---|---|---|",
        ]
        for row in arm["rows"]:
            if row["kind"] == "number_switch":
                distance = row["nearest_candidate_distance_frames"]
                lines.append(
                    f"| {row['case']} | {'→'.join(map(str, row['truth_pair']))} | "
                    f"{interval_text(row['truth_interval'])} | "
                    f"{row['truth_interval_width_frames']} / {row['truth_closed_interval_frame_count']} | "
                    f"{row['candidate_count']} | "
                    f"{'unverifiable' if row['hit'] is None else '是' if row['hit'] else '否'} | "
                    f"{distance if distance is not None else 'N/A（无候选）'} | "
                    f"{row['frame_alignment']['status']} |"
                )
        lines += [
            "",
            "### role、negative 与同人对照",
            "",
            "| 样本 | 类型 | 是否产出候选 | 候选数（negative/control 预期0） | 误报候选数 |",
            "|---|---|---|---:|---:|",
        ]
        for row in arm["rows"]:
            if row["kind"] != "number_switch":
                lines.append(
                    f"| {row['case']} | {row['kind']} | "
                    f"{'是' if row['candidate_count'] else '否'} | {row['candidate_count']} | "
                    f"{row['false_positive_count']} |"
                )
        lines += [
            "",
            "role_switch 应由角色分离处理；此处只报告号码候选是否产出，不计入号码召回和误报。",
            "",
            "### 全部候选（包括区间外多余候选）",
            "",
            "| 样本 | 过渡闭区间 | 宽度 | 两侧号码 | support L/R | span L/R | 均值置信 L/R | score | 位置/距离 | 误报 |",
            "|---|---|---:|---|---|---|---|---:|---|---|",
        ]
        for row in arm["rows"]:
            for c in row["candidates"]:
                relation = {
                    "inside": "区间内",
                    "overlap": "重叠（未完全包含）",
                    "outside": "区间外（多余候选）",
                    "not_applicable": "不适用",
                }[c["position_relation"]]
                lines.append(
                    f"| {row['case']} | {interval_text(c['interval'])} | {c['interval_width_frames']} | "
                    f"{c['left_number']}→{c['right_number']} | {c['left_support']}/{c['right_support']} | "
                    f"{c['left_span']}/{c['right_span']} | "
                    f"{c['left_mean_confidence']:.6f}/{c['right_mean_confidence']:.6f} | "
                    f"{c['score']:.6f} | {relation} / {c['distance_to_truth_frames']} | "
                    f"{'是' if c['false_positive'] else '否'} |"
                )
        lines += [
            "",
            f"误报分项（逐候选）：{summary['false_positive_breakdown']}；"
            f"涉及 {summary['false_positive_cases']} 条样本。",
            "",
        ]
    lines += [
        "## 帧基对齐断言",
        "",
        "真值端点与全部 evidence_crops 锚点逐一查对应源段审计 frames，保留原始帧号；"
        "None 号码仍是存在的审计帧。缺失锚点逐项标 unverifiable，样本不删除。",
        "",
        "| 样本 | 逐帧断言 | 结果 |",
        "|---|---|---|",
    ]
    for row in result["arms"]["split_rescue"]["rows"]:
        alignment = row["frame_alignment"]
        checks = (
            "; ".join(f"F{a['frame']}={a['status']}" for a in alignment["anchors"])
            or "无真值锚点（同人对照）"
        )
        lines.append(f"| {row['case']} | {checks} | {alignment['status']} |")
    lines += ["", "## 失败归因", ""]
    for row in result["arms"]["split_rescue"]["rows"]:
        if row["diagnosis"]:
            lines.append(
                f"- {row['case']}：**{row['diagnosis']['category']}**。{row['diagnosis']['evidence']}"
            )
    rows = result["arms"]["split_rescue"]["rows"]
    if any(r["false_positive_count"] for r in rows):
        lines += [
            "",
            "同人 negative/control 中反复出现的不同号码属于数字混淆型误报；"
            "仅凭现有读数不能确定数字混淆的来源是否为邻人污染，需第2层区域检测验证。",
        ]
    missing = {
        r["case"]: r["frame_alignment"]["missing_anchors"]
        for r in rows
        if r["frame_alignment"]["missing_anchors"]
    }
    lines += [
        "",
        f"缺失锚点：{missing}；这些样本保留为 unverifiable。"
        if missing
        else "本次所有真值锚点均有审计帧，不支持‘窗口不在采样’归因。",
        "",
        "## 来源与复现",
        "",
        "tracks.csv 只使用 numbers 中 frames/first_frame/last_frame/max_confidence，核对整轨读数"
        "对段内读数的覆盖；整轨统计不补入段内候选，尤其 3_19_567、43_8_117 不跨段借票。"
        "逐帧 number/confidence 保留在 results.json；support/span/置信均来自未改动的生产检测器。",
        "",
        f"预测冻结 SHA-256：{result['prediction_sha256']}；输入前后哈希一致："
        f"{result['inputs_unchanged']}。完整输入路径/哈希见 results.json。",
        "",
        "```sh",
        "UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/eval_number_timeline_truthbench.py",
        "UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest -p no:cacheprovider tests/test_number_timeline_truthbench.py",
        "UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-sync ruff check --no-cache .",
        "```",
        "",
    ]
    summary = result["arms"]["split_rescue"]["summary"]
    lines += [
        f"结论：**{summary['conclusion']}**；命中 {summary['hits']}/3，"
        f"误报 {summary['false_positive_candidates']}，{summary['next_step']}。",
        "",
    ]
    return "\n".join(lines)


def write_outputs(result, out):
    out = Path(out)
    payloads = {
        out / "results.json": json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        out / "report.md": render_report(result),
    }
    # Idempotent reruns are allowed; a different historical artifact is never overwritten.
    for path, content in payloads.items():
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to overwrite different evaluation artifact: {path}")
    out.mkdir(parents=True, exist_ok=True)
    for path, content in payloads.items():
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, default=TRUTH)
    parser.add_argument("--tracks", type=Path, default=TRACKS)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run_benchmark(args.truth, args.tracks)
    write_outputs(result, args.out)
    print(json.dumps(result["arms"]["split_rescue"]["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {args.out / 'results.json'} and {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
