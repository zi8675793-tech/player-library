"""Dump every change-point candidate along one track with full trigger evidence.

Read-only diagnostic for the track/crop fault-chain ledger. ``detect_track_change_points``
only returns the change points it accepted; this tool re-runs the same scoring on a
requested frame set and records, for every adjacent sample pair, all trigger inputs plus
the exact condition that failed. It never writes gallery state and never reads labels.

Usage:
    python scripts/shadow_change_points.py \
        --tracks <clip>/tracks.jsonl --video <clip>.mp4 --meta <clip>/video_meta.json \
        --track-id 3 --frames 461:530:3,612:630:6 --out shadow.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.features.appearance import AppearanceExtractor
from app.features.jersey_number import assess_image_quality
from app.features.split import (
    _APPEARANCE_COMPACT,
    _APPEARANCE_CROSS,
    _APPEARANCE_MARGIN,
    _APPEARANCE_STEP,
    _OCR_STRONG_CONFIDENCE,
    _OCR_SUPPORT,
    _OCR_WINDOW,
    _SAT_LOC_SHIFT,
    _SAT_WIN_SHIFT,
    _digits_compatible,
    _dominant_number,
    _extract_torso_hsv_metrics,
    _sustained_regime,
)


def _failed(checks: dict[str, bool]) -> list[str]:
    return [name for name, ok in checks.items() if not ok]


def evaluate_candidate(
    records: list[dict[str, Any]],
    i: int,
    *,
    track_start: int,
    track_end: int,
    eff_subsegment: int,
    obs_left: int | None,
    obs_right: int | None,
) -> dict[str, Any]:
    """Score one adjacent crop pair exactly as the splitter's candidate loop does.

    ``records`` are frame-ordered dicts with keys frame/emb/sat/hist/quality/number/confidence.
    Returns every intermediate metric, each trigger's verdict with the failed conditions, and
    the gate decision that can suppress triggers 1-3.
    """
    rec, nxt = records[i], records[i + 1]
    f1, f2 = rec["frame"], nxt["frame"]

    d_step = 1.0 - float(rec["emb"] @ nxt["emb"])
    d_sat = abs(rec["sat"] - nxt["sat"])
    h1, h2 = rec["hist"], nxt["hist"]
    chi2 = float(0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + 1e-6)))

    l_embs = [r["emb"] for r in records[max(0, i - 2) : i + 1]]
    r_embs = [r["emb"] for r in records[i + 1 : min(len(records), i + 4)]]
    d_cross = float(np.mean([1.0 - float(a @ b) for a in l_embs for b in r_embs]))
    d_in_l = (
        float(
            np.mean(
                [
                    1.0 - float(l_embs[a] @ l_embs[b])
                    for a in range(len(l_embs))
                    for b in range(a + 1, len(l_embs))
                ]
            )
        )
        if len(l_embs) > 1
        else 0.0
    )
    d_in_r = (
        float(
            np.mean(
                [
                    1.0 - float(r_embs[a] @ r_embs[b])
                    for a in range(len(r_embs))
                    for b in range(a + 1, len(r_embs))
                ]
            )
        )
        if len(r_embs) > 1
        else 0.0
    )
    margin = d_cross - max(d_in_l, d_in_r)

    l_sats = [r["sat"] for r in records[: i + 1]]
    r_sats = [r["sat"] for r in records[i + 1 :]]
    d_sat_win = abs(float(np.mean(l_sats)) - float(np.mean(r_sats)))

    loc_l = [r["sat"] for r in records[max(0, i - 1) : i + 1]]
    loc_r = [r["sat"] for r in records[i + 1 : min(len(records), i + 3)]]
    d_sat_loc = abs(float(np.mean(loc_l)) - float(np.mean(loc_r)))

    anchor_l, anchor_r = float(np.mean(loc_l)), float(np.mean(loc_r))
    left_regime = _sustained_regime(
        list(reversed(records[: i + 1])), anchor_l, anchor_r, eff_subsegment
    )
    right_regime = _sustained_regime(records[i + 1 :], anchor_r, anchor_l, eff_subsegment)

    ocr_votes = [(r["frame"], r["number"], r["confidence"]) for r in records]
    all_ocr = [
        (r["frame"], r["number"])
        for r in records
        if r["number"] is not None and r["confidence"] >= _OCR_STRONG_CONFIDENCE
    ]
    left_all = [num for f, num in all_ocr if f <= f1]
    right_all = [num for f, num in all_ocr if f >= f2]
    c_l, c_r = Counter(left_all), Counter(right_all)

    same_confirmed_ocr = False
    if c_l and c_r:
        tl = c_l.most_common(1)[0][0]
        tr = c_r.most_common(1)[0][0]
        if len(c_l) == 1 and len(c_r) == 1 and tl == tr and c_l[tl] >= 2 and c_r[tr] >= 2:
            same_confirmed_ocr = True
    gate_open = (not same_confirmed_ocr) or (d_sat_win >= 65.0 and d_cross >= 0.55)

    global_sat = {
        "d_sat_win": _SAT_WIN_SHIFT <= d_sat_win,
        "d_cross": 0.35 <= d_cross,
        "margin": 0.15 <= margin,
        "d_step": 0.25 <= d_step,
        "left_regime": left_regime,
        "right_regime": right_regime,
    }
    local_sat = {
        "d_sat_loc": _SAT_LOC_SHIFT <= d_sat_loc,
        "d_cross": 0.30 <= d_cross,
        "d_step": 0.24 <= d_step,
        "left_regime": left_regime,
        "right_regime": right_regime,
    }
    appearance = {
        "d_cross": _APPEARANCE_CROSS <= d_cross,
        "margin": _APPEARANCE_MARGIN <= margin,
        "d_step": _APPEARANCE_STEP <= d_step,
        "compact": max(d_in_l, d_in_r) <= _APPEARANCE_COMPACT,
    }

    left_window = ocr_votes[max(0, i - _OCR_WINDOW + 1) : i + 1]
    right_window = ocr_votes[i + 1 : i + 1 + _OCR_WINDOW]
    ln, lc = _dominant_number(left_window)
    rn, rc = _dominant_number(right_window)
    ocr_trigger: dict[str, Any] = {"dominant_left": ln, "dominant_right": rn}
    ocr_fired = False
    if ln is not None and rn is not None and not _digits_compatible(ln, rn):
        left_frames = [
            f for f, num, conf in ocr_votes[: i + 1] if num == ln and conf >= _OCR_STRONG_CONFIDENCE
        ]
        right_frames = [
            f for f, num, conf in ocr_votes[i + 1 :] if num == rn and conf >= _OCR_STRONG_CONFIDENCE
        ]
        span_left = max(left_frames) - min(left_frames) if left_frames else 0
        span_right = max(right_frames) - min(right_frames) if right_frames else 0
        glitch_veto = d_sat_loc >= _SAT_LOC_SHIFT and not (left_regime and right_regime)
        checks = {
            "span_left": eff_subsegment <= span_left,
            "span_right": eff_subsegment <= span_right,
            "no_glitch_veto": not glitch_veto,
        }
        ocr_trigger.update(
            {
                "span_left": span_left,
                "span_right": span_right,
                "glitch_veto": glitch_veto,
                "failed": _failed(checks),
            }
        )
        ocr_fired = all(checks.values())
    else:
        ocr_trigger["failed"] = ["dominant_numbers_incompatible"]
    ocr_trigger["fired"] = ocr_fired

    whole_track: dict[str, Any] = {
        "top_left": None,
        "top_right": None,
        "support_left": 0,
        "support_right": 0,
    }
    if c_l and c_r:
        top_l = c_l.most_common(1)[0][0]
        top_r = c_r.most_common(1)[0][0]
        strong_ocr = c_l[top_l] >= _OCR_SUPPORT and c_r[top_r] >= _OCR_SUPPORT
        strong_app = d_cross >= 0.42 and d_step >= 0.30
        exclusive = not _digits_compatible(top_l, top_r) and c_l[top_r] == 0 and c_r[top_l] == 0
        strong_split = (d_cross >= 0.25 and margin >= 0.08) or (
            c_l[top_l] >= 3
            and c_r[top_r] >= 3
            and d_step >= 0.22
            and d_cross >= 0.22
            and margin >= 0.06
        )
        whole_track.update(
            {
                "top_left": top_l,
                "top_right": top_r,
                "support_left": c_l[top_l],
                "support_right": c_r[top_r],
                "counts_left": dict(c_l),
                "counts_right": dict(c_r),
                "strong_ocr": strong_ocr,
                "strong_appearance": strong_app,
                "exclusive": exclusive,
                "strong_split": strong_split,
                "fired": exclusive and (strong_split or strong_app),
            }
        )
    else:
        whole_track["fired"] = False

    triggers = {
        "global_sat_shift": {
            "fired": gate_open and all(global_sat.values()),
            "checks": global_sat,
            "failed": _failed(global_sat),
        },
        "local_sat_step": {
            "fired": gate_open and all(local_sat.values()),
            "checks": local_sat,
            "failed": _failed(local_sat),
        },
        "appearance_shift": {
            "fired": gate_open and all(appearance.values()),
            "checks": appearance,
            "failed": _failed(appearance),
        },
        "ocr_number_switch": ocr_trigger,
        "ocr_whole_track": whole_track,
    }
    return {
        "left_frame": f1,
        "right_frame": f2,
        "d_step": d_step,
        "d_sat": d_sat,
        "chi2": chi2,
        "d_cross": d_cross,
        "d_in_left": d_in_l,
        "d_in_right": d_in_r,
        "margin": margin,
        "d_sat_win": d_sat_win,
        "d_sat_loc": d_sat_loc,
        "left_regime": left_regime,
        "right_regime": right_regime,
        "same_confirmed_ocr": same_confirmed_ocr,
        "gate_open": gate_open,
        "obs_left": obs_left,
        "obs_right": obs_right,
        "triggers": triggers,
        "gate_skipped": f1 - track_start < eff_subsegment
        or track_end - f2 < eff_subsegment
        or (obs_left is not None and obs_left < 3)
        or (obs_right is not None and obs_right < 3),
    }


def _parse_frames(spec: str) -> list[int]:
    frames: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            bits = [int(b) for b in part.split(":")]
            start, stop = bits[0], bits[1]
            step = bits[2] if len(bits) > 2 else 1
            frames.update(range(start, stop + 1, step))
        else:
            frames.add(int(part))
    return sorted(frames)


def _decode_crops(
    video: Path, rows_by_frame: dict[int, dict], frames: list[int]
) -> dict[int, np.ndarray]:
    crops: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open video {video}")
    wanted = set(frames)
    index = 0
    last = max(wanted)
    try:
        while index <= last:
            if not capture.grab():
                break
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                x1, y1, x2, y2 = rows_by_frame[index]["bbox_xyxy"]
                left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
                right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
                if left < right and top < bottom:
                    crops[index] = frame[top:bottom, left:right].copy()
            index += 1
    finally:
        capture.release()
    return crops


def build_records(
    crops: dict[int, np.ndarray],
    appearance: AppearanceExtractor,
    jersey_extractor: Any,
) -> list[dict[str, Any]]:
    records = []
    for frame in sorted(crops):
        bgr = crops[frame]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        emb = appearance.extract(rgb).vector
        sat, hist = _extract_torso_hsv_metrics(bgr)
        number, confidence = None, 0.0
        if jersey_extractor is not None:
            prediction = jersey_extractor.extract(rgb)
            number, confidence = prediction.number, prediction.confidence
        records.append(
            {
                "frame": frame,
                "emb": np.asarray(emb, dtype=np.float32),
                "sat": sat,
                "hist": hist,
                "quality": assess_image_quality(rgb),
                "number": number,
                "confidence": confidence,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--track-id", type=int, required=True)
    parser.add_argument("--frames", required=True, help="frame spec, e.g. 461:530:3,612:630:6")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--appearance-weights", type=Path, default=Path("models/model.pth.tar-60"))
    parser.add_argument(
        "--ocr-weights", type=Path, default=Path("models/parseq_basketball_digits.pt")
    )
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--min-track-duration", type=int, default=60)
    parser.add_argument("--min-subsegment-duration", type=int, default=20)
    args = parser.parse_args()

    json.loads(args.meta.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in args.tracks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = sorted(
        (r for r in rows if int(r["track_id"]) == args.track_id), key=lambda r: r["frame_idx"]
    )
    if not rows:
        raise SystemExit(f"track {args.track_id} not found in {args.tracks}")
    rows_by_frame = {int(r["frame_idx"]): r for r in rows}
    track_start, track_end = int(rows[0]["frame_idx"]), int(rows[-1]["frame_idx"])
    total_span = track_end - track_start
    eff_subsegment = min(args.min_subsegment_duration, max(15, total_span // 5))

    from app.features.appearance import ViTAppearanceExtractor

    if args.device == "cuda":
        appearance = ViTAppearanceExtractor(
            weights_path=args.appearance_weights, device="cuda", use_fp16=True
        )
    else:
        appearance = AppearanceExtractor(weights_path=args.appearance_weights, device=args.device)
    jersey_extractor = None
    if not args.no_ocr:
        from app.features.jersey_number import PARSeqJerseyExtractor

        jersey_extractor = PARSeqJerseyExtractor(
            weights_path=args.ocr_weights,
            device=args.device,
            use_fp16=(args.device == "cuda"),
        )

    requested = [f for f in _parse_frames(args.frames) if f in rows_by_frame]
    crops = _decode_crops(args.video, rows_by_frame, requested)
    records = build_records(crops, appearance, jersey_extractor)

    candidates = []
    for i in range(len(records) - 1):
        f1, f2 = records[i]["frame"], records[i + 1]["frame"]
        obs_left = sum(1 for r in rows if int(r["frame_idx"]) <= f1)
        obs_right = sum(1 for r in rows if int(r["frame_idx"]) >= f2)
        candidates.append(
            evaluate_candidate(
                records,
                i,
                track_start=track_start,
                track_end=track_end,
                eff_subsegment=eff_subsegment,
                obs_left=obs_left,
                obs_right=obs_right,
            )
        )

    payload = {
        "track_id": args.track_id,
        "track_start": track_start,
        "track_end": track_end,
        "total_span": total_span,
        "eff_subsegment": eff_subsegment,
        "row_count": len(rows),
        "sampled_frames": [r["frame"] for r in records],
        "ocr_votes": [
            {
                "frame": r["frame"],
                "number": r["number"],
                "confidence": r["confidence"],
                "quality": r["quality"],
            }
            for r in records
        ],
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(candidates)} candidates over {len(records)} samples)")


if __name__ == "__main__":
    main()
