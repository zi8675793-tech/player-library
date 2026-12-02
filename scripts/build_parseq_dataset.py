"""Build multi-source clean training/validation manifests for PARSeq jersey OCR.

Sources (zero evaluation-set leakage):
1. Real basketball: GabrieleGiudici/E-BARD-JerseyNumberRecognition (sequence-grouped split,
   cropped with `_torso` proportions for full-body crops, including `NaN` sequences as
   empty hard negatives `""`).
2. Natural-scene digits: SVHN format1 (`train` -> train split, `test` -> val split,
   filtered to 1-2 digit numbers with context expansion around bounding boxes).
3. NBA-style synthetic crops (20k-40k): light solid + dark hollow double-outline uniforms
   with perspective warp, cloth wrinkles, limb occlusion, motion blur, and low-res scaling.
4. Hard negatives (label=""): pure English team wordmarks, referee stripes, blank jersey
   backs, severely blurred crops, and E-BARD `NaN` sequences.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.features.jersey_number import _torso, assess_image_quality
from scripts.synth_jersey_generator import (
    discover_fonts,
    generate_hard_negative_crop,
    generate_positive_crop,
    sample_number_label,
)

FORBIDDEN_EVAL_TOKENS = (
    "annotations.csv",
    "test/target",
    "test/video",
    "test/track",
    "lal-min-gold",
    "okc-den-gold",
    "blind-audit",
    "data_lal_min",
    "pl-nba-okc-den",
)


def assert_clean_source_path(path: Path) -> None:
    norm = path.resolve().as_posix().lower()
    for token in FORBIDDEN_EVAL_TOKENS:
        if token in norm:
            raise ValueError(f"Refusing potential evaluation data leakage path: {path}")


def _save_rgb(rgb: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path, format="JPEG", quality=92)


def _seq_split(seq_key: str, val_ratio: float = 0.12) -> str:
    digest = hashlib.sha256(seq_key.encode("utf-8")).digest()
    frac = int.from_bytes(digest[:4], "big") / float(2**32)
    return "val" if frac < val_ratio else "train"


def parse_svhn_format1(
    folder: Path,
    *,
    split: str,
    out_img_dir: Path,
    max_samples: int | None,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    import h5py

    assert_clean_source_path(folder)
    mat_path = folder / "digitStruct.mat"
    if not mat_path.is_file():
        raise FileNotFoundError(f"Missing SVHN digitStruct.mat at {mat_path}")

    rows: list[dict[str, Any]] = []
    with h5py.File(mat_path, "r") as f:
        names = f["digitStruct"]["name"]
        bboxes = f["digitStruct"]["bbox"]
        total = len(names)

        def read_attr(box_grp: Any, key: str) -> list[float]:
            attr = box_grp[key]
            if len(attr) > 1:
                return [float(f[attr[j].item()][()][0][0]) for j in range(len(attr))]
            return [float(attr[()][0][0])]

        for i in range(total):
            if max_samples is not None and len(rows) >= max_samples:
                break
            name_arr = f[names[i][0]][()]
            filename = "".join(chr(int(c[0])) for c in name_arr)
            box_grp = f[bboxes[i][0]]
            labels_raw = read_attr(box_grp, "label")
            if len(labels_raw) not in (1, 2):
                continue
            digits = ["0" if int(round(v)) == 10 else str(int(round(v))) for v in labels_raw]
            label_str = "".join(digits)
            if not (label_str.isdigit() and 1 <= len(label_str) <= 2):
                continue

            lefts = read_attr(box_grp, "left")
            tops = read_attr(box_grp, "top")
            widths = read_attr(box_grp, "width")
            heights = read_attr(box_grp, "height")

            img_path = folder / filename
            if not img_path.is_file():
                continue
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            img_h, img_w = rgb.shape[:2]

            x1 = min(lefts)
            y1 = min(tops)
            x2 = max(lv + wv for lv, wv in zip(lefts, widths, strict=True))
            y2 = max(tv + hv for tv, hv in zip(tops, heights, strict=True))
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            cx1 = max(0, int(math.floor(x1 - bw * rng.uniform(0.30, 0.85))))
            cx2 = min(img_w, int(math.ceil(x2 + bw * rng.uniform(0.30, 0.85))))
            cy1 = max(0, int(math.floor(y1 - bh * rng.uniform(0.25, 0.70))))
            cy2 = min(img_h, int(math.ceil(y2 + bh * rng.uniform(0.25, 0.80))))
            if cx2 - cx1 < 10 or cy2 - cy1 < 10:
                continue

            crop = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2], dtype=np.uint8)
            out_file = out_img_dir / f"svhn_{split}_{i:06d}.jpg"
            _save_rgb(crop, out_file)
            rows.append(
                {
                    "image_path": str(out_file),
                    "label": label_str,
                    "source": "svhn",
                    "style": "natural_scene",
                    "seq_id": f"svhn_{split}_{filename}",
                    "split": split,
                }
            )
    return rows


def build_synthetic_split(
    *,
    split: str,
    n_pos: int,
    n_neg: int,
    out_img_dir: Path,
    fonts: list[Path],
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    styles = ["dark_hollow", "light_solid", "dark_solid"]
    style_probs = [0.46, 0.36, 0.18]
    for i in range(n_pos):
        label = sample_number_label(rng)
        style = str(rng.choice(styles, p=style_probs))
        rgb = generate_positive_crop(label, style=style, fonts=fonts, rng=rng)
        out_file = out_img_dir / f"synth_pos_{split}_{i:06d}.jpg"
        _save_rgb(rgb, out_file)
        rows.append(
            {
                "image_path": str(out_file),
                "label": label,
                "source": "synthetic",
                "style": style,
                "seq_id": f"synth_{split}_{i}",
                "split": split,
            }
        )

    neg_types = ["neg_wordmark", "neg_referee", "neg_blank", "neg_blur"]
    neg_probs = [0.35, 0.25, 0.25, 0.15]
    for i in range(n_neg):
        neg_type = str(rng.choice(neg_types, p=neg_probs))
        rgb = generate_hard_negative_crop(neg_type, fonts=fonts, rng=rng)
        out_file = out_img_dir / f"synth_neg_{split}_{i:06d}.jpg"
        _save_rgb(rgb, out_file)
        rows.append(
            {
                "image_path": str(out_file),
                "label": "",
                "source": "synthetic_neg",
                "style": neg_type,
                "seq_id": f"synth_neg_{split}_{i}",
                "split": split,
            }
        )
    return rows


def _evenly_spaced(items: list[Path], limit: int) -> list[Path]:
    if len(items) <= limit:
        return items
    idxs = np.linspace(0, len(items) - 1, num=limit, dtype=int)
    return [items[int(i)] for i in sorted(set(idxs))]


def parse_ebard_dataset(
    ebard_root: Path,
    *,
    out_img_dir: Path,
    val_ratio: float = 0.12,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    assert_clean_source_path(ebard_root)
    all_txt = ebard_root / "all.txt"
    if not all_txt.is_file():
        raise FileNotFoundError(f"Missing E-BARD all.txt at {all_txt}")

    seen_seq: dict[str, tuple[str, str]] = {}
    conflicting_seqs: set[str] = set()
    for line in all_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        rel_dir, raw_label = parts[0], parts[2].strip()
        seq_name = Path(rel_dir).name
        if seq_name in seen_seq:
            if seen_seq[seq_name][1] != raw_label:
                conflicting_seqs.add(seq_name)
            continue
        seen_seq[seq_name] = (rel_dir, raw_label)

    for bad in conflicting_seqs:
        seen_seq.pop(bad, None)

    rows: list[dict[str, Any]] = []
    for idx, (seq_name, (rel_dir, raw_label)) in enumerate(sorted(seen_seq.items()), start=1):
        game_id = seq_name.split("_", 1)[0]
        split = _seq_split(f"ebard_game:{game_id}", val_ratio=val_ratio)
        is_neg = raw_label.lower() == "nan"
        if is_neg:
            label = ""
            source = "ebard_neg"
        else:
            if re.fullmatch(r"[0-9]{1,2}", raw_label) is None:
                continue
            label = raw_label
            source = "ebard"

        full_dir = ebard_root / rel_dir
        if full_dir.is_dir():
            frames = _evenly_spaced(sorted(full_dir.glob("*.png")), 6 if is_neg else 10)
            for frame_path in frames:
                with Image.open(frame_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if min(rgb.shape[:2]) < 24:
                    continue
                if not is_neg and assess_image_quality(rgb) <= 0:
                    continue
                roi = np.ascontiguousarray(_torso(rgb), dtype=np.uint8)
                if min(roi.shape[:2]) < 12 or float(roi.std()) < 5.0:
                    continue
                out_file = out_img_dir / split / f"{seq_name}__{frame_path.stem}_full.jpg"
                _save_rgb(roi, out_file)
                rows.append(
                    {
                        "image_path": str(out_file),
                        "label": label,
                        "source": source,
                        "style": "ebard_torso",
                        "seq_id": f"ebard_{seq_name}",
                        "game_id": game_id,
                        "split": split,
                    }
                )

        pose_dir = ebard_root / "annotated_crop" / seq_name
        if pose_dir.is_dir():
            frames = _evenly_spaced(sorted(pose_dir.glob("*.png")), 3 if is_neg else 5)
            for frame_path in frames:
                with Image.open(frame_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if min(rgb.shape[:2]) < 14 or float(rgb.std()) < 5.0:
                    continue
                out_file = out_img_dir / split / f"{seq_name}__{frame_path.stem}_pose.jpg"
                _save_rgb(rgb, out_file)
                rows.append(
                    {
                        "image_path": str(out_file),
                        "label": label,
                        "source": source,
                        "style": "ebard_pose_crop",
                        "seq_id": f"ebard_{seq_name}",
                        "game_id": game_id,
                        "split": split,
                    }
                )
        if idx % 500 == 0:
            print(
                f"[ebard] processed {idx}/{len(seen_seq)} sequences ({len(rows)} crops)", flush=True
            )
    return rows


def parse_svhn_parquet(
    parquet_path: Path,
    *,
    split: str,
    out_img_dir: Path,
    max_samples: int | None,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    import pandas as pd

    assert_clean_source_path(parquet_path)
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(df.itertuples(index=False)):
        if max_samples is not None and len(rows) >= max_samples:
            break
        digits_info = rec.digits
        labels_raw = digits_info["label"]
        if len(labels_raw) not in (1, 2):
            continue
        digits = ["0" if int(v) == 10 else str(int(v)) for v in labels_raw]
        label_str = "".join(digits)
        if not (label_str.isdigit() and 1 <= len(label_str) <= 2):
            continue
        img_obj = rec.image
        img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        img_h, img_w = rgb.shape[:2]
        bboxes = digits_info["bbox"]
        # HuggingFace SVHN parquet stores bbox as list of [x, y, w, h] or dict
        if isinstance(bboxes, dict):
            lefts = [float(v) for v in bboxes["left"]]
            tops = [float(v) for v in bboxes["top"]]
            widths = [float(v) for v in bboxes["width"]]
            heights = [float(v) for v in bboxes["height"]]
        else:
            lefts = [float(b[0]) for b in bboxes]
            tops = [float(b[1]) for b in bboxes]
            widths = [float(b[2]) for b in bboxes]
            heights = [float(b[3]) for b in bboxes]
        x1 = min(lefts)
        y1 = min(tops)
        x2 = max(lv + wv for lv, wv in zip(lefts, widths, strict=True))
        y2 = max(tv + hv for tv, hv in zip(tops, heights, strict=True))
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        cx1 = max(0, int(math.floor(x1 - bw * rng.uniform(0.30, 0.85))))
        cx2 = min(img_w, int(math.ceil(x2 + bw * rng.uniform(0.30, 0.85))))
        cy1 = max(0, int(math.floor(y1 - bh * rng.uniform(0.25, 0.70))))
        cy2 = min(img_h, int(math.ceil(y2 + bh * rng.uniform(0.25, 0.80))))
        if cx2 - cx1 < 10 or cy2 - cy1 < 10:
            continue

        crop = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2], dtype=np.uint8)
        out_file = out_img_dir / f"svhn_{split}_{idx:06d}.jpg"
        _save_rgb(crop, out_file)
        rows.append(
            {
                "image_path": str(out_file),
                "label": label_str,
                "source": "svhn",
                "style": "natural_scene",
                "seq_id": f"svhn_{split}_{idx}",
                "split": split,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ebard-dir", type=Path, default=None)
    parser.add_argument("--svhn-train-dir", type=Path, default=None)
    parser.add_argument("--svhn-test-dir", type=Path, default=None)
    parser.add_argument("--svhn-train-parquet", type=Path, default=None)
    parser.add_argument("--svhn-test-parquet", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--synth-train-pos", type=int, default=26000)
    parser.add_argument("--synth-train-neg", type=int, default=6500)
    parser.add_argument("--synth-val-pos", type=int, default=2200)
    parser.add_argument("--synth-val-neg", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    assert_clean_source_path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fonts = discover_fonts()
    rng = np.random.default_rng(args.seed)

    all_rows: list[dict[str, Any]] = []
    if args.ebard_dir is not None:
        all_rows.extend(
            parse_ebard_dataset(
                args.ebard_dir,
                out_img_dir=args.out_dir / "images" / "ebard",
                rng=rng,
            )
        )
    if args.svhn_train_parquet is not None:
        all_rows.extend(
            parse_svhn_parquet(
                args.svhn_train_parquet,
                split="train",
                out_img_dir=args.out_dir / "images" / "svhn_train",
                max_samples=25000,
                rng=rng,
            )
        )
    elif args.svhn_train_dir is not None:
        all_rows.extend(
            parse_svhn_format1(
                args.svhn_train_dir,
                split="train",
                out_img_dir=args.out_dir / "images" / "svhn_train",
                max_samples=25000,
                rng=rng,
            )
        )
    if args.svhn_test_parquet is not None:
        all_rows.extend(
            parse_svhn_parquet(
                args.svhn_test_parquet,
                split="val",
                out_img_dir=args.out_dir / "images" / "svhn_val",
                max_samples=4000,
                rng=rng,
            )
        )
    elif args.svhn_test_dir is not None:
        all_rows.extend(
            parse_svhn_format1(
                args.svhn_test_dir,
                split="val",
                out_img_dir=args.out_dir / "images" / "svhn_val",
                max_samples=4000,
                rng=rng,
            )
        )

    all_rows.extend(
        build_synthetic_split(
            split="train",
            n_pos=args.synth_train_pos,
            n_neg=args.synth_train_neg,
            out_img_dir=args.out_dir / "images" / "synth_train",
            fonts=fonts,
            seed=args.seed + 1,
        )
    )
    all_rows.extend(
        build_synthetic_split(
            split="val",
            n_pos=args.synth_val_pos,
            n_neg=args.synth_val_neg,
            out_img_dir=args.out_dir / "images" / "synth_val",
            fonts=fonts,
            seed=args.seed + 999,
        )
    )

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]

    # Verify zero sequence or game overlap between train and val
    train_seqs = {r["seq_id"] for r in train_rows}
    val_seqs = {r["seq_id"] for r in val_rows}
    overlap = train_seqs & val_seqs
    if overlap:
        raise AssertionError(f"Train/val sequence leakage detected: {len(overlap)} shared seqs")
    train_games = {r["game_id"] for r in train_rows if "game_id" in r}
    val_games = {r["game_id"] for r in val_rows if "game_id" in r}
    if train_games & val_games:
        raise AssertionError(f"Train/val game leakage detected: {train_games & val_games}")

    for name, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (args.out_dir / name).open("w", encoding="utf-8") as stream:
            for row in subset:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "val_by_source": dict(Counter(r["source"] for r in val_rows)),
        "train_empty_neg": sum(r["label"] == "" for r in train_rows),
        "val_empty_neg": sum(r["label"] == "" for r in val_rows),
    }
    (args.out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
