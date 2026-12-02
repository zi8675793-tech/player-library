"""Tests for the PARSeq jersey number OCR backend, batch inference, filtering, and SQLite flow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.features.appearance import AppearanceExtractor
from app.features.dual_stream import (
    DualStreamExtractor,
    TrackletSegment,
    TrackObservation,
)
from app.features.jersey_number import (
    JerseyNumberExtractor,
    JerseyNumberPrediction,
    PARSeqJerseyExtractor,
)
from app.features.models.parseq import (
    BASKETBALL_DIGIT_CHARSET,
    PRETRAINED_CHARSET_94,
    DigitTokenizer,
    PARSeq,
    build_parseq,
    remap_parseq_state_dict,
)
from app.identity.matching import IncrementalMatcher
from app.storage.database import connect
from app.storage.dual_stream import read_dual_stream_snapshot
from app.workflows.incremental import update_dual_stream


def _make_clear_crops(
    count: int, *, seed: int = 17, tag_values: list[int] | None = None
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    crops = []
    for i in range(count):
        img = rng.integers(45, 210, (128, 64, 3), dtype=np.uint8)
        if tag_values is not None:
            # Tag the torso top-left pixel (within _torso ROI) deterministically for mock tests.
            img[24, 16, 0] = tag_values[i]
        crops.append(img)
    return crops


def test_digit_tokenizer_charset_and_empty_rejection():
    tok = DigitTokenizer()
    assert tok.charset == "0123456789"
    assert len(tok) == 13
    assert tok.eos_id == 0
    assert tok.bos_id == 11
    assert tok.pad_id == 12

    encoded = tok.encode(["27", "", "0"])
    assert encoded.shape == (3, 4)
    assert encoded[1, 0].item() == tok.bos_id
    assert encoded[1, 1].item() == tok.eos_id
    assert encoded[1, 2].item() == tok.pad_id

    # Construct greedy logits: sample 0 -> "27[E]", sample 1 -> "[E]" (empty), sample 2 -> "0[E]"
    probs = torch.full((3, 4, 11), 1e-4)
    probs[0, 0, tok._stoi["2"]] = 0.96
    probs[0, 1, tok._stoi["7"]] = 0.95
    probs[0, 2, tok.eos_id] = 0.99
    probs[1, 0, tok.eos_id] = 0.98
    probs[2, 0, tok._stoi["0"]] = 0.92
    probs[2, 1, tok.eos_id] = 0.94

    tokens, seq_probs = tok.decode(probs)
    assert tokens == ["27", "", "0"]
    assert float(seq_probs[0].prod().item()) == pytest.approx(0.96 * 0.95 * 0.99, rel=1e-5)
    assert len(seq_probs[1]) == 1


def test_remap_pretrained_94_charset_to_basketball_digits(tmp_path: Path):
    full_tok = DigitTokenizer(PRETRAINED_CHARSET_94)
    full_model = PARSeq(num_tokens=len(full_tok), max_label_length=25)
    raw_sd = {f"model.{k}": v for k, v in full_model.state_dict().items()}
    ckpt_path = tmp_path / "parseq_94.pt"
    torch.save(raw_sd, ckpt_path)

    remapped = remap_parseq_state_dict(
        {k.removeprefix("model."): v for k, v in raw_sd.items()},
        target_charset=BASKETBALL_DIGIT_CHARSET,
    )
    assert remapped["head.weight"].shape == (11, 384)
    assert remapped["text_embed.embedding.weight"].shape == (13, 384)
    torch.testing.assert_close(remapped["head.weight"][0], full_model.head.weight[0])
    torch.testing.assert_close(remapped["head.weight"][1:11], full_model.head.weight[1:11])
    torch.testing.assert_close(
        remapped["text_embed.embedding.weight"][11],
        full_model.text_embed.embedding.weight[full_tok.bos_id],
    )

    digit_model, digit_tok = build_parseq(weights_path=ckpt_path)
    assert len(digit_tok) == 13
    sample = torch.randn(2, 3, 32, 128)
    with torch.inference_mode():
        logits = digit_model(digit_tok, sample, max_length=4, early_stop=True)
    assert logits.ndim == 3 and logits.shape[0] == 2 and logits.shape[2] == 11


def test_parseq_extractor_batch_consistency_digit_filtering_and_abstention(tmp_path: Path):
    model = PARSeq(num_tokens=13, max_label_length=25)
    ckpt = tmp_path / "parseq_digits.pt"
    torch.save({"state_dict": model.state_dict(), "charset": BASKETBALL_DIGIT_CHARSET}, ckpt)

    # First verify real model checkpoint loading + single vs batch numerical parity.
    real_ext = PARSeqJerseyExtractor(weights_path=ckpt, device="cpu", use_fp16=False, batch_size=2)
    assert isinstance(real_ext, JerseyNumberExtractor)
    crops = _make_clear_crops(5, seed=101)
    batched_real = real_ext.extract_batch(crops, batch_size=2)
    singles_real = [real_ext.extract(c) for c in crops]
    assert len(batched_real) == len(crops)
    for b_pred, s_pred in zip(batched_real, singles_real, strict=True):
        assert b_pred.number == s_pred.number
        assert b_pred.legible == s_pred.legible
        assert b_pred.confidence == pytest.approx(s_pred.confidence, abs=1e-6)

    # Next verify filtering, negative abstention, quality gate, and track aggregation via deterministic predictor.
    mapping = {
        10: ("27", 0.96),
        20: ("0", 0.91),
        30: ("", 0.0),  # hard negative / empty EOS
        40: ("123", 0.99),  # >2 digits rejected
        50: ("27", 0.55),  # below min_ocr_confidence=0.72
        60: ("team27", 0.99),  # non-digit rejected
    }

    def deterministic_batch_fn(rois):
        out = []
        for roi in rois:
            tag = int(roi[24 - int(128 * 0.16), 16 - int(64 * 0.15), 0])
            out.append(mapping.get(tag, ("", 0.0)))
        return out

    ext = PARSeqJerseyExtractor(batch_predictor=deterministic_batch_fn)
    test_crops = _make_clear_crops(6, seed=7, tag_values=[10, 20, 30, 40, 50, 60])
    low_q = np.zeros_like(test_crops[0])
    preds = ext.extract_batch([*test_crops, low_q], batch_size=3)
    assert preds[0].number == 27 and preds[0].legible and preds[0].confidence == pytest.approx(0.96)
    assert preds[1].number == 0 and preds[1].legible and preds[1].confidence == pytest.approx(0.91)
    assert preds[2].number is None and not preds[2].legible and preds[2].votes == {}
    assert preds[3].number is None and not preds[3].legible
    assert preds[4].number is None and not preds[4].legible
    assert preds[5].number is None and not preds[5].legible
    assert preds[6].number is None and not preds[6].legible

    # Single-crop vs batch parity on deterministic predictor
    for crop, b_pred in zip(test_crops, preds[:6], strict=True):
        assert ext.extract(crop) == b_pred

    # Track voting with two-digit precedence over truncated single-digit frame
    track_crops = _make_clear_crops(5, seed=8, tag_values=[10, 10, 10, 20, 30])
    # Wait: tag 20 is '0' (not substring of '27'); test '7' vs '27'
    mapping[70] = ("7", 0.85)
    track_crops = _make_clear_crops(5, seed=8, tag_values=[10, 10, 10, 70, 30])
    track_pred = ext.extract_track(track_crops)
    assert track_pred.number == 27
    assert track_pred.confidence == pytest.approx(0.96)


def test_parseq_hud_masking_and_border_truncation_suppression():
    called_rois: list[np.ndarray] = []

    def capture_predictor(rois):
        called_rois.extend(rois)
        return [("5", 0.82) for _ in rois]

    ext = PARSeqJerseyExtractor(batch_predictor=capture_predictor)
    # Build crop with high-contrast vertical cut on left border (simulating clipped '15' -> '5')
    crop = np.full((128, 64, 3), 120, dtype=np.uint8)
    crop[::2, ::2] = 135  # subtle texture so quality gate passes
    # Strong contrast only on the left 2 pixels inside _torso
    crop[20:80, 9:12] = 250
    pred = ext.extract(crop)
    assert pred.number is None and not pred.legible

    # If the same '5' has ultra-high confidence (>= 0.90) without strong border cut, it passes.
    clean_crop = np.random.default_rng(12).integers(60, 180, (128, 64, 3), dtype=np.uint8)
    ext_hi = PARSeqJerseyExtractor(batch_predictor=lambda rois: [("5", 0.94) for _ in rois])
    assert ext_hi.extract(clean_crop).number == 5

    # Scoreboard HUD covering upper torso causes abstention before model call.
    hud_crop = np.random.default_rng(13).integers(50, 190, (128, 64, 3), dtype=np.uint8)
    # Bright horizontal rule + dark bar at y=40 (< 0.48 * 128 = 61)
    hud_crop[38:41, :] = 240
    hud_crop[42:75, :] = 10
    called_rois.clear()
    hud_pred = ext.extract(hud_crop, bbox_xyxy=(0.0, 900.0, 64.0, 1028.0), frame_height=1080)
    assert hud_pred == JerseyNumberPrediction(None, 0.0, False, {})
    assert called_rois == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available locally")
def test_parseq_cuda_fp16_batch_consistency(tmp_path: Path):
    model = PARSeq(num_tokens=13, max_label_length=25)
    ckpt = tmp_path / "parseq_cuda.pt"
    torch.save({"state_dict": model.state_dict(), "charset": BASKETBALL_DIGIT_CHARSET}, ckpt)
    crops = _make_clear_crops(36, seed=55)
    ext = PARSeqJerseyExtractor(weights_path=ckpt, device="cuda", use_fp16=True, batch_size=32)
    batched = ext.extract_batch(crops, batch_size=32)
    assert len(batched) == 36
    for crop, b_pred in zip(crops, batched, strict=True):
        s_pred = ext.extract(crop)
        assert b_pred.number == s_pred.number
        assert b_pred.confidence == pytest.approx(s_pred.confidence, abs=1e-3)


def test_parseq_dual_stream_sqlite_end_to_end_regression(tmp_path: Path):
    db = connect(tmp_path / "parseq_e2e.sqlite3")
    try:
        crop_root = tmp_path / "track"

        def save_seg(vid: str, tid: int, axis: int, tag: int, x: float) -> TrackletSegment:
            obs = []
            for f in (0, 2, 4):
                rel = f"{vid}/samples/t{tid}_{f}.png"
                p = crop_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                img = np.full((128, 64, 3), 110, dtype=np.uint8)
                img[::2, ::2] = 170
                img[0, 0, 0] = axis
                img[24, 16, 0] = tag
                Image.fromarray(img).save(p)
                obs.append(
                    TrackObservation(vid, tid, f, f / 60, (x, 0.0, x + 64.0, 128.0), 0.95, rel)
                )
            return TrackletSegment(f"{vid}_{tid}_0", vid, tid, 0, 4, 0.0, 4 / 60, 3, tuple(obs))

        def make_unit_512(axis: int) -> np.ndarray:
            v = np.zeros(512, dtype=np.float32)
            v[axis] = 1.0
            return v

        def jersey_batch(rois):
            out = []
            for roi in rois:
                tag = int(roi[24 - int(128 * 0.16), 16 - int(64 * 0.15), 0])
                out.append((str(tag), 0.96) if tag > 0 else ("", 0.0))
            return out

        ds = DualStreamExtractor(
            crop_root,
            jersey_extractor=PARSeqJerseyExtractor(batch_predictor=jersey_batch),
            appearance_extractor=AppearanceExtractor(
                encoder=lambda img: make_unit_512(int(img[0, 0, 0])),
                model_name="unit-test-512",
            ),
        )
        matcher = IncrementalMatcher()
        s1 = save_seg("1", 1, axis=10, tag=27, x=10.0)
        s2 = save_seg("2", 2, axis=10, tag=27, x=20.0)
        s3 = save_seg("2", 3, axis=50, tag=15, x=200.0)
        res = update_dual_stream(
            db,
            match_id="m_parseq",
            batch_id="b1",
            request_id="r1",
            expected_revision=0,
            segments=[s1, s2, s3],
            extractor=ds,
            matcher=matcher,
        )
        assert res.revision == 1
        snap = read_dual_stream_snapshot(db, "m_parseq")
        assert snap.features["1_1_0"].jersey.number == 27
        assert snap.features["2_2_0"].jersey.number == 27
        assert snap.features["2_3_0"].jersey.number == 15
        assert snap.assignments["1_1_0"] == snap.assignments["2_2_0"]
        assert snap.assignments["2_3_0"] != snap.assignments["1_1_0"]
    finally:
        db.close()
