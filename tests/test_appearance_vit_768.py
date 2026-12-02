"""Tests for 768-dim SRITrack DINOv3 ViT-B/16 appearance extraction, SQLite storage, and matching."""

from __future__ import annotations

import shutil
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.features.appearance import AppearanceEmbedding, ViTAppearanceExtractor
from app.features.dual_stream import (
    DualStreamExtractor,
    DualStreamFeature,
    JerseyNumberPrediction,
    TrackletSegment,
    TrackObservation,
)
from app.features.jersey_number import JerseyNumberExtractor
from app.features.models.vit_dinov3 import DINOv3ViTB16, load_sritrack_vit_b16_state_dict
from app.identity.matching import (
    DecisionOutcome,
    IncrementalMatcher,
    PlayerProfile,
    PlayerPrototype,
)
from app.storage.database import connect, migrate
from app.storage.dual_stream import put_dual_stream_evidence, read_dual_stream_snapshot
from app.storage.repositories import Repository
from app.workflows.incremental import update_dual_stream

_REAL_SRITRACK_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "model.pth.tar-60"


def _make_clear_crops(count: int, *, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(35, 220, (128, 64, 3), dtype=np.uint8) for _ in range(count)]


def _write_synthetic_sritrack_checkpoint(path: Path) -> Path:
    model = DINOv3ViTB16()
    raw_sd = {}
    for k, v in model.state_dict().items():
        raw_sd[f"module.model.{k}"] = v.clone()
    # Include SRITrack's 512-dim projection head & classifier to verify they are discarded.
    raw_sd["module.fc.0.weight"] = torch.randn(512, 768)
    raw_sd["module.fc.0.bias"] = torch.zeros(512)
    raw_sd["module.classifier.weight"] = torch.randn(100, 512)
    raw_sd["module.classifier.bias"] = torch.zeros(100)
    torch.save({"state_dict": raw_sd, "epoch": 60}, path)
    return path


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)))


class _NoOpJersey:
    def extract_track(self, images):
        return JerseyNumberPrediction(None, 0.0, False, {}, None)


def test_dinov3_vit_b16_loads_sritrack_checkpoint_and_outputs_768_unit_vectors(tmp_path: Path):
    ckpt = _write_synthetic_sritrack_checkpoint(tmp_path / "model.pth.tar-60")
    crops = _make_clear_crops(6, seed=42)

    extractor = ViTAppearanceExtractor(weights_path=ckpt, device="cpu", use_fp16=False)
    assert extractor.model_name == "sritrack-dinov3-vit-b16"

    single = extractor.extract(crops[0])
    assert single.vector.shape == (768,)
    assert single.vector.dtype == np.float32
    assert np.isfinite(single.vector).all()
    assert np.linalg.norm(single.vector) == pytest.approx(1.0, abs=1e-5)

    batched = extractor.extract_batch(crops, batch_size=4)
    assert len(batched) == len(crops)
    for crop, batch_emb in zip(crops, batched, strict=True):
        single_emb = extractor.extract(crop)
        assert batch_emb.vector.shape == (768,)
        assert np.linalg.norm(batch_emb.vector) == pytest.approx(1.0, abs=1e-5)
        assert _cosine_sim(batch_emb.vector, single_emb.vector) > 0.9999

    medoid = extractor.extract_track(crops)
    assert medoid.vector.shape == (768,)
    assert np.linalg.norm(medoid.vector) == pytest.approx(1.0, abs=1e-5)


def test_load_sritrack_checkpoint_discards_fc_and_rejects_missing_keys(tmp_path: Path):
    model = DINOv3ViTB16()
    ckpt = _write_synthetic_sritrack_checkpoint(tmp_path / "model.pth.tar-60")
    loaded_keys = load_sritrack_vit_b16_state_dict(model, ckpt)
    assert "patch_embed.proj.weight" in loaded_keys
    assert not any(k.startswith(("fc.", "classifier.")) for k in loaded_keys)

    bad_ckpt = tmp_path / "incomplete.pth.tar"
    torch.save({"state_dict": {"module.model.cls_token": torch.zeros(1, 1, 768)}}, bad_ckpt)
    with pytest.raises(ValueError, match="missing"):
        load_sritrack_vit_b16_state_dict(model, bad_ckpt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available locally")
def test_cuda_fp16_768_extraction_and_batch_consistency(tmp_path: Path):
    ckpt = (
        _REAL_SRITRACK_WEIGHTS
        if _REAL_SRITRACK_WEIGHTS.is_file()
        else _write_synthetic_sritrack_checkpoint(tmp_path / "model.pth.tar-60")
    )
    crops = _make_clear_crops(36, seed=99)

    extractor = ViTAppearanceExtractor(weights_path=ckpt, device="cuda", use_fp16=True)
    batched = extractor.extract_batch(crops, batch_size=32)
    assert len(batched) == len(crops)

    for crop, batch_emb in zip(crops, batched, strict=True):
        single_emb = extractor.extract(crop)
        assert batch_emb.vector.shape == (768,)
        assert batch_emb.vector.dtype == np.float32
        assert np.linalg.norm(batch_emb.vector) == pytest.approx(1.0, abs=1e-5)
        assert np.linalg.norm(single_emb.vector) == pytest.approx(1.0, abs=1e-5)
        sim = _cosine_sim(batch_emb.vector, single_emb.vector)
        assert sim > 0.9999, f"Expected cosine similarity > 0.9999, got {sim}"


@pytest.mark.skipif(not _REAL_SRITRACK_WEIGHTS.is_file(), reason="model.pth.tar-60 not present")
def test_real_sritrack_weights_768_extraction():
    crops = _make_clear_crops(4, seed=2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_ext = ViTAppearanceExtractor(device=device, use_fp16=device.startswith("cuda"))
    assert default_ext.model_name == "sritrack-dinov3-vit-b16"
    assert default_ext.extract(crops[0]).vector.shape == (768,)
    extractor = ViTAppearanceExtractor(
        weights_path=_REAL_SRITRACK_WEIGHTS,
        device=device,
        use_fp16=device.startswith("cuda"),
    )
    batched = extractor.extract_batch(crops, batch_size=2)
    for crop, batch_emb in zip(crops, batched, strict=True):
        single_emb = extractor.extract(crop)
        assert batch_emb.vector.shape == (768,)
        assert np.linalg.norm(batch_emb.vector) == pytest.approx(1.0, abs=1e-5)
        assert _cosine_sim(batch_emb.vector, single_emb.vector) > 0.9999


def test_sqlite_roundtrip_and_migration_015_support_768_and_512(tmp_path: Path):
    # 1) Create a pre-015 database populated with a legacy 512-dim row and child rows.
    mig_dir = tmp_path / "migrations_014"
    mig_dir.mkdir()
    src_migs = Path(__file__).resolve().parents[1] / "app" / "storage" / "migrations"
    for sql in src_migs.glob("*.sql"):
        if int(sql.name.split("_", 1)[0]) <= 14:
            shutil.copy(sql, mig_dir / sql.name)

    db_path = tmp_path / "dual_768.sqlite3"
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn, migrations_dir=mig_dir)

    repo = Repository(conn)
    seg_512 = TrackletSegment(
        "1_1_0",
        "1",
        1,
        0,
        2,
        0.0,
        2 / 60,
        2,
        (
            TrackObservation("1", 1, 0, 0.0, (0.0, 0.0, 20.0, 40.0), 0.9),
            TrackObservation("1", 1, 2, 2 / 60, (1.0, 0.0, 21.0, 40.0), 0.9),
        ),
    )
    vec_512 = np.zeros(512, dtype=np.float32)
    vec_512[0] = 1.0
    vec_512.setflags(write=False)
    feat_512 = DualStreamFeature(
        "1_1_0", None, AppearanceEmbedding(vec_512, 0.9, "sports-osnet-x1.0-sportsmot")
    )
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        repo.ensure_match("m1")
        put_dual_stream_evidence(conn, "m1", [seg_512], [feat_512], {"1_1_0": "h512"})
        repo.advance_revision("m1", 0, actor="test", reason="legacy_512", changes={})
    conn.close()

    # 2) Reopen with full migrations (including 015_support_768_features.sql) and verify 512 stays intact.
    db = connect(db_path)
    try:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        snap1 = read_dual_stream_snapshot(db, "m1")
        assert snap1.features["1_1_0"].appearance.vector.shape == (512,)

        # 3) Extract real 768-dim feature and persist in SQLite, checking raw BLOB & unpack.
        ckpt = _write_synthetic_sritrack_checkpoint(tmp_path / "model.pth.tar-60")
        vit = ViTAppearanceExtractor(weights_path=ckpt, device="cpu", use_fp16=False)
        crops = _make_clear_crops(2, seed=11)
        crop_root = tmp_path / "track"
        obs = []
        for idx, crop in enumerate(crops):
            rel = f"2/samples/f{idx}.png"
            out_img = crop_root / rel
            out_img.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(out_img)
            obs.append(TrackObservation("2", 5, idx, idx / 60, (0.0, 0.0, 64.0, 128.0), 0.95, rel))
        seg_768 = TrackletSegment("2_5_0", "2", 5, 0, 1, 0.0, 1 / 60, 2, tuple(obs))

        ds_extractor = DualStreamExtractor(
            crop_root,
            jersey_extractor=_NoOpJersey(),
            appearance_extractor=vit,
        )
        extracted = ds_extractor.extract(seg_768)
        assert extracted.appearance.vector.shape == (768,)

        with db:
            db.execute("BEGIN IMMEDIATE")
            put_dual_stream_evidence(db, "m1", [seg_768], [extracted], {"2_5_0": "h768"})
            Repository(db).advance_revision("m1", 1, actor="test", reason="add_768", changes={})

        row = db.execute(
            "SELECT shape_json, length(vector_blob), vector_blob FROM dual_stream_segments "
            "WHERE match_id='m1' AND segment_id='2_5_0'"
        ).fetchone()
        assert row["shape_json"] == "[768]"
        assert row[1] == 3072
        unpacked = np.array(struct.unpack("<768f", row["vector_blob"]), dtype=np.float32)
        assert unpacked.shape == (768,)
        np.testing.assert_allclose(unpacked, extracted.appearance.vector, atol=1e-7)

        snap2 = read_dual_stream_snapshot(db, "m1")
        restored_vec = snap2.features["2_5_0"].appearance.vector
        assert restored_vec.shape == (768,)
        assert np.linalg.norm(restored_vec) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_array_equal(restored_vec, extracted.appearance.vector)
    finally:
        db.close()


def test_matching_and_workflow_with_768_features_and_cannot_link(tmp_path: Path):
    db = connect(tmp_path / "workflow_768.sqlite3")
    try:
        crop_root = tmp_path / "track"

        def make_unit_768(axis: int, delta: float = 0.0) -> np.ndarray:
            v = np.zeros(768, dtype=np.float32)
            v[axis] = 1.0 - delta
            v[(axis + 1) % 768] = float(np.sqrt(max(0.0, 1.0 - (1.0 - delta) ** 2)))
            v /= np.linalg.norm(v)
            v.setflags(write=False)
            return v

        # Build a deterministic 768-dim pixel-driven extractor.
        class _Deterministic768(ViTAppearanceExtractor):
            def __init__(self):
                super().__init__(
                    encoder=lambda img: make_unit_768(int(img[0, 0, 0])),
                    model_name="sritrack-dinov3-vit-b16",
                )

        def build_seg(
            vid: str, track: int, axis: int, x: float, jersey: int | None
        ) -> TrackletSegment:
            obs = []
            for frame in (0, 2):
                rel = f"{vid}/samples/t{track}_{frame}.png"
                p = crop_root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                img = np.full((64, 32, 3), 120, dtype=np.uint8)
                img[0, 0, 0] = axis
                img[::2, ::2] = 200
                Image.fromarray(img).save(p)
                obs.append(
                    TrackObservation(
                        vid, track, frame, frame / 60, (x, 0.0, x + 32.0, 64.0), 0.95, rel
                    )
                )
            return TrackletSegment(f"{vid}_{track}_0", vid, track, 0, 2, 0.0, 2 / 60, 2, tuple(obs))

        class _FixedJersey(JerseyNumberExtractor):
            def __init__(self, map_axis_to_num: dict[int, int | None]):
                super().__init__()
                self._map = map_axis_to_num

            def extract_track(self, images):
                axis = int(images[0][0, 0, 0])
                num = self._map.get(axis)
                return JerseyNumberPrediction(
                    num,
                    0.98 if num is not None else 0.0,
                    num is not None,
                    {num: 1.96} if num else {},
                )

        ds = DualStreamExtractor(
            crop_root,
            jersey_extractor=_FixedJersey({10: 27, 80: 15}),
            appearance_extractor=_Deterministic768(),
        )
        matcher = IncrementalMatcher()

        seg_a = build_seg("20", 1, axis=10, x=0.0, jersey=27)
        seg_b_same_frame_conflict = build_seg("20", 2, axis=80, x=100.0, jersey=15)
        res1 = update_dual_stream(
            db,
            match_id="m768",
            batch_id="b1",
            request_id="r1",
            expected_revision=0,
            segments=[seg_a, seg_b_same_frame_conflict],
            extractor=ds,
            matcher=matcher,
        )
        assert res1.revision == 1

        seg_a_clip6 = build_seg("6", 3, axis=10, x=10.0, jersey=27)
        # Same appearance as seg_a in clip 20, or same frame in clip 6: Cannot-Link blocks merge!
        seg_b_clip6 = build_seg("6", 4, axis=80, x=110.0, jersey=15)
        seg_conflict_same_appearance = build_seg("6", 5, axis=10, x=200.0, jersey=None)
        res2 = update_dual_stream(
            db,
            match_id="m768",
            batch_id="b2",
            request_id="r2",
            expected_revision=1,
            segments=[seg_a_clip6, seg_b_clip6, seg_conflict_same_appearance],
            extractor=ds,
            matcher=matcher,
        )
        assert res2.revision == 2
        snap = read_dual_stream_snapshot(db, "m768")
        assert snap.assignments["20_1_0"] == snap.assignments["6_3_0"]
        assert snap.assignments["20_2_0"] == snap.assignments["6_4_0"]
        assert snap.assignments["20_2_0"] != snap.assignments["20_1_0"]
        # Even with identical 768-dim appearance, same-frame Cannot-Link prevents merging 6_5_0 into 6_3_0's player.
        assert snap.assignments.get("6_5_0") != snap.assignments["6_3_0"]
        assert snap.features["20_1_0"].appearance.vector.shape == (768,)

        # Verify mixed 512-dim gallery + 768-dim query degrades safely without shape error.
        vec512 = np.zeros(512, dtype=np.float32)
        vec512[0] = 1.0
        vec512.setflags(write=False)
        seg_legacy = TrackletSegment(
            "9_1_0",
            "9",
            1,
            0,
            0,
            0.0,
            0.0,
            1,
            (TrackObservation("9", 1, 0, 0.0, (0.0, 0.0, 20.0, 40.0), 0.9),),
        )
        feat_legacy = DualStreamFeature(
            "9_1_0", None, AppearanceEmbedding(vec512, 0.9, "sports-osnet-x1.0-sportsmot")
        )
        profile_512 = PlayerProfile(
            "p512",
            "legacy",
            None,
            (PlayerPrototype("pr1", "p512", "generic", feat_legacy, 0.9, 1),),
            "active",
            1,
        )
        plan = matcher.plan(
            [snap.features["20_1_0"]],
            [profile_512],
            segments=[seg_legacy, seg_a],
            batch_id="mixed",
            from_revision=1,
        )
        assert plan.decisions[0].outcome != DecisionOutcome.MATCHED_EXISTING
    finally:
        db.close()
