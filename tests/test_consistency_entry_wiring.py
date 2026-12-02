"""Entry-point wiring for the opt-in consistency gate; default-off stays frozen.

Exercises the real ``load_clip`` seam on the tiny generated clip from
``test_gta_split``.  No labels, model weights or GPU are involved.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_gta_split import _build_split_clip, _clip_appearance_extractor

import run_real_batches as pipeline
import scripts.ingest_lal_min_162 as ingest
from app.features.jersey_number import JerseyNumberPrediction
from app.features.split import split_track_observations
from app.features.switch_arbiter import SwitchPolicy
from app.storage.database import connect, transaction
from app.storage.dual_stream import find_dual_stream_operation
from app.storage.repositories import Repository, StorageConflict

# Digests of the pre-change (HEAD) gate-off output on the synthetic clip:
# `json.dumps(segment dumps | manifest, sort_keys=True, separators=(",", ":"))`.
FROZEN_SEGMENTS_SHA256 = "be212453836773db2972a8702a9896911d9bdf233b78fd8e388bf5bd3c1d29a9"
FROZEN_MANIFEST_SHA256 = "96c33921c45b43e58f184f6b9f7ebba9d3f08b7de0890d58d8e91153426260a3"


class _SideNumberOCR:
    """Reads 27 from the red block and 15 from the blue block at the bbox torso."""

    @staticmethod
    def _number(image) -> int | None:
        rgb = np.asarray(image)
        patch = rgb[80:100, 20:50]
        if patch.size == 0:
            return None
        return 27 if float(patch[..., 0].mean()) > float(patch[..., 2].mean()) else 15

    def extract(self, image, **_kwargs):
        number = self._number(image)
        if number is None:
            return JerseyNumberPrediction(None, 0.0, False, {})
        return JerseyNumberPrediction(number, 0.99, True, {})

    def extract_track(self, images):
        return self.extract(next(iter(images), np.zeros((1, 1, 3), np.uint8)))

    def needs_recheck(self, prediction):
        return False


class _NoNumberOCR(_SideNumberOCR):
    def extract(self, image, **_kwargs):
        return JerseyNumberPrediction(None, 0.0, False, {})


def _drift_sidecar(tmp_path: Path, clip: str, frames: range) -> Path:
    payload = {
        "schema": "samurai-drift-v1",
        "segments": [
            {
                "video_id": clip,
                "local_track_id": 1,
                "frames": [
                    {
                        "frame_idx": frame,
                        "timestamp_s": frame / 30.0,
                        "bbox_xyxy": [40.0, 20.0, 120.0, 200.0],
                        "drift": 0.9,
                        "validity": {
                            "valid": True,
                            "person_area_ratio": 0.3,
                            "edge_ratio": 0.1,
                            "motion_consistency": 1,
                            "reasons": [],
                        },
                    }
                    for frame in frames
                ],
            }
        ],
    }
    path = tmp_path / "drift-scores.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load(
    tmp_path: Path,
    monkeypatch,
    *,
    blocks: tuple[str, ...],
    gate: bool,
    policy: SwitchPolicy | None = None,
    ocr=None,
    drift_path: Path | None = None,
):
    inputs, run_dir, crops_dir, clip = _build_split_clip(tmp_path, blocks=blocks)
    monkeypatch.setattr(pipeline, "INPUT", inputs)
    monkeypatch.setattr(pipeline, "detect_track_change_points", lambda *a, **kw: [])
    monkeypatch.setattr(pipeline, "_refine_wide_transitions", lambda *a, **kw: None)
    if drift_path is None:
        monkeypatch.delenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", raising=False)
    else:
        monkeypatch.setenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", str(drift_path))
    segments, manifest = pipeline.load_clip(
        clip,
        run_dir,
        crops_dir,
        appearance_extractor=_clip_appearance_extractor(),
        jersey_extractor=ocr or _NoNumberOCR(),
        gta_split=False,
        switch_policy=policy,
        consistency_gate=gate,
    )
    return segments, manifest, clip


def _spans(segments, track=1):
    return [
        (segment.start_frame, segment.end_frame)
        for segment in segments
        if segment.local_track_id == track
    ]


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_entry_flags_default_off_and_pass_through(tmp_path, monkeypatch):
    captured: dict = {}

    def fake_run(args):
        captured["args"] = args

    monkeypatch.setattr(ingest, "run", fake_run)
    monkeypatch.setattr(ingest, "blind_inputs", contextlib.nullcontext)
    monkeypatch.setattr(
        "sys.argv",
        [
            "ingest",
            "--data",
            str(tmp_path),
            "--videos",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    ingest.main()
    assert captured["args"].consistency_gate is False
    assert captured["args"].prefer_consistency_split is False

    monkeypatch.setattr(
        "sys.argv",
        [
            "ingest",
            "--data",
            str(tmp_path),
            "--videos",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--consistency-gate",
            "--prefer-consistency-split",
        ],
    )
    ingest.main()
    assert captured["args"].consistency_gate is True
    assert captured["args"].prefer_consistency_split is True

    batch: dict = {}
    monkeypatch.setattr(pipeline, "run_inference_batches", lambda **kwargs: batch.update(kwargs))
    monkeypatch.setattr("sys.argv", ["run_real_batches"])
    pipeline.main()
    assert batch["consistency_gate"] is False
    assert batch["prefer_consistency_split"] is False

    monkeypatch.setattr(
        "sys.argv",
        ["run_real_batches", "--consistency-gate", "--prefer-consistency-split"],
    )
    pipeline.main()
    assert batch["consistency_gate"] is True
    assert batch["prefer_consistency_split"] is True


def test_default_off_is_byte_identical_to_pre_change_output(tmp_path, monkeypatch):
    segments, manifest, _clip = _load(tmp_path, monkeypatch, blocks=("left", "right"), gate=False)
    assert _digest(pipeline.jsonable(segments)) == FROZEN_SEGMENTS_SHA256
    assert _digest(manifest) == FROZEN_MANIFEST_SHA256
    assert "consistency" not in manifest
    assert "segment_consistency" not in json.dumps(manifest)


def test_gate_off_never_constructs_a_context(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("consistency context built while the gate is off")

    monkeypatch.setattr(pipeline, "_build_consistency_context", forbidden)
    segments, manifest, _clip = _load(tmp_path, monkeypatch, blocks=("left", "right"), gate=False)
    assert len(segments) == 1
    assert "consistency" not in manifest


def test_prefer_consistency_split_rejects_oscillation_and_records_inputs(tmp_path, monkeypatch):
    policy = SwitchPolicy(prefer_consistency_split=True)
    segments, manifest, clip = _load(
        tmp_path,
        monkeypatch,
        blocks=("left", "right", "left"),
        gate=True,
        policy=policy,
        ocr=_SideNumberOCR(),
    )
    # 27 -> 15 -> 27 is an oscillation: the returning jersey must not be cut.
    assert _spans(segments) == [(0, 119)]
    assert manifest["transition_segments"] == []

    consistency = manifest["consistency"]
    assert consistency["gate"] is True
    assert consistency["prefer_consistency_split"] is True
    assert consistency["policy"]["sha256"] == policy.sha256()
    assert consistency["policy"]["name"] == policy.name
    assert consistency["drift_source_sha256"] is None
    assert len(consistency["crops_sha256"]) == 64
    assert consistency["crop_source"] == pipeline.CONSISTENCY_CROP_SOURCE
    assert consistency["tracks"][0]["track_id"] == 1
    assert consistency["tracks"][0]["crop_frames"] > 0
    assert consistency["tracks"][0]["pending_segment_ids"] == []

    audits = manifest["track_splits"][0]["consistency_audits"]
    assert len(audits) == 1
    audit = next(iter(audits.values()))
    assert audit["status"] == "unchanged"
    assert audit["policy_sha256"] == policy.sha256()
    assert audit["children"] == [[0, 119]]
    assert any(
        "number_oscillation_rejected" in decision["reason"] for decision in audit["decisions"]
    )
    assert manifest["track_splits"][0]["subsegments"][0]["segment_consistency"] == audit


def test_drift_only_conflict_stays_pending_and_binds_immutably(tmp_path, monkeypatch):
    sidecar = _drift_sidecar(tmp_path, "96", range(40, 80))
    segments, manifest, clip = _load(
        tmp_path,
        monkeypatch,
        blocks=("left", "right"),
        gate=True,
        ocr=_NoNumberOCR(),
        drift_path=sidecar,
    )
    assert _spans(segments) == [(0, 119)]
    pending_id = f"{clip}_1_0"
    assert manifest["transition_segments"] == [pending_id]
    assert manifest["track_splits"][0]["subsegments"][0]["role"] == "transition"
    audit = manifest["track_splits"][0]["consistency_audits"][pending_id]
    assert audit["status"] == "pending"
    assert (
        manifest["consistency"]["drift_source_sha256"]
        == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    )
    assert manifest["consistency"]["tracks"][0]["pending_segment_ids"] == [pending_id]

    db_path = tmp_path / "wiring.sqlite3"
    with connect(db_path) as connection:
        with transaction(connection):
            Repository(connection).ensure_match("match")
            pipeline.bind_consistency_audits(connection, "match", {pending_id: audit})
        stored = find_dual_stream_operation(
            connection, "match", request_id=f"segment-consistency:{pending_id}"
        )
        assert stored["payload"] == json.loads(json.dumps({"segment_consistency": audit}))
        assert stored["result"] == {"segment_id": pending_id, "status": "pending"}
        with transaction(connection):
            pipeline.bind_consistency_audits(connection, "match", {pending_id: audit})
        changed = {**audit, "status": "unchanged"}
        with pytest.raises(StorageConflict):
            with transaction(connection):
                pipeline.bind_consistency_audits(connection, "match", {pending_id: changed})


def test_prefer_audit_binding_covers_split_parent_not_only_final_children(tmp_path):
    audit = {
        "version": "segment-consistency-v1",
        "source_segment_id": "96_1_0",
        "status": "split",
        "policy_sha256": "0" * 64,
        "evidence": {},
        "decisions": [],
        "children": [[0, 39], [40, 79], [80, 119]],
    }
    manifest = {"track_splits": [{"consistency_audits": {"96_1_0": audit}}]}
    audits = pipeline._consistency_audits(manifest)
    assert audits == {"96_1_0": audit}
    with connect(tmp_path / "split.sqlite3") as connection:
        with transaction(connection):
            Repository(connection).ensure_match("match")
            pipeline.bind_consistency_audits(connection, "match", audits)
        stored = find_dual_stream_operation(
            connection, "match", request_id="segment-consistency:96_1_0"
        )
        assert stored["payload"] == {"segment_consistency": audit}


def test_gate_requires_an_explicit_context():
    rows = [
        dict(
            video_id="clip",
            track_id=6,
            frame_idx=frame,
            timestamp_s=frame / 30,
            bbox_xyxy=(0, 0, 24, 48),
            det_score=0.9,
        )
        for frame in range(10)
    ]
    with pytest.raises(ValueError, match="explicit consistency_context"):
        split_track_observations(rows, [], consistency_gate=True)
