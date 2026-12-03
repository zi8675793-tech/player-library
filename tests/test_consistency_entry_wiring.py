"""Entry-point wiring for the opt-in consistency gate; default-off stays frozen.

Exercises the real ``load_clip`` seam on the tiny generated clip from
``test_gta_split``.  No labels, model weights or GPU are involved.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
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
        ],
    )
    ingest.main()
    assert captured["args"].consistency_gate is True

    batch: dict = {}
    monkeypatch.setattr(pipeline, "run_inference_batches", lambda **kwargs: batch.update(kwargs))
    monkeypatch.setattr("sys.argv", ["run_real_batches"])
    pipeline.main()
    assert batch["consistency_gate"] is False

    monkeypatch.setattr(
        "sys.argv",
        ["run_real_batches", "--consistency-gate"],
    )
    pipeline.main()
    assert batch["consistency_gate"] is True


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


def test_report_only_records_inputs_without_transition_decisions(tmp_path, monkeypatch):
    policy = SwitchPolicy()
    sidecar = _drift_sidecar(tmp_path, "96", range(40, 80))
    segments, manifest, clip = _load(
        tmp_path,
        monkeypatch,
        blocks=("left", "right", "left"),
        gate=True,
        policy=policy,
        ocr=_SideNumberOCR(),
        drift_path=sidecar,
    )
    assert _spans(segments) == [(0, 119)]
    assert manifest["transition_segments"] == []
    consistency = manifest["consistency"]
    assert consistency["gate"] is True
    assert consistency["mode"] == "report_only"
    assert consistency["policy"]["sha256"] == policy.sha256()
    assert consistency["drift_source_sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert len(consistency["crops_sha256"]) == 64
    assert consistency["crop_source"] == pipeline.CONSISTENCY_CROP_SOURCE
    assert consistency["tracks"][0]["crop_frames"] > 0
    assert "pending_segment_ids" not in consistency["tracks"][0]
    import copy

    broken = copy.deepcopy(manifest)
    del broken["track_splits"][0]["consistency_audits"]
    with pytest.raises(ValueError, match="audit mount missing"):
        pipeline._consistency_audits(broken)
    audits = pipeline._consistency_audits(manifest)
    segment_id = f"{clip}_1_0"
    assert set(audits) == {segment_id}
    audit = audits[segment_id]
    assert audit["status"] == "report_only"
    assert audit["evidence"]["conflict_count"] >= 40
    assert "decisions" not in audit
    assert manifest["track_splits"][0]["subsegments"][0]["segment_consistency"] == audit

    with connect(tmp_path / "wiring.sqlite3") as connection:
        with transaction(connection):
            Repository(connection).ensure_match("match")
            pipeline.bind_consistency_audits(connection, "match", audits)
        stored = find_dual_stream_operation(
            connection, "match", request_id=f"segment-consistency:{segment_id}"
        )
        assert stored["payload"] == json.loads(json.dumps({"segment_consistency": audit}))
        assert stored["result"] == {"segment_id": segment_id, "status": "report_only"}
        with transaction(connection):
            pipeline.bind_consistency_audits(connection, "match", audits)
        with pytest.raises(StorageConflict):
            with transaction(connection):
                pipeline.bind_consistency_audits(
                    connection, "match", {segment_id: {**audit, "evidence": {}}}
                )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            with transaction(connection):
                connection.execute("DELETE FROM workflow_operations")


@pytest.mark.parametrize("parser", [ingest.build_parser, pipeline.build_parser])
def test_removed_split_preference_flag_is_rejected(parser):
    from app.features.switch_registry import validate_manifest_switches

    args = ["--prefer-consistency-split"]
    if parser == ingest.build_parser:
        args += ["--data", "x", "--videos", "x", "--out", "x"]
    with pytest.raises(SystemExit):
        parser().parse_args(args)
    assert validate_manifest_switches({"prefer_consistency_split": True})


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
