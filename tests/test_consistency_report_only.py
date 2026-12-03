"""Gate on/off uses the same frozen pixels and differs only in audit operations."""

from __future__ import annotations

import hashlib
import json

import pytest
from test_consistency_entry_wiring import _drift_sidecar, _SideNumberOCR
from test_gta_split import _build_split_clip, _clip_appearance_extractor

import run_real_batches as pipeline
from app.features.dual_stream import DualStreamExtractor
from app.features.segment_trim import TrimAuditExtractor
from app.features.split import ChangePoint
from app.identity.matching import IncrementalMatcher
from app.storage.database import connect
from app.workflows.incremental import update_dual_stream


def _table_bytes(connection, table, *, exclude_audits=False):
    # Preserve stored TEXT/BLOB and exact float values; never parse/normalize JSON.
    where = " WHERE request_id NOT LIKE 'segment-consistency:%'" if exclude_audits else ""
    records = connection.execute(f'SELECT * FROM "{table}"{where}').fetchall()

    def cell(value):
        if isinstance(value, bytes):
            return ["blob", value.hex()]
        if isinstance(value, float):
            return ["float", value.hex()]
        return [type(value).__name__, value]

    return b"\n".join(
        sorted(json.dumps([cell(v) for v in row], ensure_ascii=False).encode() for row in records)
    )


@pytest.mark.parametrize("with_cuts", [False, True], ids=["uncut-oscillation", "cut-with-buffer"])
def test_frozen_inputs_two_databases_only_add_consistency_audits(tmp_path, monkeypatch, with_cuts):
    inputs, _run, _crops, clip = _build_split_clip(
        tmp_path, blocks=("left", "right") if with_cuts else ("left", "right", "left")
    )
    frozen = {
        str(p.relative_to(inputs)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in inputs.rglob("*")
        if p.is_file()
    }
    sidecar = _drift_sidecar(tmp_path, clip, range(40, 80))
    monkeypatch.setenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", str(sidecar))
    monkeypatch.setattr(pipeline, "INPUT", inputs)
    cuts = [ChangePoint(35, 45, 35, 45, 0, 0, 0, 0, 0)] if with_cuts else []
    monkeypatch.setattr(pipeline, "detect_track_change_points", lambda *a, **kw: cuts)
    monkeypatch.setattr(pipeline, "_refine_wide_transitions", lambda *a, **kw: None)
    connections = []
    segments_bytes = []
    audit_counts = []
    try:
        for gate in (False, True):
            run = tmp_path / ("on" if gate else "off")
            crops = run / "crops"
            crops.mkdir(parents=True)
            appearance, jersey = _clip_appearance_extractor(), _SideNumberOCR()
            segments, manifest = pipeline.load_clip(
                clip,
                run,
                crops,
                appearance_extractor=appearance,
                jersey_extractor=jersey,
                gta_split=False,
                consistency_gate=gate,
            )
            segments_bytes.append(json.dumps(pipeline.jsonable(segments), sort_keys=True).encode())
            connection = connect(run / "gallery.sqlite3")
            connections.append(connection)
            extractor = DualStreamExtractor(
                crops, appearance_extractor=appearance, jersey_extractor=jersey
            )
            trim_audits = {
                sub["segment_trim"]["segment_id"]: sub["segment_trim"]
                for entry in manifest["track_splits"]
                for sub in entry["subsegments"]
                if sub.get("segment_trim") is not None
            }
            if trim_audits:
                extractor = TrimAuditExtractor(
                    extractor, connection, match_id="equivalence", audits=trim_audits
                )
            audits = pipeline._consistency_audits(manifest)
            audit_counts.append(len(audits))
            if gate:
                assert sum(a["evidence"]["conflict_count"] for a in audits.values()) > 0
                extractor = pipeline.ConsistencyAuditExtractor(
                    extractor, connection, match_id="equivalence", audits=audits
                )
            result = update_dual_stream(
                connection,
                match_id="equivalence",
                batch_id="frozen",
                request_id="frozen",
                expected_revision=0,
                segments=segments,
                extractor=extractor,
                matcher=IncrementalMatcher(transition_segments=manifest["transition_segments"]),
            )
            assert result.data["changed"]
            assert connection.execute("SELECT count(*) FROM assignments").fetchone()[0] > 0
        assert segments_bytes[0] == segments_bytes[1]
        tables = [
            r[0]
            for r in connections[0].execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        proofs = {}
        for table in tables:
            exclude = table == "workflow_operations"
            off = _table_bytes(connections[0], table, exclude_audits=exclude)
            on = _table_bytes(connections[1], table, exclude_audits=exclude)
            assert off == on, table
            proofs[table] = hashlib.sha256(off).hexdigest()
        extra = (
            connections[1]
            .execute(
                "SELECT request_id FROM workflow_operations WHERE request_id LIKE 'segment-consistency:%'"
            )
            .fetchall()
        )
        assert len(extra) == audit_counts[1] > 0
        assert audit_counts[0] == 0
        assert frozen == {
            str(p.relative_to(inputs)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs.rglob("*")
            if p.is_file()
        }
        (tmp_path / "equivalence.json").write_text(
            json.dumps(
                {
                    "input_sha256": frozen,
                    "all_tables_equal_except_consistency_audits": True,
                    "table_sha256": proofs,
                    "audit_rows_off": 0,
                    "audit_rows_on": len(extra),
                    "segments_sha256": hashlib.sha256(segments_bytes[0]).hexdigest(),
                },
                indent=2,
            )
        )
    finally:
        for connection in connections:
            connection.close()
