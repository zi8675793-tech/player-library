"""Failure-mode checks for frozen comparison provenance and fixed denominators."""

import hashlib
import json

import pytest

from scripts.audit_vit768_comparison import compare_panel_rows, verify_manifest


def test_frozen_comparison_detects_tampering_and_receipt_replacement(tmp_path):
    data = tmp_path / "predictions.json"
    data.write_text("frozen")
    receipt = tmp_path / "artifact-hashes.json"
    receipt.write_text(json.dumps({data.name: hashlib.sha256(data.read_bytes()).hexdigest()}))
    expected = hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert verify_manifest(tmp_path, receipt.name, expected)["verified"] == 1
    data.write_text("changed")
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        verify_manifest(tmp_path, receipt.name, expected)
    receipt.write_text(json.dumps({data.name: hashlib.sha256(data.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="Receipt hash mismatch"):
        verify_manifest(tmp_path, receipt.name, expected)


def test_manifest_rejects_symlink_escape(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("outside")
    (root / "alias").symlink_to(outside)
    (root / "artifact-hashes.json").write_text(
        json.dumps({"alias": hashlib.sha256(outside.read_bytes()).hexdigest()})
    )
    with pytest.raises(ValueError, match="escapes root"):
        verify_manifest(root, "artifact-hashes.json")


def test_panel_keeps_deferred_and_unknown_samples_in_fixed_scope():
    rows = [
        {
            "sample_id": "a",
            "truth": "MIN:27",
            "status": "identified",
            "geometry": "matched",
            "profile_id": "p",
        },
        {
            "sample_id": "b",
            "truth": "",
            "status": "unresolved",
            "geometry": "matched",
            "profile_id": None,
        },
    ]
    new = [{**row, "profile_id": None} for row in rows]
    assert compare_panel_rows(rows, new)["known_denominator"] == 1
    with pytest.raises(ValueError, match="Different fixed panel"):
        compare_panel_rows(rows, new[:1])
    with pytest.raises(ValueError, match="Different panel truth"):
        compare_panel_rows(rows, [{**new[0], "truth": "MIN:10"}, new[1]])
    with pytest.raises(ValueError, match="Duplicate panel"):
        compare_panel_rows(rows, [new[0], new[0]])


def test_panel_rejects_a_different_frame_with_same_identity():
    row = {"sample_id": "a", "truth": "MIN:27", "geometry": "matched", "frame_idx": 10}
    with pytest.raises(ValueError, match="Different panel frame_idx"):
        compare_panel_rows([row], [{**row, "frame_idx": 11}])
