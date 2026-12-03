"""Synthetic evidence only; no OCR models, labels, videos or GPU are required."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_ocr_readability import (
    classify_entity,
    load_audits,
    measure_crop,
    summarize_entity,
    temporal_switches,
    write_csv,
)


def frame(f, number, *, passed=True, **kwargs):
    return {
        "frame_idx": f,
        "number": number,
        "number_confidence": 0.99,
        "gate_pass": passed,
        "base_gate_pass": passed,
        "gate_reasons": [] if passed else ["quality"],
        "suspected_double": False,
        "crop_available": True,
        "neighbor_number_match": False,
        "source_ids": ["3_4_0"],
        **kwargs,
    }


def test_number_counts_max_confidence_and_simulation():
    rows = [frame(0, 23), frame(1, 23), frame(2, 24, passed=False), frame(3, None)]
    rows[1]["number_confidence"] = 0.999
    classify_entity(rows)
    result = summarize_entity("synthetic", "3_4_0", rows)
    assert result["number_count_before"] == 2
    assert result["number_count_after"] == 1
    assert result["numbers"]["23"]["frames"] == 2
    assert result["numbers"]["23"]["max_confidence"] == 0.999
    assert result["noise_proxy_frames"] == 1
    assert result["noise_proxy_removed"] == 1
    assert result["classes"]["unreadable"] == 1


def test_missing_crop_is_unknown_not_removed_or_unreadable():
    rows = [frame(0, 23), frame(1, 24, passed=None, crop_available=False)]
    classify_entity(rows)
    result = summarize_entity("synthetic", "3_4_0", rows)
    assert result["number_count_after"] == 2  # Conservative upper bound retains unknown.
    assert result["number_count_after_lower"] == 1
    assert result["noise_proxy_removed"] == 0
    assert result["classes"]["unresolved"] == 1


def test_overlap_alone_does_not_establish_neighbor_digit():
    rows = [frame(0, 23), frame(1, 23), frame(2, 24, suspected_double=True)]
    classify_entity(rows)
    assert rows[-1]["noise_class"] == "digit_confusion"
    rows[-1]["neighbor_number_match"] = True
    classify_entity(rows)
    assert rows[-1]["noise_class"] == "neighbor_digit"


def test_temporal_switch_requires_two_supported_noninterleaving_runs():
    rows = [frame(i, 23) for i in range(10)] + [frame(i, 28) for i in range(20, 30)]
    switches = temporal_switches(rows)
    assert len(switches) == 1
    assert (switches[0]["left_number"], switches[0]["right_number"]) == (23, 28)
    classify_entity(rows)
    assert all(r["noise_class"] == "suspected_switch" for r in rows[10:])
    interleaved = [frame(i, 23 if i % 2 else 28) for i in range(30)]
    assert temporal_switches(interleaved) == []


def test_ties_are_deterministic_and_not_claimed_as_truth():
    rows = [frame(0, 24), frame(1, 23)]
    classify_entity(rows)
    result = summarize_entity("synthetic", "3_4_0", rows)
    assert result["reference_number"] == 23
    assert result["reference_tied"] is True


def test_separated_repeated_numbers_remain_switch_suspects_amid_other_ocr_noise():
    rows = [frame(i, 2) for i in range(20)]
    rows += [frame(i, 28 if i % 3 else 29) for i in range(100, 140)]
    switches = temporal_switches(rows)
    assert len(switches) == 1
    assert (switches[0]["left_number"], switches[0]["right_number"]) == (2, 28)
    assert switches[0]["method"] == "separated_repeated_number_ranges"


def test_suffix_read_cannot_alone_establish_real_switch():
    rows = [frame(i, 17) for i in range(20)]
    rows += [frame(i, 7) for i in range(100, 120)]
    assert temporal_switches(rows) == []


def test_quality_guards_reject_flat_and_tiny_rgb_without_loading_models():
    flat = np.full((120, 60, 3), 110, dtype=np.uint8)
    result = measure_crop(flat, [100, 100, 160, 220], (1080, 1920), [], None, None)
    assert result["quality"] == 0
    assert result["base_gate_pass"] is False
    assert result["gate_pass"] is False
    assert result["torso_roi_area_ratio"] == pytest.approx(0.32, abs=0.02)
    tiny = np.full((20, 10, 3), 100, dtype=np.uint8)
    assert not measure_crop(tiny, [0, 0, 10, 20], (100, 100), [], 7, 0.8)["gate_pass"]


def test_geometric_occlusion_and_border_flags():
    rgb = np.random.default_rng(4).integers(40, 210, (120, 60, 3), dtype=np.uint8)
    box = [0, 100, 60, 220]
    result = measure_crop(rgb, box, (1080, 1920), [(9, box)], 23, 0.99)
    assert result["suspected_double"]
    assert result["frame_border_truncated"]
    assert result["torso_unoccluded_ratio"] == 0
    assert result["gate_pass"] is False


def make_db(path: Path, audits):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE workflow_operations(request_id TEXT,payload_json TEXT)")
        for sid, frames in audits:
            data = {
                "segment_consistency": {
                    "source_segment_id": sid,
                    "evidence": {"frames": frames},
                    "version": "synthetic",
                    "status": "pending",
                }
            }
            conn.execute(
                "INSERT INTO workflow_operations VALUES (?,?)",
                ("segment-consistency:" + sid, json.dumps(data)),
            )


def test_audit_loader_deduplicates_nested_candidate_copies(tmp_path):
    path = tmp_path / "evidence.sqlite3"
    raw = {"frame_idx": 0, "number": 23, "number_confidence": 0.99}
    make_db(path, [("3_4_0", [raw])])
    before = path.read_bytes()
    frames, audits = load_audits(path)
    assert len(frames) == len(audits) == 1
    assert frames[("3", 4, 0)]["votes"] is None  # Never synthesize stored votes.
    assert path.read_bytes() == before
    assert not (tmp_path / "evidence.sqlite3-wal").exists()


def test_audit_loader_rejects_conflicting_duplicate_frames(tmp_path):
    path = tmp_path / "evidence.sqlite3"
    make_db(
        path,
        [("3_4_0", [{"frame_idx": 1, "number": 23}]), ("3_4_1", [{"frame_idx": 1, "number": 24}])],
    )
    with pytest.raises(ValueError, match="Conflicting"):
        load_audits(path)


def test_existing_output_is_never_overwritten(tmp_path):
    path = tmp_path / "frames.csv"
    write_csv(path, [{"frame_idx": 1}])
    with pytest.raises(FileExistsError):
        write_csv(path, [{"frame_idx": 2}])
    assert "1" in path.read_text()
