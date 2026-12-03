"""CPU-only regression tests for preregistered interval scoring and stored replay."""

import csv
import json
import sqlite3
from dataclasses import asdict

import pytest

from app.features import split
from app.features.number_timeline import NumberReading
from scripts.eval_number_timeline_truthbench import (
    RULES,
    SCOPE,
    StoredPredictionReplay,
    assess_case,
    check_track_scope,
    diagnose,
    infer_track,
    interval_distance,
    load_stored_readings,
    load_track_reads,
    load_visual_truth,
    render_report,
    run_benchmark,
    sha256,
    summarize,
    write_outputs,
)


def readings(number, frames):
    return [NumberReading(frame, number, 0.95) for frame in frames]


def prediction(sequence):
    return infer_track(sequence)


def truth(bracket=(12, 20), pair=(23, 30), kind="number_switch", anchors=None):
    return {
        "kind": kind,
        "truth_interval": list(bracket) if bracket is not None else None,
        "truth_pair": list(pair) if pair else None,
        "truth_anchors": list(anchors if anchors is not None else bracket or []),
    }


def make_database(tmp_path, entries):
    path = tmp_path / "evidence.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE workflow_operations(request_id TEXT, payload_json TEXT)")
        for sid, frames in entries.items():
            payload = {
                "segment_consistency": {
                    "source_segment_id": sid,
                    "version": "fixture",
                    "evidence": {
                        "frames": frames,
                        # Old candidate copies/decisions must never become extra votes.
                        "candidates": [{"frames": frames * 3}],
                    },
                    "decisions": [{"accepted": True}],
                }
            }
            conn.execute(
                "INSERT INTO workflow_operations VALUES (?, ?)",
                ("segment-consistency:" + sid, json.dumps(payload)),
            )
    return path


def test_loader_distinct_original_frames_readonly_no_candidate_votes(tmp_path):
    frame = {"frame_idx": 289, "number": 23, "number_confidence": 0.95}
    path = make_database(tmp_path, {"1_16_289": [frame, frame, {"frame_idx": 297}]})
    before = path.read_bytes()
    loaded, source = load_stored_readings(path, "1_16_289")
    assert [r.frame for r in loaded] == [289, 297]
    assert loaded[0].raw_text is loaded[0].raw_score is None
    assert loaded[1].number is None
    assert source["stored_window"] == [289, 297]
    assert source["missing_optional_fields"] == [
        "raw_text",
        "legible",
        "digit_confidences",
        "raw_score",
    ]
    assert path.read_bytes() == before
    assert not path.with_name(path.name + "-wal").exists()
    with pytest.raises(ValueError, match="Missing audit"):
        load_stored_readings(path, "missing")


def test_loader_rejects_conflicting_duplicate_and_active_wal(tmp_path):
    path = make_database(
        tmp_path,
        {
            "1_4_0": [
                {"frame_idx": 0, "number": 23, "number_confidence": 0.95},
                {"frame_idx": 0, "number": 24, "number_confidence": 0.96},
            ]
        },
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        load_stored_readings(path, "1_4_0")
    path.with_name(path.name + "-wal").write_bytes(b"active")
    with pytest.raises(ValueError, match="WAL"):
        load_stored_readings(path, "1_4_0")


@pytest.mark.parametrize("frame", [1.5, "12", True, -1])
def test_loader_rejects_frame_coercion(tmp_path, frame):
    path = make_database(tmp_path, {"1_4_0": [{"frame_idx": frame, "number": 23}]})
    with pytest.raises(ValueError, match="Invalid original frame"):
        load_stored_readings(path, "1_4_0")


def test_inference_calls_real_split_path_and_preserves_candidate_evidence(monkeypatch):
    original = split._number_timeline_change_points
    calls = []

    def observed(crops, extractor):
        calls.append((len(crops), type(extractor)))
        return original(crops, extractor)

    monkeypatch.setattr(split, "_number_timeline_change_points", observed)
    result = prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32]))
    assert calls == [(6, StoredPredictionReplay)]
    candidate = result["split_rescue"][0]
    assert result["split_replay_verified"]
    assert candidate["left_support"] == candidate["right_support"] == 3
    assert candidate["left_span"] == candidate["right_span"] == 12
    assert candidate["left_mean_confidence"] == pytest.approx(0.95)
    assert candidate["split_change_point"]["ocr_support"] == 3
    assert candidate["split_change_point"]["reason"].startswith("number_timeline_rescue;")


def test_inference_preserves_actual_rescue_field_contract():
    # The production rescue currently consumes number/confidence/raw_text only.
    sequence = [
        NumberReading(f, n, 0.95, legible=False)
        for n, frames in ((23, [0, 6, 12]), (30, [20, 26, 32]))
        for f in frames
    ]
    result = prediction(sequence)
    assert result["detector_default"] == []
    assert len(result["split_rescue"]) == 1


def test_no_consensus_filter_hides_repeated_misread_candidates():
    sequence = readings(23, [0, 6, 12]) + readings(24, [20, 26, 32]) + readings(23, [40, 46, 52])
    result = prediction(sequence)
    row = assess_case(result, truth(None, None, "control"))
    assert row["candidate_count"] == 2
    assert row["false_positive_count"] == 2
    assert all(c["false_positive"] for c in row["candidates"])


def test_no_threshold_repair_of_short_span_or_large_read_gap():
    short = readings(10, [0, 4, 8]) + readings(28, [20, 26, 32])
    gap = readings(23, [0, 6, 12]) + readings(30, [300, 306, 312])
    assert prediction(short)["split_rescue"] == []
    assert prediction(gap)["split_rescue"] == []
    two = readings(23, [0, 12]) + readings(30, [20, 32])
    result = prediction(two)
    assert len(result["detector_default"]) == 1
    assert result["split_rescue"] == []


def test_order_and_duplicate_frames_cannot_inflate_support():
    sequence = readings(23, [0, 12]) + readings(30, [20, 32])
    result = prediction(list(reversed(sequence)) * 3)
    assert result["split_rescue"] == []
    assert result["detector_default"][0]["left_support"] == 2


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 3], [3, 8], 0),
        ([1, 3], [5, 8], 2),
        ([5, 8], [1, 3], 2),
        ([1, 9], [3, 8], 0),
        ([3, 3], [3, 3], 0),
    ],
)
def test_closed_interval_distance(left, right, expected):
    assert interval_distance(left, right) == expected


def test_reversed_interval_rejected():
    with pytest.raises(ValueError, match="Reversed"):
        interval_distance([9, 1], [3, 5])


def test_partial_overlap_hits_even_with_wrong_pair_and_without_containment():
    result = prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32]))
    row = assess_case(result, truth((20, 32), (77, 28)))
    assert row["hit"]
    candidate = row["candidates"][0]
    assert candidate["position_relation"] == "overlap"
    assert not candidate["contained_in_truth"]
    assert not candidate["pair_matches_truth"]
    assert candidate["distance_to_truth_frames"] == 0
    assert candidate["interval_width_frames"] == 8
    assert candidate["closed_interval_frame_count"] == 9
    assert row["false_positive_count"] == 0


def test_disjoint_candidate_is_extra_fp_and_distance_and_width_remain_visible():
    result = prediction(readings(10, [700, 706, 712]) + readings(28, [730, 736, 742]))
    result["audit_frames"] += [asdict(NumberReading(f, None)) for f in (297, 572)]
    row = assess_case(result, truth((297, 572), (10, 28)))
    assert row["hit"] is False
    assert row["nearest_candidate_distance_frames"] == 140
    assert row["truth_interval_width_frames"] == 275
    assert row["candidates"][0]["interval_width_frames"] == 18
    assert row["false_positive_count"] == 1


def test_none_number_anchor_exists_missing_anchor_stays_unverifiable():
    result = prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32]))
    result["audit_frames"].append(asdict(NumberReading(15, None)))
    verified = assess_case(result, truth((15, 20)))
    assert verified["hit"] is True
    missing = assess_case(result, truth((16, 20)))
    assert missing["hit"] is None
    assert missing["frame_alignment"]["status"] == "unverifiable"
    assert missing["frame_alignment"]["missing_anchors"] == [16]
    assert missing["candidate_count"] == 1
    assert missing["candidates"][0]["overlaps_truth"] is True
    assert missing["candidates"][0]["scoring_status"] == "unverifiable"
    # No silent +1 or -1 frame repair.
    assert missing["truth_interval"] == [16, 20]


def test_every_evidence_anchor_is_checked_not_only_endpoints():
    result = prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32]))
    row = assess_case(result, truth(anchors=[0, 5, 12, 20, 32]))
    assert row["frame_alignment"]["missing_anchors"] == [5]
    assert row["hit"] is None


def test_no_candidate_has_no_fabricated_distance():
    row = assess_case(prediction(readings(23, [0, 6, 12, 20])), truth())
    assert row["hit"] is False
    assert row["candidate_count"] == 0
    assert row["nearest_candidate_distance_frames"] is None
    assert row["truth_interval_width_frames"] == 8


def test_diagnosis_distinguishes_short_confusion_run_from_missing_read_coverage():
    noisy = prediction(
        readings(23, [0, 6, 12]) + readings(24, [20, 21, 22]) + readings(30, [30, 36, 42])
    )
    assert noisy["split_rescue"] == []
    assert diagnose(noisy, truth((12, 30)))["category"] == "数字混淆"
    sparse = prediction(readings(23, [0, 6, 12]) + readings(30, [200, 206, 212]))
    assert diagnose(sparse, truth((12, 200)))["category"] == "无稳定读数"
    assert diagnose(sparse, truth((13, 200)))["category"] == "窗口不在采样"
    clear = prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32]))
    assert diagnose(clear, truth()) is None


def summary_rows(hits=0):
    return [
        {
            "case": f"{d}:{s}",
            "kind": kind,
            "hit": i < hits if kind == "number_switch" else None,
            "truth_interval_width_frames": 12 if kind == "number_switch" else None,
            "frame_alignment": {"status": "verified"},
            "candidate_count": 0,
            "false_positive_count": 0,
        }
        for i, (d, s, kind) in enumerate(SCOPE)
    ]


@pytest.mark.parametrize(
    ("hits", "fp", "conclusion"),
    [
        (0, 0, "机制不可用"),
        (1, 0, "机制不可用"),
        (2, 0, "机制可用"),
        (3, 0, "机制可用"),
        (2, 1, "机制不可用"),
        (3, 1, "机制不可用"),
    ],
)
def test_fixed_denominator_and_preregistered_decision(hits, fp, conclusion):
    rows = summary_rows(hits)
    rows[-1]["false_positive_count"] = fp
    result = summarize(rows)
    assert result["hits"] == hits
    assert result["recall_denominator"] == 3
    assert result["recall"] == hits / 3
    assert len(result["interval_widths_frames"]) == 3
    assert result["conclusion"] == conclusion


def test_role_is_separate_and_fps_count_candidates_not_cases():
    rows = summary_rows()
    rows[2]["false_positive_count"] = 2
    rows[3]["candidate_count"] = 8
    rows[4]["false_positive_count"] = 1
    rows[5]["false_positive_count"] = 6
    rows[6]["false_positive_count"] = 2
    rows[0]["hit"] = None
    rows[0]["frame_alignment"]["status"] = "unverifiable"
    result = summarize(rows)
    assert result["hits"] == 0
    assert result["recall_denominator"] == 3
    assert result["role_candidate_count"] == 8
    assert result["false_positive_candidates"] == 11
    assert result["false_positive_cases"] == 4
    assert result["false_positive_breakdown"] == {"outside_truth": 2, "negative": 1, "controls": 8}
    assert result["unverifiable_number_cases"] == ["LAL:3_3_0"]
    with pytest.raises(ValueError, match="all seven"):
        summarize(rows[1:])
    role = assess_case(
        prediction(readings(23, [0, 6, 12]) + readings(30, [20, 26, 32])),
        truth(kind="role_switch"),
    )
    assert role["hit"] is None
    assert role["candidate_count"] == 1
    assert role["false_positive_count"] == 0


def make_bundle(tmp_path):
    records, entries, track_rows = [], {}, []
    for dataset, sid, kind in SCOPE:
        offset = int(sid.split("_")[-1])
        sequence = readings(23, [offset, offset + 6, offset + 12])
        sequence += readings(
            30 if kind in ("number_switch", "role_switch") else 23,
            [offset + 20, offset + 26, offset + 32],
        )
        entries[sid] = [
            {"frame_idx": r.frame, "number": r.number, "number_confidence": r.confidence}
            for r in sequence
        ]
        numbers = {}
        for number in {r.number for r in sequence}:
            support = [r.frame for r in sequence if r.number == number]
            numbers[str(number)] = {
                "frames": len(support),
                "first_frame": min(support),
                "last_frame": max(support),
                "max_confidence": 0.95,
                "after": 999999,
            }
        clip, track, _ = map(int, sid.split("_"))
        track_rows.append(
            {
                "dataset": {"LAL": "LAL_MIN", "GSW": "GSW_HOU"}[dataset],
                "entity_id": f"{clip}_T{track}",
                "numbers": json.dumps(numbers),
                "classes": "DO NOT USE",
                "suspected_switches": "DO NOT USE",
            }
        )
        if kind == "control":
            continue
        negative = kind == "negative_switch"
        records.append(
            {
                "dataset": dataset,
                "source_segment": sid,
                "kind": kind,
                "old_label": "23",
                "new_label": "30",
                "last_old_frame": None if negative else offset + 12,
                "first_new_frame": None if negative else offset + 20,
                "interval_kind": "unconfirmed" if negative else "confirmed",
                "evidence_crops": [
                    {
                        "frame": r.frame,
                        "side": "negative" if negative else "old" if i < 3 else "new",
                        "path": "never-open-this-image.png",
                    }
                    for i, r in enumerate(sequence)
                ],
            }
        )
    db = make_database(tmp_path, entries)
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(json.dumps({"schema": "ocr-visual-switch-truth-v1", "switches": records}))
    tracks_path = tmp_path / "tracks.csv"
    with tracks_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(track_rows[0]))
        writer.writeheader()
        writer.writerows(track_rows)
    return db, truth_path, tracks_path


def test_track_aggregates_are_read_only_crosschecks_never_extra_votes(tmp_path):
    _, _, tracks_path = make_bundle(tmp_path)
    tracks = load_track_reads(tracks_path)
    raw = tracks[("LAL_MIN", "3_T3")]["23"]
    assert set(raw) == {"frames", "first_frame", "last_frame", "max_confidence"}
    sequence = readings(23, [0, 6, 12])
    check_track_scope("LAL", "3_3_0", sequence, tracks)
    assert prediction(sequence)["split_rescue"] == []
    tracks[("LAL_MIN", "3_T3")]["23"]["frames"] = 2
    with pytest.raises(ValueError, match="contradicts"):
        check_track_scope("LAL", "3_3_0", sequence, tracks)


@pytest.mark.parametrize("violation", ["schema", "one_anchor", "negative_interval", "missing_case"])
def test_truth_schema_and_five_case_scope_cannot_change(tmp_path, violation):
    _, truth_path, _ = make_bundle(tmp_path)
    payload = json.loads(truth_path.read_text())
    if violation == "schema":
        payload["schema"] = "wrong"
    elif violation == "one_anchor":
        payload["switches"][0]["evidence_crops"] = payload["switches"][0]["evidence_crops"][2:]
    elif violation == "negative_interval":
        payload["switches"][-1]["last_old_frame"] = 1
    else:
        payload["switches"].pop()
    truth_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_visual_truth(truth_path)


def test_end_to_end_frozen_predictions_outputs_and_no_historical_overwrite(tmp_path):
    db, truth_path, tracks_path = make_bundle(tmp_path)
    before = {p: sha256(p) for p in (db, truth_path, tracks_path)}
    result = run_benchmark(truth_path, tracks_path, {"LAL": db, "GSW": db})
    summary = result["arms"]["split_rescue"]["summary"]
    assert summary["hits"] == 3
    assert summary["false_positive_candidates"] == 0
    assert summary["role_candidate_count"] == 1
    assert result["inputs_unchanged"]
    assert all(sha256(p) == digest for p, digest in before.items())
    assert result["constraints"]["truth_loaded_after_prediction_freeze"]
    out = tmp_path / "output"
    write_outputs(result, out)
    report = (out / "report.md").read_text()
    assert report.startswith(RULES + "\n")
    assert json.loads((out / "results.json").read_text())["preregistered_rules"] == RULES
    assert "命中 3/3；真值区间宽度" in report
    assert "N/A（无候选）" not in report  # all three fixture positives have a proposal
    write_outputs(result, out)
    changed = {**result, "input_sha256": {"changed": "changed"}}
    with pytest.raises(FileExistsError):
        write_outputs(changed, out)
    assert (out / "report.md").read_text() == render_report(result)


def test_missing_anchor_report_keeps_case_and_three_denominator(tmp_path):
    db, truth_path, tracks_path = make_bundle(tmp_path)
    # Remove an interior evidence anchor, keeping both bracket endpoints available.
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT payload_json FROM workflow_operations WHERE request_id=?",
            ("segment-consistency:3_3_0",),
        ).fetchone()
        payload = json.loads(row[0])
        frames = payload["segment_consistency"]["evidence"]["frames"]
        payload["segment_consistency"]["evidence"]["frames"] = [
            f for f in frames if f["frame_idx"] != 6
        ]
        conn.execute(
            "UPDATE workflow_operations SET payload_json=? WHERE request_id=?",
            (json.dumps(payload), "segment-consistency:3_3_0"),
        )
    result = run_benchmark(truth_path, tracks_path, {"LAL": db, "GSW": db})
    summary = result["arms"]["split_rescue"]["summary"]
    assert summary["hits"] == 2
    assert summary["recall_denominator"] == 3
    assert summary["unverifiable_number_cases"] == ["LAL:3_3_0"]
    report = render_report(result)
    assert "F6=unverifiable" in report
    assert "本次所有真值锚点均有审计帧" not in report
