"""Independent single-player timeline acceptance, including failure receipts."""

import json

import pytest

from app.evaluation.golden_freeze import sha
from app.evaluation.player_timeline import score_frozen_player_timeline


def observation(frame, track="a"):
    return {"clip_id": "clip", "frame_idx": frame, "track_id": track}


def truth_event(key, frame, *, target=True, track="a"):
    return {
        "event_key": key,
        "subject": observation(frame, track) if frame is not None else None,
        "event_type": "made_shot",
        "game_time_ms": 1000 + (frame or 0) * 100,
        "belongs_to_target": target,
    }


def prediction(event, *, on_timeline=True, **changes):
    row = event | {"on_timeline": on_timeline} | changes
    del row["belongs_to_target"]
    return row


def payloads():
    scope = {
        "match_id": "match",
        "target": "MIN:27",
        "clips": {"clip": {"fps": 10, "frame_count": 10}},
    }
    matched = truth_event("made", 3)
    wrong_time = truth_event("late", 5)
    other = truth_event("other", 6, target=False, track="b")
    wrong_subject = truth_event("wrong-subject", 7)
    missed = truth_event("not-detected", None)
    truth = scope | {
        "visibility": [
            {"clip_id": "clip", "start_frame": 0, "end_frame": 2, "track_ids": ["a"]},
            {"clip_id": "clip", "start_frame": 2, "end_frame": 3, "track_ids": []},
            {"clip_id": "clip", "start_frame": 3, "end_frame": 6, "track_ids": ["a"]},
            {"clip_id": "clip", "start_frame": 7, "end_frame": 8, "track_ids": ["a"]},
        ],
        "unreviewable": [{"clip_id": "clip", "start_frame": 9, "end_frame": 10}],
        "events": [matched, wrong_time, other, wrong_subject, missed],
    }
    predictions = scope | {
        "time_tolerance_ms": 50,
        "observations": [observation(0), observation(0, "b"), observation(1), observation(9)],
        "events": [
            prediction(matched),
            prediction(matched),
            prediction(wrong_time, game_time_ms=1100),
            prediction(other, on_timeline=True),
            prediction(wrong_subject, subject=observation(7, "b")),
        ],
    }
    return predictions, truth


def write_inputs(tmp_path, predictions, truth):
    machine_path, truth_path = tmp_path / "frozen-machine.json", tmp_path / "frozen-review.json"
    machine_path.write_text(json.dumps(predictions))
    truth_path.write_text(json.dumps(truth))
    return machine_path, sha(machine_path), truth_path, sha(truth_path)


def test_scores_coverage_mixing_subjects_and_timeline(tmp_path):
    out = tmp_path / "report.json"
    result = score_frozen_player_timeline(
        *write_inputs(tmp_path, *payloads()), out, include_events=True
    )

    assert result["tracking"] == {
        "visible_seconds": 0.7,
        "correct_seconds": 0.2,
        "missed_visible_seconds": 0.5,
        "mixed_seconds": 0.1,
        "mixed_and_correct_seconds": 0.1,
        "unreviewable_output_seconds": 0.1,
        "reviewed_output_seconds": 0.2,
        "coverage": pytest.approx(2 / 7),
        "mixed_share_of_reviewed_output": 0.5,
    }
    assert result["event_subjects"] == {
        "target_events": 4,
        "correctly_linked_target_events": 2,
        "unlinked_target_event_keys": ["not-detected", "wrong-subject"],
        "coverage": 0.5,
    }
    timeline = result["timeline"]
    assert timeline["coverage"] == 0.25
    assert timeline["precision"] == 0.2
    assert timeline["missed_target_event_keys"] == ["not-detected"]
    assert timeline["incorrect_target_event_keys"] == ["late", "wrong-subject"]
    assert timeline["duplicate_rows"] == timeline["out_of_order_steps"] == 1
    assert timeline["error_counts"] == {
        "duplicate_correct_event": 1,
        "other_person_event": 1,
        "wrong_or_missing_subject": 1,
        "wrong_or_missing_time": 1,
    }
    assert json.loads(out.read_text()) == result


def test_prediction_hash_must_pass_before_truth_is_opened(tmp_path):
    machine, digest, truth, truth_digest = write_inputs(tmp_path, *payloads())
    machine.write_text("null")
    truth.unlink()
    with pytest.raises(ValueError, match="predictions hash mismatch"):
        score_frozen_player_timeline(machine, digest, truth, truth_digest, tmp_path / "out.json")


def test_scope_and_canonical_truth_event_must_be_unambiguous(tmp_path):
    predictions, truth = payloads()
    out = tmp_path / "report.json"
    with pytest.raises(ValueError, match="agree on match, target and clip scope"):
        score_frozen_player_timeline(
            *write_inputs(tmp_path, predictions | {"clips": {}}, truth), out, include_events=True
        )
    truth["events"].append(truth["events"][0])
    with pytest.raises(ValueError, match="Duplicate canonical event keys"):
        score_frozen_player_timeline(
            *write_inputs(tmp_path, predictions, truth), out, include_events=True
        )


def test_unavailable_denominators_and_existing_report(tmp_path):
    predictions, truth = payloads()
    out = tmp_path / "report.json"
    paths = write_inputs(
        tmp_path,
        predictions | {"observations": [], "events": []},
        truth | {"visibility": [], "events": []},
    )
    report = score_frozen_player_timeline(*paths, out, include_events=True)
    assert report["tracking"]["coverage"] is None
    assert report["event_subjects"]["coverage"] is None
    assert report["timeline"]["coverage"] is report["timeline"]["precision"] is None
    with pytest.raises(FileExistsError):
        score_frozen_player_timeline(*paths, out, include_events=True)


def test_default_runs_tracking_without_event_data(tmp_path):
    predictions, truth = payloads()
    del predictions["events"], predictions["time_tolerance_ms"], truth["events"]
    report = score_frozen_player_timeline(
        *write_inputs(tmp_path, predictions, truth), tmp_path / "report.json"
    )
    assert report["tracking"]["coverage"] == pytest.approx(2 / 7)
    assert report["tracking"]["mixed_seconds"] == 0.1
    assert {"event_subjects", "timeline"}.isdisjoint(report)
