"""MuPNIT must penalize missed players and distinguish merging from fragmentation."""

import json

import pytest

from app.evaluation.mupnit import match_boxes, read_gt, score_clusters, verify_files


def test_mupnit_gt_ids_are_global_and_frames_are_one_based(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,211,10,20,30,40,1,1,1\n2,211,11,20,30,40,1,1,1\n")
    rows = read_gt(path)
    assert rows[0] == {"frame_idx": 0, "gt": "211", "bbox": [10.0, 20.0, 40.0, 60.0]}
    assert rows[1]["frame_idx"] == 1


def test_geometry_correspondence_is_one_to_one_and_thresholded():
    boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [30, 30, 40, 40]]
    assert len(match_boxes(boxes, [[0, 0, 10, 10]], 0.5)) == 1
    assert match_boxes([[0, 0, 1, 1]], [[10, 10, 11, 11]], 0.5) == []


def test_merging_is_not_hidden_by_majority_or_machine_assignment_coverage():
    rows = [{"gt": g, "profiles": ["p"]} for g in ["a", "a", "a", "b"]]
    result = score_clusters(rows, {"a": 3, "b": 3})
    assert result["matched_archive_observations"] == 4
    assert result["majority_contaminating_observations"] == 1
    assert result["strict_mixed_profiles"] == 1
    assert result["one_to_one_correct_observations"] == 3
    assert result["correct_archive_coverage"] == 0.5
    assert result["archive_precision"] == 0.75
    assert result["false_merge_pairs"] == 3


def test_fragmented_pure_profiles_have_zero_mixing_but_lower_correct_coverage():
    result = score_clusters(
        [{"gt": "a", "profiles": ["p"]}, {"gt": "a", "profiles": ["q"]}], {"a": 4}
    )
    assert result["strict_mixed_profiles"] == 0
    assert result["fragmented_gt_identities"] == 1
    assert result["extra_profiles_for_known_identities"] == 1
    assert result["correct_archive_coverage"] == 0.25


def test_abstaining_does_not_raise_coverage_and_unmatched_outputs_reduce_precision():
    result = score_clusters(
        [
            {"gt": "a", "profiles": []},
            {"gt": "b", "profiles": ["p"]},
            {"gt": None, "profiles": ["p"]},
        ],
        {"a": 2, "b": 2},
    )
    assert result["raw_detection_coverage"] == 0.5
    assert result["archive_coverage"] == 0.25
    assert result["correct_archive_coverage"] == 0.25
    assert result["archive_precision"] == 0.5
    assert result["output_without_gt_match"] == 1


def test_duplicate_assignment_is_reported_without_double_counting_coverage():
    result = score_clusters([{"gt": "a", "profiles": ["p", "q"]}], {"a": 1})
    assert result["multiple_profile_detections"] == 1
    assert result["archive_coverage"] == 1
    assert result["correct_archive_coverage"] == 1
    assert result["archive_precision"] == 0.5


def test_absent_outputs_keep_fixed_truth_denominator():
    result = score_clusters([], {"a": 12})
    assert result["truth_observations"] == 12
    assert result["correct_archive_coverage"] == 0
    assert result["archive_precision"] is None


def test_freeze_verifier_rejects_changed_artifact_or_path_escape(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"a": 1}))
    import hashlib

    files = {"x.json": hashlib.sha256(path.read_bytes()).hexdigest()}
    verify_files(tmp_path, files)
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_files(tmp_path, files)
    with pytest.raises(ValueError, match="escapes"):
        verify_files(tmp_path, {"../outside": "x"})


def test_complete_firewall_prepare_then_external_pin_score(tmp_path):
    """A real subprocess checks labels stay out of preparation and bad pins fail first."""
    import hashlib
    import sqlite3
    import subprocess
    import sys

    root, outputs = tmp_path / "inputs-root", tmp_path / "outputs"
    game, sequence, clip = "game", "0021600457", "1"
    track = root / "inputs" / game / "track" / clip
    track.mkdir(parents=True)
    rows = [dict(frame_idx=i, track_id=1, bbox_xyxy=[i * 20, 0, i * 20 + 10, 10]) for i in range(2)]
    raw = track / "tracks.jsonl"
    raw.write_text(
        json.dumps({**rows[0], "track_id": 2})
        + "\n"
        + "".join(json.dumps(row) + "\n" for row in rows)
    )
    machine = root / "inputs" / game / "machine-freeze.json"
    machine.write_text(
        json.dumps({"track/1/tracks.jsonl": hashlib.sha256(raw.read_bytes()).hexdigest()})
    )
    (root / "clip-plan.json").write_text(
        json.dumps([dict(game=game, sequence=sequence, clip=clip, source_start=0, frame_count=2)])
    )
    original_truth = "1,1,0,0,10,10,1,1,1\n2,2,20,0,10,10,1,1,1\n"
    (root / "acquisition-index.jsonl").write_text(
        json.dumps(
            {
                "kind": "gt",
                "path": f"evaluation-vault/{sequence}/gt.txt",
                "sha256": hashlib.sha256(original_truth.encode()).hexdigest(),
            }
        )
        + "\n"
    )
    for model, profiles in [
        ("osnet_easyocr", ["p", "p"]),
        ("vit_easyocr", ["p", "q"]),
        ("vit_parseq", [None, None]),
    ]:
        run = outputs / model / game
        gallery = run / "gallery"
        gallery.mkdir(parents=True)
        conn = sqlite3.connect(gallery / "player-library.sqlite3")
        conn.execute(
            "CREATE TABLE dual_stream_segments (segment_id TEXT, segment_json TEXT, match_id TEXT)"
        )
        predictions = []
        for i, row in enumerate(rows):
            sid = str(i)
            segment = dict(
                observations=[
                    dict(video_id=clip, frame_idx=i, bbox_xyxy=row["bbox_xyxy"], local_track_id=1)
                ]
            )
            conn.execute(
                "INSERT INTO dual_stream_segments VALUES (?,?,?)", (sid, json.dumps(segment), game)
            )
            predictions.append(dict(segment_id=sid, player_id=profiles[i], role="player"))
        conn.commit()
        conn.close()
        (gallery / "summary.json").write_text("{}")
        (gallery / "predictions.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in predictions)
        )
        manifest = gallery / "artifact-hashes.json"
        manifest.write_text(
            json.dumps(
                {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in gallery.iterdir()}
            )
        )
        (run / "FROZEN.json").write_text(
            json.dumps(
                dict(
                    gallery_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    machine_manifest_sha256=hashlib.sha256(machine.read_bytes()).hexdigest(),
                )
            )
        )
    prepared = tmp_path / "prepared"
    command = [sys.executable, "-m", "scripts.mupnit_evaluation"]
    subprocess.run(
        command
        + ["prepare", "--root", str(root), "--outputs", str(outputs), "--out", str(prepared)],
        check=True,
        capture_output=True,
    )
    # The answer directory is created only AFTER all predictions and geometry freeze.
    vault = tmp_path / "evaluation-vault"
    (vault / sequence).mkdir(parents=True)
    (vault / sequence / "gt.txt").write_text(original_truth)
    score = command + [
        "score",
        "--prepared",
        str(prepared),
        "--vault",
        str(vault),
        "--out",
        str(tmp_path / "scores"),
    ]
    rejected = subprocess.run(score + ["--freeze-sha256", "wrong"], capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "External machine freeze hash mismatch" in rejected.stderr
    pin = hashlib.sha256((prepared / "machine-freeze.json").read_bytes()).hexdigest()
    subprocess.run(score + ["--freeze-sha256", pin], check=True, capture_output=True)
    metrics = json.loads((tmp_path / "scores" / "summary.json").read_text())["metrics"]
    assert metrics["osnet_easyocr/game/0.5/all_profiles"]["correct_archive_coverage"] == 0.5
    assert metrics["vit_easyocr/game/0.5/all_profiles"]["correct_archive_coverage"] == 1
    assert metrics["vit_parseq/game/0.5/all_profiles"]["correct_archive_coverage"] == 0


def test_preparation_firewall_denies_label_symlink(tmp_path):
    import subprocess
    import sys

    vault = tmp_path / "evaluation-vault"
    vault.mkdir()
    secret = vault / "gt.txt"
    secret.write_text("human answer")
    alias = tmp_path / "ordinary-input.txt"
    alias.symlink_to(secret)
    program = "import sys; from scripts.mupnit_evaluation import deny_truth; sys.addaudithook(deny_truth); open(sys.argv[1]).read()"
    result = subprocess.run(
        [sys.executable, "-c", program, str(alias)], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Truth must remain closed" in result.stderr
