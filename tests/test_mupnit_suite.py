"""Tests for Module 1: Generalized MuPNIT suite evaluator and two-stage L2 gate."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from app.evaluation.mupnit_suite import prepare_mupnit_suite, score_mupnit_suite


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mupnit_suite_prepare_and_score_supports_task4_layout(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    game, seq, clip = "0021800938", "0021800938-64", "35"
    track_dir = inputs / game / "track" / clip
    track_dir.mkdir(parents=True)
    raw_rows = [
        {"frame_idx": 0, "track_id": 1, "bbox_xyxy": [0, 0, 10, 10]},
        {"frame_idx": 1, "track_id": 2, "bbox_xyxy": [20, 0, 30, 10]},
    ]
    raw_file = track_dir / "tracks.jsonl"
    raw_file.write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")
    (inputs / game / "machine-freeze.json").write_text(
        json.dumps({"track/35/tracks.jsonl": _sha(raw_file)}), encoding="utf-8"
    )
    clip_plan = tmp_path / "clip-plan.json"
    clip_plan.write_text(
        json.dumps(
            [{"game": game, "sequence": seq, "clip": clip, "source_start": 0, "frame_count": 2}]
        ),
        encoding="utf-8",
    )
    truth_txt = "1,10,0,0,10,10,1,1,1\n2,20,20,0,10,10,1,1,1\n"
    receipts = tmp_path / "truth-receipts.json"
    receipts.write_text(
        json.dumps({seq: hashlib.sha256(truth_txt.encode("utf-8")).hexdigest()}), encoding="utf-8"
    )

    # Task 4 style run dir: <run>/<game>/player-library.sqlite3 (decisions table, no legacy gallery/)
    run_dir = tmp_path / "l2g_run"
    game_dir = run_dir / game
    game_dir.mkdir(parents=True)
    db_path = game_dir / "player-library.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE matches (match_id TEXT PRIMARY KEY, revision INTEGER);
        CREATE TABLE dual_stream_segments (
            match_id TEXT, segment_id TEXT, segment_json TEXT
        );
        CREATE TABLE dual_stream_decisions (
            match_id TEXT, segment_id TEXT, revision INTEGER, json TEXT
        );
        CREATE TABLE dual_stream_segment_metadata (
            match_id TEXT, segment_id TEXT, revision INTEGER, role TEXT, team TEXT, is_transition INTEGER
        );
        """
    )
    conn.execute("INSERT INTO matches VALUES (?, 1)", (game,))
    for idx, row in enumerate(raw_rows):
        sid = f"{clip}_{row['track_id']}_0"
        seg = {
            "observations": [
                {
                    "video_id": clip,
                    "frame_idx": row["frame_idx"],
                    "bbox_xyxy": row["bbox_xyxy"],
                    "local_track_id": row["track_id"],
                }
            ]
        }
        conn.execute(
            "INSERT INTO dual_stream_segments VALUES (?,?,?)", (game, sid, json.dumps(seg))
        )
        conn.execute(
            "INSERT INTO dual_stream_decisions VALUES (?,?,1,?)",
            (game, sid, json.dumps({"outcome": "matched_existing", "target_player_id": f"p{idx}"})),
        )
        conn.execute(
            "INSERT INTO dual_stream_segment_metadata VALUES (?,?,1,'player','TEAM_A',0)",
            (game, sid),
        )
    conn.commit()
    conn.close()
    (game_dir / "machine-checks.json").write_text(
        json.dumps({"all_passed": True}), encoding="utf-8"
    )

    prepared = tmp_path / "prepared"
    pin = prepare_mupnit_suite(
        clip_plan_path=clip_plan,
        runs={"l2g": run_dir},
        out_dir=prepared,
        inputs_root=inputs,
        truth_receipts_json=receipts,
        enable_audit_hook=False,
    )
    vault = tmp_path / "evaluation-vault"
    (vault / seq).mkdir(parents=True)
    (vault / seq / "gt.txt").write_text(truth_txt, encoding="utf-8")

    scored = score_mupnit_suite(
        prepared_dir=prepared,
        expected_freeze_sha256=pin,
        vault_dir=vault,
        out_dir=tmp_path / "scores",
    )
    m = scored["metrics"][f"l2g/{game}/0.5/all_profiles"]
    assert m["correct_archive_coverage"] == 1.0
    assert m["archive_precision"] == 1.0
    assert scored["pooled"]["l2g/pooled/0.5/all_profiles"]["correct_archive_coverage"] == 1.0
    assert scored["hard_conflicts"][f"l2g/{game}"]["all_passed"] is True


def test_two_stage_l2_gate_separates_candidate_and_arbiter_recall(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "positives": [
                    {"game": "g1", "segment_id": "1_0_0", "end": 100},  # zero candidate
                    {"game": "g1", "segment_id": "1_1_0", "end": 100},  # candidate + accepted
                    {"game": "g1", "segment_id": "1_2_0", "end": 100},  # candidate + pending
                ],
                "negatives": [
                    {"game": "g1", "segment_id": "1_3_0", "end": 100},  # clean
                    {"game": "g1", "segment_id": "1_4_0", "end": 100},  # excluded by audit
                ],
            }
        ),
        encoding="utf-8",
    )
    games_root = tmp_path / "games"
    (games_root / "g1").mkdir(parents=True)
    (games_root / "g1" / "input-1.json").write_text(
        json.dumps(
            {
                "track_splits": [
                    {"track_id": 0, "change_points": []},
                    {
                        "track_id": 1,
                        "change_points": [
                            {
                                "transition_start": 40,
                                "transition_end": 42,
                                "d_cross": 0.4,
                                "left_number": 5,
                                "right_number": 10,
                                "ocr_support": 3,
                                "left_number_source": 1.0,
                                "right_number_source": 1.0,
                                "reason": "number_timeline",
                            }
                        ],
                    },
                    {
                        "track_id": 2,
                        "change_points": [
                            {
                                "transition_start": 40,
                                "transition_end": 45,
                                "d_cross": 0.4,
                                "left_number": None,
                                "right_number": None,
                                "ocr_support": 0,
                                "reason": "appearance_shift",
                            }
                        ],
                    },
                    {"track_id": 3, "change_points": []},
                    {"track_id": 4, "change_points": []},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "gate_out"
    subprocess.run(
        [
            sys.executable,
            "scripts/eval_l2_physical_gate.py",
            "--manifest",
            str(manifest),
            "--games-root",
            str(games_root),
            "--out",
            str(out),
            "--boundary-margin",
            "15",
            "--exclude-segment",
            "1_4_0",
        ],
        check=True,
        capture_output=True,
    )
    summary = json.loads((out / "gate.json").read_text(encoding="utf-8"))
    assert summary["negative_n"] == 1
    assert summary["stage1_candidate_generation"]["candidate_tp"] == 2
    assert summary["stage1_candidate_generation"]["zero_candidate_misses"] == ["1_0_0"]
    assert summary["stage2_arbitration"]["tp"] == 1
    assert summary["stage2_arbitration"]["arbiter_conditional_recall"] == 0.5
    assert [m["segment_id"] for m in summary["stage2_arbitration"]["arbiter_misses"]] == ["1_2_0"]
