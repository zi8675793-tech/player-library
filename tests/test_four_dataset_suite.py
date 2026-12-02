"""Tests for Module 4: unified four-dataset evaluation aggregator."""

from __future__ import annotations

from app.evaluation.four_dataset_suite import build_four_dataset_report, render_markdown_report


def _sample_purity(match_id: str, seg_rate: float, obs_purity: float, conflicts_ok: bool = True):
    return {
        "corpus": {
            "match_id": match_id,
            "segments": 100,
            "assigned_segments": int(100 * seg_rate),
            "segment_assignment_rate": seg_rate,
            "observations": 1000,
            "assigned_observations": int(1000 * seg_rate),
            "observation_assignment_rate": seg_rate,
            "active_profiles": 20,
            "database_sha256": "abc",
        },
        "labeled_segment_level": {
            "labeled_tracks": 20,
            "labeled_coverage": seg_rate,
            "purity": obs_purity,
            "one_to_one_accuracy": obs_purity,
            "one_to_one_recall_against_labeled": seg_rate * obs_purity,
            "strict_mixed_profiles": 0,
            "extra_profiles": 0,
            "mixed_pairs": 0,
            "split_pairs": 0,
        },
        "labeled_observation_level": {
            "labeled_obs_coverage": seg_rate,
            "purity": obs_purity,
            "one_to_one_accuracy": obs_purity,
            "one_to_one_obs_recall_against_labeled": seg_rate * obs_purity,
        },
        "hard_conflicts": {
            "all_passed": conflicts_ok,
            "counts": {"physical": 0 if conflicts_ok else 1, "number": 0, "role": 0, "team": 0},
        },
    }


def test_four_dataset_report_flags_incomplete_okc_and_renders_markdown() -> None:
    mupnit = {
        "machine_freeze_sha256": "deadbeef",
        "games": ["0021600457", "0021800938", "0022100735", "0042100404", "0042200115"],
        "metrics": {
            f"l2g/{g}/0.5/all_profiles": {
                "truth_observations": 100,
                "archive_coverage": 0.7,
                "correct_archive_coverage": 0.65,
                "archive_precision": 0.93,
                "majority_contamination_rate": 0.02,
                "strict_mixed_profiles": 1,
                "fragmented_gt_identities": 1,
                "extra_profiles_for_known_identities": 1,
            }
            for g in ["0021600457", "0021800938", "0022100735", "0042100404", "0042200115"]
        },
        "pooled": {
            "l2g/pooled/0.5/all_profiles": {
                "games": 5,
                "truth_observations": 500,
                "archive_coverage": 0.7,
                "correct_archive_coverage": 0.65,
                "archive_precision": 0.93,
                "majority_contamination_rate": 0.02,
            }
        },
        "hard_conflicts": {
            f"l2g/{g}": {"all_passed": True}
            for g in ["0021600457", "0021800938", "0022100735", "0042100404", "0042200115"]
        },
    }
    report = build_four_dataset_report(
        title="Test Four-Dataset",
        test10_purity=_sample_purity("20250501_LAL_MIN", 0.66, 0.85),
        lal_purity=_sample_purity("20250501_LAL_MIN", 0.50, 0.90),
        lal_observed_clips=162,
        okc_purity=_sample_purity("20250506_OKC_DEN", 0.47, 0.94),
        okc_observed_clips=80,
        mupnit_summary=mupnit,
        mupnit_run_name="l2g",
    )
    assert report["datasets"]["test10"]["status"] == "PASS"
    assert report["datasets"]["lal_min_162"]["status"] == "PASS"
    assert report["datasets"]["okc_den_224"]["status"] == "BLOCKED"
    assert report["datasets"]["mupnit_5games"]["status"] == "PASS"
    assert report["ready_datasets"] == 3
    assert report["all_four_ready"] is False

    md = render_markdown_report(report)
    assert "0021600457" in md
    assert "BLOCKED" in md
    assert "incomplete clips (80/224)" in md
