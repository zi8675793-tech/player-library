"""Tests for the L1 label audit."""

from __future__ import annotations

from scripts.audit_l1_semantics import build_summary, track_id


def _row(
    segment_id: str,
    *,
    role: str = "player",
    team: str = "TEAM_A",
    on_court: str = "on_court",
    duration: float = 1.0,
    role_p: float = 0.85,
    team_p: float = 0.95,
) -> dict[str, str]:
    return {
        "segment_id": segment_id,
        "video_id": segment_id.split("_")[0],
        "start_s": "0",
        "end_s": str(duration),
        "duration_s": str(duration),
        "role": role,
        "role_p": str(role_p),
        "role_state": "probable",
        "team": team,
        "team_p": str(team_p),
        "team_state": "probable",
        "on_court": on_court,
        "reason": "",
    }


def test_track_id_parses_video_track_segment():
    assert track_id("100_10_216") == "10"
    assert track_id("bad") == "0"


def test_summary_flags_mixed_track_and_missing_coverage():
    l1a = [
        _row("1_0_0", role="referee"),
        _row("1_0_1", role="player"),
        _row("1_1_0", role="player", team="TEAM_B"),
    ]
    l1b = [
        _row("1_0_0", role="unknown"),  # referee segment smoothed away on a player track
        _row("1_0_1", role="player"),
        _row("1_1_0", role="player", team="TEAM_B", on_court="off_court"),
    ]
    summary = build_summary(l1a, l1b)
    assert summary["segments_l1a"] == 3
    assert summary["segments_l1b"] == 3
    assert summary["videos"] == 1
    assert summary["videos_with_both_teams"] == 1
    assert summary["videos_with_referee"] == 0
    assert summary["referee_tracks"] == 0
    assert summary["player_off_court_segments"] == 1
    assert summary["track_role_purity"]["mixed_tracks"] == 1
    checks = {item["check"]: item for item in summary["checks"]}
    assert checks["referee_clip_coverage"]["status"] == "warn"
    assert checks["player_off_court_segments"]["status"] == "warn"
    assert checks["referee_identity_count_3pm1"]["status"] == "not_evaluated"


def test_summary_keeps_referee_coverage_when_track_is_referee():
    l1a = [_row("1_0_0", role="referee"), _row("1_0_1", role="referee")]
    l1b = [_row("1_0_0", role="referee"), _row("1_0_1", role="referee")]
    summary = build_summary(l1a, l1b)
    assert summary["videos_with_referee"] == 1
    assert summary["referee_tracks"] == 1
    assert summary["referee_tracks_per_clip_median"] == 1
