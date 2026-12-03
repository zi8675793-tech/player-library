from dataclasses import replace

import pytest
from test_constraints_and_matching import feature, profile, segment

from app.identity.matching import IncrementalMatcher
from app.identity.numbered_recovery import recover_numbered_matches


def track(clip, track_id=1, start=0):
    return segment(clip, track_id, tuple(range(start, start + 10)))


def numbered(part, number=15, distance=0.0):
    item = feature(part, number=number, distance=distance)
    return replace(item, jersey=replace(item.jersey, votes={number: 2.85}))


def recover(
    parts,
    evidence,
    assignments,
    *,
    teams=None,
    roles=None,
    transitions=(),
    players=None,
    low_luminance_teams=None,
):
    matcher = IncrementalMatcher(
        teams={p.segment_id: "A" for p in parts} | (teams or {}),
        roles={p.segment_id: "player" for p in parts} | (roles or {}),
        transition_segments=transitions,
        low_luminance_teams=low_luminance_teams,
    )
    return recover_numbered_matches(
        parts,
        {item.segment_id: item for item in evidence},
        [profile(player_id="p", number=15)] if players is None else players,
        assignments,
        matcher=matcher,
    )


def test_two_numbered_tracks_recover_a_pending_view_outside_active_prototypes():
    a, b, q = track("a"), track("b"), track("q")
    assignments = {a.segment_id: "p", b.segment_id: "p"}
    evidence = [numbered(a), numbered(b, distance=0.1), feature(q)]
    decisions = recover([a, b, q], evidence, assignments)
    assert list(decisions) == [q.segment_id]
    decision = decisions[q.segment_id]
    assert decision.target_player_id == "p"
    assert set(decision.evidence["witnesses"]) == {a.segment_id, b.segment_id}
    assert len(assignments) == 2


@pytest.mark.parametrize(
    "blocker",
    [
        "same_clip",
        "source_clip",
        "transition",
        "role",
        "team",
        "single_vote",
        "model",
        "number",
        "short",
        "quality",
        "noisy_vote",
    ],
)
def test_ambiguous_or_incompatible_evidence_stays_pending(blocker):
    a = track("a")
    b = track("a", 2, 20) if blocker == "same_clip" else track("b")
    q = track("a" if blocker == "source_clip" else "q", 3, 40)
    if blocker == "short":
        q = segment("q", 3, frames=(40,))
    qf = feature(
        q,
        model="other" if blocker == "model" else "synthetic-reid-v1",
        quality=0.1 if blocker == "quality" else 0.95,
    )
    if blocker == "number":
        qf = numbered(q, number=5)
    if blocker == "noisy_vote":
        qf = replace(qf, jersey=replace(numbered(q, number=5).jersey, number=None))
    bf = feature(b, number=15) if blocker == "single_vote" else numbered(b)
    decisions = recover(
        [a, b, q],
        [numbered(a), bf, qf],
        {a.segment_id: "p", b.segment_id: "p"},
        teams={q.segment_id: "B"} if blocker == "team" else {},
        roles={q.segment_id: "referee"} if blocker == "role" else {},
        transitions={q.segment_id} if blocker == "transition" else set(),
    )
    assert not decisions


def test_credible_same_team_competitor_keeps_query_pending():
    parts = [track(c) for c in "abcde"]
    a, b, c, d, q = parts
    owners = {a.segment_id: "p", b.segment_id: "p", c.segment_id: "other", d.segment_id: "other"}
    out = recover(
        parts,
        [numbered(a), numbered(b), numbered(c, 5), numbered(d, 5), feature(q)],
        owners,
        players=[profile(player_id="p", number=15), profile(player_id="other", number=5)],
    )
    assert not out


def test_existing_and_new_same_frame_assignments_are_exclusive_and_order_independent():
    a, b, q, r = track("a"), track("b"), track("q", 2), track("q", 3)
    parts = [a, b, q, r]
    evidence = [numbered(a), numbered(b), feature(q), feature(r, distance=0.02)]
    owners = {a.segment_id: "p", b.segment_id: "p"}
    assert list(recover(parts, evidence, owners)) == [q.segment_id]
    assert list(recover(parts[::-1], evidence[::-1], owners)) == [q.segment_id]
    assert not recover(parts, evidence, owners | {q.segment_id: "p"})


def test_only_independent_numbered_evidence_can_extend_the_gallery():
    a, b, q = track("a"), track("b"), track("q")
    assert not recover(
        [a, b, q], [numbered(a), feature(b), feature(q)], {a.segment_id: "p", b.segment_id: "p"}
    )


def test_trial_database_preserves_source_history_and_replay(tmp_path):
    from contextlib import closing

    from app.evaluation.golden_freeze import sha, write_json
    from app.identity.matching import DecisionOutcome, IncrementalDecision, IncrementalPlan
    from app.storage.database import connect, transaction
    from app.storage.dual_stream import (
        put_dual_stream_evidence,
        put_dual_stream_plan,
        read_dual_stream_snapshot,
    )
    from app.storage.repositories import Repository
    from scripts.recover_numbered_gallery import recover_gallery

    base = tmp_path / "source"
    base.mkdir()
    dbname = "player-library.sqlite3"
    parts = [track(c) for c in "abq"]
    a, b, q = (s.segment_id for s in parts)
    player = profile(player_id="p", number=15)
    matcher = IncrementalMatcher(
        roles={s.segment_id: "player" for s in parts}, teams={s.segment_id: "A" for s in parts}
    )
    with closing(connect(base / dbname)) as db, transaction(db):
        repo = Repository(db)
        repo.ensure_match("match")
        put_dual_stream_evidence(
            db,
            "match",
            parts,
            [numbered(parts[0]), numbered(parts[1]), feature(parts[2])],
            {sid: sid for sid in (a, b, q)},
        )
        decisions = (
            IncrementalDecision(a, DecisionOutcome.CREATED_NEW, None, 0, 1, {"new_player_id": "p"}),
            IncrementalDecision(b, DecisionOutcome.MATCHED_EXISTING, "p", 0, 1, {}),
            IncrementalDecision(q, DecisionOutcome.INSUFFICIENT, None, float("inf"), 0, {}),
        )
        p = IncrementalPlan("source", 0, 1, decisions, (player,), (), (q,))
        put_dual_stream_plan(db, "match", p, players=[player], matcher=matcher)
        repo.advance_revision("match", 0, actor="automatic", reason="source", changes={})
    base_hash = sha(base / dbname)
    write_json(base / "artifact-hashes.json", {dbname: base_hash})
    expected = sha(base / "artifact-hashes.json")
    trial = tmp_path / "trial"
    with pytest.raises(ValueError, match="No segments"):
        recover_gallery(base, "wrong", expected, trial)
    assert not trial.exists()
    summary = recover_gallery(base, "match", expected, trial)
    assert (summary["recovered_segments"], summary["revision"]) == (1, 2)
    assert sha(base / dbname) == base_hash
    with closing(connect(trial / dbname)) as db:
        assert read_dual_stream_snapshot(db, "match", revision=1).assignments == {a: "p", b: "p"}
        assert read_dual_stream_snapshot(db, "match").assignments == {a: "p", b: "p", q: "p"}
    replay = recover_gallery(
        trial, "match", sha(trial / "artifact-hashes.json"), tmp_path / "replay"
    )
    assert (replay["recovered_segments"], replay["revision"]) == (0, 2)
    with pytest.raises(FileExistsError):
        recover_gallery(base, "match", expected, trial)


def test_model_supplied_dark_team_blocks_high_confidence_margin_and_tightens_distance():
    a1, a2, b1, b2, q = track("a"), track("b"), track("c"), track("d"), track("q")
    owners = {
        a1.segment_id: "p10",
        a2.segment_id: "p10",
        b1.segment_id: "p0",
        b2.segment_id: "p0",
    }
    players = [profile(player_id="p10", number=10), profile(player_id="p0", number=0)]

    # 1. Unconfirmed MIN query at distance 0.21 (> 0.18 high_confidence_distance) must stay pending.
    far_min = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 10),
            numbered(a2, 10, distance=0.21),
            numbered(b1, 0, distance=0.30),
            numbered(b2, 0, distance=0.30),
            feature(q),
        ],
        owners,
        teams={s.segment_id: "MIN" for s in (a1, a2, b1, b2, q)},
        low_luminance_teams={"MIN"},
        players=players,
    )
    assert not far_min

    # 2. MIN query within 0.18 but margin 0.02 (< 0.04) cannot bypass via high_confidence_margin.
    low_margin_min = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 10, distance=0.14),
            numbered(a2, 10, distance=0.14),
            numbered(b1, 0, distance=0.16),
            numbered(b2, 0, distance=0.16),
            feature(q),
        ],
        owners,
        teams={s.segment_id: "MIN" for s in (a1, a2, b1, b2, q)},
        low_luminance_teams={"MIN"},
        players=players,
    )
    assert not low_margin_min

    # 3. MIN query within 0.18 and clear margin >= 0.04 still recovers cleanly.
    clear_min = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 10, distance=0.12),
            numbered(a2, 10, distance=0.14),
            numbered(b1, 0, distance=0.22),
            numbered(b2, 0, distance=0.22),
            feature(q),
        ],
        owners,
        teams={s.segment_id: "MIN" for s in (a1, a2, b1, b2, q)},
        low_luminance_teams={"MIN"},
        players=players,
    )
    assert clear_min[q.segment_id].target_player_id == "p10"


def test_isolated_single_digit_zero_against_ten_requires_full_margin_and_tight_distance():
    a1, a2, b1, b2, q = track("a"), track("b"), track("c"), track("d"), track("q")
    owners = {
        a1.segment_id: "p0",
        a2.segment_id: "p0",
        b1.segment_id: "p10",
        b2.segment_id: "p10",
    }
    players = [profile(player_id="p0", number=0), profile(player_id="p10", number=10)]
    lal_teams = {s.segment_id: "LAL" for s in (a1, a2, b1, b2, q)}

    # Unconfirmed single-frame '0' vote when team gallery contains '10':
    # Even on LAL, low margin (0.02 < 0.04) must NOT use high_confidence_margin.
    q_zero_vote = replace(
        feature(q),
        jersey=replace(feature(q, number=0).jersey, number=None, votes={0: 0.95}),
    )
    low_margin = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 0, distance=0.12),
            numbered(a2, 0, distance=0.12),
            numbered(b1, 10, distance=0.14),
            numbered(b2, 10, distance=0.14),
            q_zero_vote,
        ],
        owners,
        teams=lal_teams,
        players=players,
    )
    assert not low_margin

    # Confirmed '0' on query when MIN:10 is closer/within 0.04 margin must also be blocked.
    q_zero_confirmed = numbered(q, number=0)
    close_super_rival = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 0, distance=0.16),
            numbered(a2, 0, distance=0.16),
            numbered(b1, 10, distance=0.14),
            numbered(b2, 10, distance=0.14),
            q_zero_confirmed,
        ],
        owners,
        teams={s.segment_id: "MIN" for s in (a1, a2, b1, b2, q)},
        low_luminance_teams={"MIN"},
        players=players,
    )
    assert not close_super_rival

    # Confirmed '0' with both witnesses <= 0.18 and >= 0.04 margin over MIN:10 recovers cleanly.
    clean_zero = recover(
        [a1, a2, b1, b2, q],
        [
            numbered(a1, 0, distance=0.10),
            numbered(a2, 0, distance=0.12),
            numbered(b1, 10, distance=0.22),
            numbered(b2, 0 if False else 10, distance=0.22),
            q_zero_confirmed,
        ],
        owners,
        teams={s.segment_id: "MIN" for s in (a1, a2, b1, b2, q)},
        low_luminance_teams={"MIN"},
        players=players,
    )
    assert clean_zero[q.segment_id].target_player_id == "p0"
