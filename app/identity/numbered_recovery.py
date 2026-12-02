"""Final-match recovery of pending segments against independently numbered views."""

from collections import defaultdict
from dataclasses import dataclass
from math import inf

import numpy as np

from app.identity.constraints import SpatioTemporalConstraintEngine
from app.identity.matching import (
    _COMPATIBLE_APPEARANCE_MAX_DISTANCE,
    DecisionOutcome,
    IncrementalDecision,
    _has_matching_ocr,
)


def _team(value):
    value = (value or "").upper()
    return None if value in {"", "UNKNOWN", "NONE"} else value


def _repeated_number(feature, number):
    return _has_matching_ocr(feature, number) and feature.jersey.votes[number] > 1.0


def _has_isolated_single_digit_risk(feature, number, confirmed, gallery_numbers):
    """Detect single-digit OCR candidates (e.g. 0) when a super-number (e.g. 10/20/30) exists."""
    if not feature.jersey:
        return False
    if confirmed:
        candidates = {number} if number is not None else set()
    else:
        candidates = {n for n, v in feature.jersey.votes.items() if v >= 0.8}
    single_digits = {n for n in candidates if 0 <= n <= 9}
    if not single_digits:
        return False
    if not confirmed and any(n >= 10 for n in feature.jersey.votes):
        return False
    return any(g >= 10 and str(s) in str(g) for s in single_digits for g in gallery_numbers)


@dataclass(frozen=True)
class _Witness:
    sid: str
    clip: str
    owner: str
    team: str
    number: int


def _numbered_views(segments, features, players, assignments, matcher, prior_recoveries):
    groups = defaultdict(list)
    for segment in segments:
        if segment.segment_id in assignments:
            groups[assignments[segment.segment_id]].append(segment)
    banks = defaultdict(list)
    for player in sorted(players, key=lambda p: p.player_id):
        number = player.confirmed_jersey_number
        members = groups[player.player_id]
        if player.status != "active" or number is None or "裁判" in player.display_name:
            continue
        teams = {_team(matcher.teams.get(s.segment_id)) for s in members} - {None}
        if len(teams) != 1 or any(matcher.roles.get(s.segment_id) == "referee" for s in members):
            continue
        team = teams.pop()
        for s in sorted(members, key=lambda s: s.segment_id):
            sid = s.segment_id
            f = features[sid]
            if (
                sid not in matcher.transition_segments
                and sid not in prior_recoveries
                and matcher.roles.get(sid) == "player"
                and _team(matcher.teams.get(sid)) == team
                and f.appearance.quality_score >= matcher.min_quality
                and s.observation_count >= 2
                and _repeated_number(f, number)
            ):
                banks[f.appearance.model_name].append(
                    _Witness(sid, s.video_id, player.player_id, team, number)
                )
    return {
        model: (views, np.stack([features[w.sid].appearance.vector for w in views]))
        for model, views in banks.items()
    }


def _proposal(query, feature, team, views, distances, occupied, engine, matcher):
    number = feature.jersey.number if feature.jersey else None
    confirmed = number is not None and _repeated_number(feature, number)
    if (number is not None and not confirmed) or (query.observation_count < 5 and not confirmed):
        return None

    sid = query.segment_id
    by_owner = defaultdict(dict)
    super_by_owner = defaultdict(dict)
    check_super_rivals = confirmed and number is not None and 0 <= number <= 9
    blocked = {
        pid
        for pid, members in occupied.items()
        if any(engine.pair_relation(sid, member) != "clear" for member in members)
    }
    for idx in np.argsort(distances, kind="stable"):
        w = views[idx]
        if w.clip == query.video_id or w.owner in blocked or (team is not None and w.team != team):
            continue
        if check_super_rivals and w.number >= 10 and str(number) in str(w.number):
            super_hits = super_by_owner[w.owner]
            if len(super_hits) < 2 and w.clip not in super_hits:
                super_hits[w.clip] = (float(distances[idx]), w)
        if number is not None and w.number != number:
            continue
        supports = by_owner[w.owner]
        if len(supports) < 2 and w.clip not in supports:
            supports[w.clip] = (float(distances[idx]), w)

    # A profile with just one plausible view may veto an ambiguous decision.
    # Only a profile with two distinct source clips may receive the segment.
    candidates = sorted(
        (sum(d for d, _ in hits.values()) / len(hits), pid) for pid, hits in by_owner.items()
    )
    if not candidates:
        return None
    best, pid = candidates[0]
    witnesses = list(by_owner[pid].values())
    if len(witnesses) < 2:
        return None
    farthest = max(d for d, _ in witnesses)
    winning_team = witnesses[0][1].team
    winning_number = witnesses[0][1].number
    dark_teams = (
        matcher.low_luminance_teams
        if getattr(matcher, "low_luminance_teams", None) is not None
        else {"MIN"}
    )
    is_dark_jersey = str(team).upper() in dark_teams or str(winning_team).upper() in dark_teams
    gallery_numbers = {w.number for w in views if w.team == winning_team}
    single_digit_risk = _has_isolated_single_digit_risk(feature, number, confirmed, gallery_numbers)

    limit = _COMPATIBLE_APPEARANCE_MAX_DISTANCE if confirmed else matcher.distance_threshold
    if not confirmed and (team is None or is_dark_jersey or single_digit_risk):
        limit = min(limit, matcher.high_confidence_distance)
    elif confirmed and single_digit_risk:
        limit = min(
            limit,
            matcher.high_confidence_distance if is_dark_jersey else matcher.distance_threshold,
        )
    if farthest > limit:
        return None

    rival_scores = [score for score, _ in candidates[1:]]
    if confirmed and single_digit_risk:
        rival_scores.extend(
            sum(d for d, _ in hits.values()) / len(hits) for hits in super_by_owner.values()
        )
    second_best = min(rival_scores, default=inf)
    margin = second_best - best if second_best < inf else inf
    required = matcher.competitive_margin
    nearest_rival = min(
        (next(iter(hits.values()))[0] for other, hits in by_owner.items() if other != pid),
        default=inf,
    )
    if (
        team is not None
        and not is_dark_jersey
        and not single_digit_risk
        and farthest <= matcher.high_confidence_distance
        and farthest < nearest_rival
    ):
        required = matcher.high_confidence_margin
    if margin <= 0 or margin < required:
        return None

    if not confirmed and feature.jersey:
        strong = {n for n, v in feature.jersey.votes.items() if v >= 0.8}
        if strong and winning_number not in strong:
            return None

    return IncrementalDecision(
        sid,
        DecisionOutcome.MATCHED_EXISTING,
        pid,
        best,
        margin,
        {
            "reason": "numbered_track_recovery",
            "confirmed_query_number": confirmed,
            "number": winning_number,
            "team": witnesses[0][1].team,
            "witnesses": [w.sid for _, w in witnesses],
            "witness_distances": [d for d, _ in witnesses],
        },
    )


def recover_numbered_matches(
    segments, features, players, assignments, *, matcher, prior_recoveries=()
):
    """Return additional matches only. Use a fixed witness bank throughout the pass.

    Segments accepted by an earlier recovery are never reference views. Occupancy
    is evaluated against exact physical frames and transition barriers per clip.
    """
    prior_recoveries = set(prior_recoveries)
    banks = _numbered_views(segments, features, players, assignments, matcher, prior_recoveries)
    if not banks:
        return {}
    by_clip = defaultdict(list)
    for segment in segments:
        by_clip[segment.video_id].append(segment)
    accepted = {}
    for clip in sorted(by_clip):
        parts = by_clip[clip]
        occupied = defaultdict(list)
        queries = defaultdict(list)
        for s in sorted(parts, key=lambda s: s.segment_id):
            sid = s.segment_id
            if sid in assignments and sid not in prior_recoveries:
                occupied[assignments[sid]].append(sid)
            elif (
                sid not in matcher.transition_segments
                and matcher.roles.get(sid) == "player"
                and s.observation_count >= 2
                and features[sid].appearance.quality_score >= matcher.min_quality
                and features[sid].appearance.model_name in banks
            ):
                queries[features[sid].appearance.model_name].append(s)
        if not queries:
            continue
        engine = SpatioTemporalConstraintEngine(
            segments=parts, transition_segments=matcher.transition_segments
        )
        proposals = []
        for model, model_queries in queries.items():
            views, vectors = banks[model]
            queries_matrix = np.stack(
                [features[s.segment_id].appearance.vector for s in model_queries]
            )
            distances = np.clip(1.0 - queries_matrix @ vectors.T, 0.0, 2.0)
            for q, ds in zip(model_queries, distances, strict=True):
                sid = q.segment_id
                dec = _proposal(
                    q,
                    features[sid],
                    _team(matcher.teams.get(sid)),
                    views,
                    ds,
                    occupied,
                    engine,
                    matcher,
                )
                if dec is not None:
                    proposals.append(dec)

        # Existing recovered assignments also occupy their slots even if the
        # numbered bank has changed since the previous run.
        for part in parts:
            sid = part.segment_id
            if sid in prior_recoveries and sid in assignments:
                occupied[assignments[sid]].append(sid)
        for dec in sorted(
            proposals,
            key=lambda d: (
                not d.evidence["confirmed_query_number"],
                -d.competitive_margin,
                d.best_distance,
                d.segment_id,
            ),
        ):
            if dec.segment_id in assignments:
                continue
            members = occupied[dec.target_player_id]
            if all(engine.pair_relation(dec.segment_id, member) == "clear" for member in members):
                members.append(dec.segment_id)
                accepted[dec.segment_id] = dec
    return accepted
