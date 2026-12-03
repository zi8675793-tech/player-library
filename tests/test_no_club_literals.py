"""Keep club-specific literals out of production code.

Team identity is learned per match: ``app/features/jersey_team.py`` only emits
relative ``TEAM_A`` / ``TEAM_B`` labels, and no production module may hardcode
an NBA club. The historical club-fixed crop classifier now lives in
``scripts/legacy_lal_min_role_team.py`` and is imported by scripts and their
regression tests only.

The scan reads STRING and COMMENT tokens (docstrings included) so an identifier
such as PARSeq's ``BOS`` (beginning-of-sequence) is not mistaken for a club
literal. There are no file exemptions.
"""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

from app.features.jersey_team import MatchTeamModel, low_luminance_team_labels
from app.identity.matching import IncrementalMatcher

APP_ROOT = Path(__file__).resolve().parents[1] / "app"

CLUB_TRICODES = (
    "ATL",
    "BOS",
    "BKN",
    "CHA",
    "CHI",
    "CLE",
    "DAL",
    "DEN",
    "DET",
    "GSW",
    "HOU",
    "IND",
    "LAC",
    "LAL",
    "MEM",
    "MIA",
    "MIL",
    "MIN",
    "NOP",
    "NYK",
    "OKC",
    "ORL",
    "PHI",
    "PHX",
    "POR",
    "SAC",
    "SAS",
    "TOR",
    "UTA",
    "WAS",
)

# Nicknames whose word sense is unambiguous in this codebase. Ambiguous common
# words (heat, magic, nets, kings) are still covered by their tricodes above.
CLUB_NICKNAMES = (
    "lakers",
    "timberwolves",
    "clippers",
    "warriors",
    "rockets",
    "celtics",
    "knicks",
    "suns",
    "nuggets",
    "mavericks",
    "thunder",
    "spurs",
    "jazz",
    "trail blazers",
    "grizzlies",
    "pelicans",
    "hornets",
    "wizards",
    "hawks",
    "bulls",
    "cavaliers",
    "pistons",
    "pacers",
    "bucks",
    "raptors",
    "76ers",
)

# The requirement is zero exemptions; keep this empty unless the policy changes.
EXEMPT_FILES: tuple[str, ...] = ()

_TRICODE_RE = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(CLUB_TRICODES) + r")(?![A-Za-z0-9])")
_NICKNAME_RE = re.compile(
    r"(?<![a-z])(" + "|".join(re.escape(name) for name in CLUB_NICKNAMES) + r")(?![a-z])",
    re.IGNORECASE,
)
_TEXT_TOKEN_TYPES = frozenset({tokenize.STRING, tokenize.COMMENT})


def _app_sources() -> list[Path]:
    return sorted(
        path
        for path in APP_ROOT.rglob("*.py")
        if str(path.relative_to(APP_ROOT)) not in EXEMPT_FILES
    )


def _text_tokens(path: Path) -> Iterator[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type in _TEXT_TOKEN_TYPES:
            yield token.start[0], token.string


def _scan(pattern: re.Pattern[str]) -> list[str]:
    offenders: list[str] = []
    for path in _app_sources():
        for lineno, text in _text_tokens(path):
            for match in pattern.finditer(text):
                offenders.append(
                    f"{path.relative_to(APP_ROOT.parent).as_posix()}:{lineno}: {match.group(0)}"
                )
    return offenders


def test_app_has_no_club_tricode_literals() -> None:
    offenders = _scan(_TRICODE_RE)
    assert offenders == [], "club tricode literals in app/: " + "; ".join(offenders)


def test_app_has_no_club_nickname_literals() -> None:
    offenders = _scan(_NICKNAME_RE)
    assert offenders == [], "club nickname literals in app/: " + "; ".join(offenders)


def test_low_luminance_defaults_to_no_dark_team_special_case() -> None:
    # An unset matcher has no dark-team special case; the old hardcoded club
    # fallback is gone.
    assert IncrementalMatcher().low_luminance_teams == set()
    assert IncrementalMatcher(low_luminance_teams=()).low_luminance_teams == set()
    assert low_luminance_team_labels(None) == ()


def test_low_luminance_set_comes_from_the_per_match_model() -> None:
    model = MatchTeamModel.from_dict(
        {
            "labels": ["TEAM_A", "TEAM_B"],
            "prototypes": [
                [
                    {
                        "centroid": [40.0, 8.0, 20.0, 60.0, 5.0, 10.0, 9.0],
                        "count": 10,
                        "spread": 3.0,
                    }
                ],
                [
                    {
                        "centroid": [160.0, 2.0, -12.0, 30.0, 1.0, -6.0, 14.0],
                        "count": 9,
                        "spread": 4.0,
                    }
                ],
            ],
            "inter_team_distance": 120.0,
            "reliability": 0.9,
            "collapsed": False,
            "reasons": [],
            "sample_count": 19,
            "team_counts": [10, 9],
            "accept_radius": 45.0,
            "min_margin": 9.0,
        }
    )
    labels = low_luminance_team_labels(model)
    assert labels == ("TEAM_A",)
    matcher = IncrementalMatcher(low_luminance_teams=labels)
    assert matcher.low_luminance_teams == {"TEAM_A"}
