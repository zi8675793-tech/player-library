"""Gallery inspection selects the actual match and preserves frozen database bytes."""

import hashlib
from contextlib import closing

import numpy as np
import pytest

from app.features.dual_stream import (
    AppearanceEmbedding,
    DualStreamFeature,
    TrackletSegment,
    TrackObservation,
)
from app.identity.matching import IncrementalMatcher
from app.storage.database import connect, transaction
from app.storage.dual_stream import put_dual_stream_evidence, put_dual_stream_plan
from app.storage.repositories import Repository
from show_gallery import main


def gallery(path, matches=("20250429_GSW_HOU",)):
    with closing(connect(path)) as db, transaction(db):
        repo = Repository(db)
        for match in matches:
            repo.ensure_match(match)
        observations = tuple(
            TrackObservation("1", 7, frame, frame / 60, (0, 0, 20, 40), 0.9)
            for frame in (0, 30, 60)
        )
        segment = TrackletSegment("1_7_0", "1", 7, 0, 60, 0, 1, 3, observations)
        vector = np.zeros(768, dtype=np.float32)
        vector[0] = 1
        feature = DualStreamFeature(
            segment.segment_id, None, AppearanceEmbedding(vector, 0.9, "test")
        )
        put_dual_stream_evidence(db, matches[0], [segment], [feature], {segment.segment_id: "h"})
        matcher = IncrementalMatcher()
        plan = matcher.plan([feature], [], batch_id="one", from_revision=0, segments=[segment])
        put_dual_stream_plan(db, matches[0], plan, players=[], matcher=matcher)
        repo.advance_revision(matches[0], 0, actor="test", reason="viewer", changes={})


def test_single_match_and_decision_count_are_read_only(tmp_path, capsys):
    path = tmp_path / "player-library.sqlite3"
    gallery(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    main(["--database", str(path)])
    text = capsys.readouterr().out
    assert "20250429_GSW_HOU" in text
    assert "insufficient_evidence" in text
    assert "1 段" in text
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    main([str(tmp_path)])
    assert "20250429_GSW_HOU" in capsys.readouterr().out


def test_multiple_matches_require_explicit_selection(tmp_path, capsys):
    path = tmp_path / "player-library.sqlite3"
    gallery(path, ("20250429_GSW_HOU", "other-match"))
    with pytest.raises(SystemExit, match="2"):
        main(["--database", str(path)])
    main(["--database", str(path), "--match-id", "other-match"])
    assert "match: other-match" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        main(["--database", str(path), "--match-id", "missing"])


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "absent.sqlite3"
    with pytest.raises(SystemExit, match="2"):
        main(["--database", str(path)])
    assert not path.exists()
