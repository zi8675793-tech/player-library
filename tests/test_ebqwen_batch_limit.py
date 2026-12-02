"""The EBQWEN batch limit must be read at call time, not frozen at import.

A module-level constant read ``EBQWEN_BATCH_LIMIT`` once; if another module
imported this one before the environment was pinned (preflight, arm config), the
pin had no effect.  These tests import the module first and change the env after.
"""

from __future__ import annotations

import pytest

from app.features import ebqwen_jersey


def test_env_is_read_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EBQWEN_BATCH_LIMIT", raising=False)
    assert ebqwen_jersey.batch_limit() == 8
    monkeypatch.setenv("EBQWEN_BATCH_LIMIT", "1")
    assert ebqwen_jersey.batch_limit() == 1
    monkeypatch.setenv("EBQWEN_BATCH_LIMIT", "   ")
    assert ebqwen_jersey.batch_limit() == 8


def test_override_wins_for_the_autotune_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBQWEN_BATCH_LIMIT", "1")
    monkeypatch.setattr(ebqwen_jersey, "_BATCH_LIMIT_OVERRIDE", 64)
    assert ebqwen_jersey.batch_limit() == 64
