"""Environment pin for the appearance encoder mini-batch size.

The registry exposes ``PLAYER_LIBRARY_APPEARANCE_BATCH`` so a run can pin the
batch (the reproducibility rule pins it to 1).  Unset keeps the historical
default of 32, so existing runs stay byte-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.features.appearance import AppearanceExtractor


def _extractor(**kwargs: object) -> AppearanceExtractor:
    encoder = kwargs.pop("encoder", lambda image: np.zeros(512, dtype=np.float32))
    return AppearanceExtractor(model_name="test-backend", encoder=encoder, **kwargs)


def test_env_pins_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "1")
    assert _extractor()._batch_size == 1


def test_default_keeps_32_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PLAYER_LIBRARY_APPEARANCE_BATCH", raising=False)
    assert _extractor()._batch_size == 32
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "   ")
    assert _extractor()._batch_size == 32


def test_explicit_argument_wins_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "1")
    assert _extractor(batch_size=8)._batch_size == 8


@pytest.mark.parametrize("value", ["0", "-3", "not-a-number"])
def test_invalid_env_fails_loudly(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", value)
    with pytest.raises(ValueError):
        _extractor()


def test_vit_subclass_inherits_the_env_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ViT subclass must not pass a literal default that shadows the env."""
    from app.features.appearance import ViTAppearanceExtractor

    encoder = lambda image: np.zeros(768, dtype=np.float32)  # noqa: E731
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "1")
    assert ViTAppearanceExtractor(encoder=encoder, device="cpu")._batch_size == 1
    monkeypatch.delenv("PLAYER_LIBRARY_APPEARANCE_BATCH", raising=False)
    assert ViTAppearanceExtractor(encoder=encoder, device="cpu")._batch_size == 32
    monkeypatch.setenv("PLAYER_LIBRARY_APPEARANCE_BATCH", "1")
    assert ViTAppearanceExtractor(encoder=encoder, device="cpu", batch_size=16)._batch_size == 16
