"""Regression guard for the referee descriptor: bare calves mean player."""

from __future__ import annotations

from app.features.role_team import _is_referee_descriptor_like


def _referee(**overrides):
    values = dict(
        chroma=4.1,
        saturation=46.5,
        stripe_score=26.7,
        stripe_ratio=1.50,
        thigh_dark=0.74,
        shin_dark=0.557,
        shin_bare_frac=0.218,
        l_val=48.0,
        upper_white_frac=0.084,
    )
    values.update(overrides)
    return _is_referee_descriptor_like(**values)


def test_true_referee_with_trousers_passes():
    assert _referee() is True


def test_green_player_with_bare_calves_is_not_referee():
    # 114_5_0: dark green jersey #3, dark shorts, exposed calves.
    assert (
        _referee(
            chroma=5.5,
            saturation=52.0,
            stripe_score=33.0,
            thigh_dark=0.664,
            shin_dark=0.312,
            shin_bare_frac=0.602,
            l_val=61.0,
            upper_white_frac=0.192,
        )
        is False
    )


def test_player_with_black_socks_but_bare_shins_is_not_referee():
    # 154_1_0: green jersey, black socks, still exposed shin skin.
    assert (
        _referee(
            chroma=9.9,
            saturation=66.0,
            thigh_dark=0.449,
            shin_dark=0.51,
            shin_bare_frac=0.323,
            l_val=93.0,
            upper_white_frac=0.185,
        )
        is False
    )
