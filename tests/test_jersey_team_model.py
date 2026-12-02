"""Tests for per-match jersey team learning (no club colour priors)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from app.features.jersey_team import (
    GarmentObservation,
    classify_segment_semantics,
    classify_team_from_observations,
    detect_corpus_team_collapse,
    extract_garment_observation,
    learn_match_team_model,
    low_luminance_team_labels,
    update_match_team_model,
)


def _crop(
    torso_bgr: tuple[int, int, int],
    shorts_bgr: tuple[int, int, int] | None = None,
    thigh_bgr: tuple[int, int, int] = (110, 145, 195),
) -> np.ndarray:
    img = np.zeros((120, 60, 3), dtype=np.uint8)
    img[18:60, :] = torso_bgr
    img[60:90, :] = shorts_bgr if shorts_bgr is not None else torso_bgr
    img[90:116, :] = thigh_bgr
    return img


def _obs(crop: np.ndarray, *, frame_idx: int = 0, quality: float = 1.0) -> GarmentObservation:
    observation = extract_garment_observation(crop, frame_idx=frame_idx, quality=quality)
    assert observation is not None
    return observation


def _scale(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(3, int(channel * factor)) for channel in color)


def _red_crops(shade: float = 1.0) -> list[np.ndarray]:
    return [_crop(_scale((20, 25, 200), shade), (120, 60, 20)) for _ in range(4)]


def _green_crops(shade: float = 1.0) -> list[np.ndarray]:
    return [_crop(_scale((30, 170, 30), shade), (20, 130, 20)) for _ in range(4)]


def test_extract_garment_observation_reads_torso_and_shorts() -> None:
    observation = extract_garment_observation(_crop((20, 25, 200), (120, 60, 20)))
    assert observation is not None
    assert observation.torso_coverage >= 0.30
    assert observation.shorts_coverage >= 0.18
    # Red torso in Lab: a* far above neutral.
    assert observation.torso_lab[1] > 150
    # Shorts colour is kept separately from the torso.
    assert observation.shorts_lab is not None
    assert abs(observation.shorts_lab[1] - observation.torso_lab[1]) > 10


def test_two_teams_learned_without_colour_priors_and_multiple_prototypes() -> None:
    observations = [
        *[_obs(crop) for crop in _red_crops()],
        *[_obs(crop) for crop in _red_crops(shade=0.5)],  # shadowed red variant
        *[_obs(crop) for crop in _green_crops()],
        *[_obs(crop) for crop in _green_crops(shade=0.5)],  # shadowed green variant
    ]
    model = learn_match_team_model(observations)
    assert model is not None
    assert model.collapsed is False
    assert model.team_counts[0] >= 4 and model.team_counts[1] >= 4
    assert model.inter_team_distance > 40.0
    # One team keeps more than one prototype for lighting variants.
    assert max(len(team) for team in model.prototypes) >= 2

    red = classify_team_from_observations(model, [_obs(crop) for crop in _red_crops()])
    green = classify_team_from_observations(model, [_obs(crop) for crop in _green_crops()])
    assert red.team in {"TEAM_A", "TEAM_B"}
    assert green.team in {"TEAM_A", "TEAM_B"}
    assert red.team != green.team
    assert red.confidence > 0.55 and green.confidence > 0.55


def test_collapsed_but_separable_model_keeps_high_confidence_team() -> None:
    observations = [
        *[_obs(crop) for crop in _red_crops()],
        *[_obs(crop) for crop in _green_crops()],
    ]
    model = learn_match_team_model(observations)
    assert model is not None
    degraded = replace(
        model,
        collapsed=True,
        reliability=0.30,
        reasons=("unexplained_signatures",),
    )
    red = classify_team_from_observations(degraded, [_obs(crop) for crop in _red_crops()])
    green = classify_team_from_observations(degraded, [_obs(crop) for crop in _green_crops()])
    assert red.team in {"TEAM_A", "TEAM_B"} and green.team in {"TEAM_A", "TEAM_B"}
    assert red.team != green.team
    assert red.confidence >= 0.70 and green.confidence >= 0.70
    assert "degraded_high_confidence_team" in red.reasons
    assert "degraded_high_confidence_team" in green.reasons


def test_inseparable_kits_collapse_the_model() -> None:
    navy = [_crop((70, 40, 20), (60, 35, 18)) for _ in range(6)]
    almost_navy = [_crop((78, 46, 24), (64, 38, 20)) for _ in range(6)]
    model = learn_match_team_model([_obs(crop) for crop in navy + almost_navy])
    assert model is not None
    assert model.collapsed is True
    assert "teams_inseparable" in model.reasons
    evidence = classify_team_from_observations(model, [_obs(navy[0])])
    assert evidence.team == "unknown"


def test_same_label_crowding_is_detected_as_whole_game_collapse() -> None:
    collapsed, reasons = detect_corpus_team_collapse({"TEAM_A": 92, "TEAM_B": 8})
    assert collapsed is True
    assert "single_label_dominates" in reasons
    assert detect_corpus_team_collapse({"TEAM_A": 30, "TEAM_B": 24}) == (False, ())


def test_segment_with_both_team_colours_asks_for_resplit_instead_of_voting() -> None:
    model = learn_match_team_model(
        [
            *[_obs(crop) for crop in _red_crops()],
            *[_obs(crop) for crop in _green_crops()],
        ]
    )
    assert model is not None
    records = []
    for index, crop in enumerate(_red_crops()[:3] + _green_crops()[:3]):
        observation = extract_garment_observation(crop, frame_idx=index, quality=1.0)
        assert observation is not None
        records.append({"role": "player", **observation.as_record()})
    semantics = classify_segment_semantics(records, model)
    assert semantics.needs_resplit is True
    assert "team_conflict" in semantics.flags
    assert semantics.team == "unknown"


def test_segment_with_both_roles_asks_for_resplit() -> None:
    model = learn_match_team_model(
        [
            *[_obs(crop) for crop in _red_crops()],
            *[_obs(crop) for crop in _green_crops()],
        ]
    )
    assert model is not None
    referee = _crop((145, 145, 145), (25, 25, 25))
    records = []
    for index, crop in enumerate(_red_crops()[:3] + [referee] * 3):
        observation = extract_garment_observation(crop, frame_idx=index, quality=1.0)
        assert observation is not None
        records.append({"role": "referee" if index >= 3 else "player", **observation.as_record()})
    semantics = classify_segment_semantics(records, model)
    assert semantics.needs_resplit is True
    assert "role_conflict" in semantics.flags
    assert semantics.role == "unknown_role"


def test_batch_update_keeps_relative_labels_stable() -> None:
    first = [
        *[_obs(crop, frame_idx=index) for index, crop in enumerate(_red_crops())],
        *[_obs(crop, frame_idx=index) for index, crop in enumerate(_green_crops())],
    ]
    model = learn_match_team_model(first)
    assert model is not None
    red_label = classify_team_from_observations(model, [_obs(c) for c in _red_crops()]).team
    green_label = classify_team_from_observations(model, [_obs(c) for c in _green_crops()]).team

    updated, info = update_match_team_model(
        model,
        [
            *[_obs(crop) for crop in _red_crops(shade=0.6)],
            *[_obs(crop) for crop in _green_crops(shade=0.6)],
        ],
    )
    assert info["updated"] is True
    assert updated is not None
    assert updated.labels == model.labels
    assert updated.version == model.version + 1
    assert (
        classify_team_from_observations(updated, [_obs(c) for c in _red_crops()]).team == red_label
    )
    assert (
        classify_team_from_observations(updated, [_obs(c) for c in _green_crops()]).team
        == green_label
    )


def test_outlier_batch_keeps_last_healthy_team_model() -> None:
    stable = learn_match_team_model(
        [*[_obs(c) for c in _red_crops()], *[_obs(c) for c in _green_crops()]]
    )
    assert stable is not None and stable.usable
    changed, info = update_match_team_model(
        stable,
        [
            *[_obs(c) for c in _red_crops()],
            *[_obs(c) for c in _green_crops()],
            *[_obs(_crop((255, 255, 255), (255, 255, 255))) for _ in range(4)],
        ],
    )
    assert info["unexplained"] >= 3
    assert info["batch_rejected"] is True
    assert info["updated"] is False
    assert changed is stable
    assert changed.usable


def test_dark_team_labels_are_derived_from_the_model() -> None:
    model = learn_match_team_model(
        [
            *[_obs(crop) for crop in _red_crops()],
            *[_obs(crop) for crop in _green_crops(shade=0.35)],
        ]
    )
    assert model is not None
    dark = low_luminance_team_labels(model)
    assert len(dark) == 1
    dark_team = dark[0]
    # The dark team is whichever label the dark green kit received.
    assert (
        classify_team_from_observations(model, [_obs(c) for c in _green_crops(shade=0.35)]).team
        == dark_team
    )
