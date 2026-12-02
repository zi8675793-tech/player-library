"""Number-timeline candidates: stable repeated reads, not single-frame OCR noise."""

from __future__ import annotations

from app.features.number_timeline import NumberReading, detect_number_switches


def _readings(pairs: list[tuple[int, int | None, float]]) -> list[NumberReading]:
    return [
        NumberReading(frame=frame, number=number, confidence=confidence)
        for frame, number, confidence in pairs
    ]


def test_detects_stable_number_change_without_spatial_evidence() -> None:
    readings = _readings(
        [
            (27, 2, 0.05),
            (29, 3, 0.32),
            (31, 27, 0.34),
            (33, 2, 0.22),
            (75, 2, 0.34),
            (147, 4, 0.82),
            (182, 4, 0.05),
            (241, 4, 0.91),
            (264, 4, 0.90),
        ]
    )
    switches = detect_number_switches(readings, min_span_frames=12)
    assert len(switches) == 1
    switch = switches[0]
    assert (switch.left_number, switch.right_number) == (2, 4)
    assert switch.transition_start == 75
    assert switch.transition_end == 147
    assert switch.left_support == 2
    assert switch.right_support == 4


def test_isolated_single_frame_noise_is_not_a_switch() -> None:
    readings = _readings(
        [
            (0, 2, 0.8),
            (10, 2, 0.8),
            (20, 9, 0.2),
            (30, 2, 0.8),
            (40, 2, 0.8),
        ]
    )
    assert detect_number_switches(readings, min_span_frames=12) == []


def test_same_number_never_switches() -> None:
    readings = _readings([(frame, 12, 0.8) for frame in (0, 20, 40, 60, 80)])
    assert detect_number_switches(readings) == []


def test_single_frame_opposite_read_does_not_split_same_number() -> None:
    readings = _readings(
        [
            (0, 2, 0.8),
            (20, 2, 0.8),
            (40, 4, 0.8),
            (60, 2, 0.8),
            (80, 2, 0.8),
        ]
    )
    assert detect_number_switches(readings, min_span_frames=12) == []


def test_boundary_gap_too_large_is_rejected() -> None:
    readings = _readings(
        [
            (0, 2, 0.8),
            (20, 2, 0.8),
            (300, 4, 0.8),
            (320, 4, 0.8),
        ]
    )
    assert detect_number_switches(readings, max_boundary_gap_frames=120) == []


def test_two_well_separated_switches_are_kept() -> None:
    readings = _readings(
        [
            (0, 15, 0.8),
            (20, 15, 0.8),
            (40, 10, 0.8),
            (60, 10, 0.8),
            (120, 7, 0.8),
            (140, 7, 0.8),
        ]
    )
    switches = detect_number_switches(readings, min_span_frames=12, min_switch_separation=15)
    assert [(s.left_number, s.right_number) for s in switches] == [(15, 10), (10, 7)]


def test_truncated_two_digit_to_single_digit_is_not_a_switch() -> None:
    readings = _readings(
        [
            (0, 17, 0.87),
            (20, 17, 0.88),
            (40, 7, 0.90),
            (60, 7, 0.91),
            (80, 7, 0.89),
        ]
    )
    assert detect_number_switches(readings, min_span_frames=12) == []


def test_low_confidence_side_is_rejected() -> None:
    readings = _readings(
        [
            (0, 11, 0.80),
            (20, 11, 0.80),
            (40, 2, 0.05),
            (60, 2, 0.05),
        ]
    )
    assert detect_number_switches(readings, min_span_frames=12) == []


def test_zero_is_never_a_jersey_number() -> None:
    """0 is an OCR "no decode" placeholder; it must not create a switch."""
    readings = _readings(
        [
            (0, 3, 0.80),
            (20, 3, 0.80),
            (40, 0, 0.80),
            (60, 0, 0.80),
            (80, 0, 0.80),
        ]
    )
    assert detect_number_switches(readings, min_span_frames=12) == []


def test_rescue_stricter_support_rejects_thin_side() -> None:
    readings = _readings(
        [
            (0, 23, 0.60),
            (20, 23, 0.60),
            (40, 28, 0.60),
            (60, 28, 0.60),
            (80, 28, 0.60),
        ]
    )
    assert len(detect_number_switches(readings, min_support=2, min_span_frames=12)) == 1
    assert detect_number_switches(readings, min_support=3, min_span_frames=12) == []


def test_change_point_helper_emits_rescue_without_spatial_evidence() -> None:
    import numpy as np

    from app.features.split import _number_timeline_change_points

    class _Prediction:
        def __init__(self, number: int) -> None:
            self.number = number
            self.confidence = 0.9
            self.raw_text = str(number)

    class _Extractor:
        def extract_batch(self, images, batch_size=16):  # noqa: ARG002
            numbers = [2, 2, 2, 4, 4, 4]
            return [_Prediction(number) for number in numbers]

    crops = [
        (frame, np.zeros((8, 8, 3), dtype=np.uint8), 1.0) for frame in (0, 20, 40, 60, 80, 100)
    ]
    points = _number_timeline_change_points(crops, _Extractor())  # type: ignore[arg-type]
    assert len(points) == 1
    point = points[0]
    assert (point.left_number, point.right_number) == (2, 4)
    assert point.reason.startswith("number_timeline_rescue")
    assert point.ocr_support == 3
