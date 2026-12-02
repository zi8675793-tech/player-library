import numpy as np
import pytest

from app.features.jersey_number import JerseyDigitEvidence, digit_confidences_from_tokens
from app.features.number_timeline import (
    NumberReading,
    detect_number_switches,
    select_legible_keyframes,
)
from app.features.ocr_track_calibration import CalibratedTrackOCR, TrackCalibration


def test_unreadable_frames_are_dropped_without_diluting_support():
    readings = [NumberReading(f, 23, 0.9) for f in (0, 20, 40)]
    readings += [NumberReading(f, 99, 0.0, legible=False) for f in (50, 55, 60)]
    readings += [NumberReading(f, 35, 0.9) for f in (80, 100, 120)]
    (switch,) = detect_number_switches(readings)
    assert switch.support == 3
    assert switch.left_mean_confidence == pytest.approx(0.9)
    assert switch.right_mean_confidence == pytest.approx(0.9)
    assert (
        detect_number_switches([NumberReading(f, 2, 0.9, legible=False) for f in (0, 20, 40)]) == []
    )


@pytest.mark.parametrize("left,right", [(17, 1), (1, 17), (17, 7), (7, 17)])
def test_prefix_and_suffix_compatible_truncations_are_downgraded(left, right):
    readings = [NumberReading(f, left, 0.95) for f in (0, 20, 40)]
    readings += [NumberReading(f, right, 0.95) for f in (60, 80, 100)]
    assert detect_number_switches(readings) == []


def test_11_to_2_with_weak_leading_digit_is_downgraded():
    readings = [NumberReading(f, 11, 0.95, digit_confidences=(0.1, 0.99)) for f in (0, 20, 40)]
    readings += [NumberReading(f, 2, 0.95, digit_confidences=(0.95,)) for f in (60, 80, 100)]
    assert detect_number_switches(readings) == []
    # A well read real 11 -> 2 must still be possible.
    clear = [
        NumberReading(f, 11, 0.95, digit_confidences=(0.95, 0.99)) for f in (0, 20, 40)
    ] + readings[3:]
    assert len(detect_number_switches(clear)) == 1


def test_raw_text_prefix_mismatch_is_not_a_complete_read():
    readings = [NumberReading(f, 11, 0.95, "11") for f in (0, 20, 40)]
    readings += [
        NumberReading(f, 2, 0.95, "21", digit_confidences=(0.95, 0.1)) for f in (60, 80, 100)
    ]
    assert detect_number_switches(readings) == []


def test_keyframes_are_selected_before_ocr():
    images = [(i, np.zeros((48, 32, 3), dtype=np.uint8)) for i in range(4)]
    seen = []

    def legibility(image):
        seen.append(image)
        return len(seen) % 2 == 0

    assert [f for f, _ in select_legible_keyframes(images, legibility=legibility)] == [1, 3]
    assert select_legible_keyframes(images) == []


def test_wrapper_bypasses_collapsed_frame_probability_and_gates_before_backend():
    model = TrackCalibration(temperature=1.0, bias=2.0, abstention_threshold=0.6)

    class Backend:
        def predict(self, images):
            assert len(images) == 6
            return [
                JerseyDigitEvidence(str(n), 0.95, (0.96,) * len(str(n)))
                for n in [23, 23, 23, 35, 35, 35]
            ]

    images = [(f, np.full((48, 32, 3), f, dtype=np.uint8)) for f in range(7)]
    wrapper = CalibratedTrackOCR(model, Backend(), legibility=lambda im: im[0, 0, 0] != 3)
    readings = wrapper.read_frames(images)
    assert [r.frame for r in readings] == [0, 1, 2, 4, 5, 6]
    switches = detect_number_switches(readings, calibration=model, min_span_frames=2)
    assert len(switches) == 1
    assert switches[0].support == 3


def test_digit_confidences_do_not_fabricate_multi_character_token_scores():
    assert digit_confidences_from_tokens(["1", "7"], [0.98, 0.2], "17") == (0.98, 0.2)
    assert digit_confidences_from_tokens(["17"], [0.98], "17") == ()
    assert digit_confidences_from_tokens(["1", "7"], [0.98, 0.2], "11") == ()


def test_default_gate_distinguishes_visible_number_from_blank_and_blur():
    import cv2

    clear = np.full((180, 100, 3), 90, dtype=np.uint8)
    cv2.putText(
        clear, "17", (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (220, 220, 220), 2, cv2.LINE_AA
    )
    blank = np.full_like(clear, 90)
    blurred = cv2.GaussianBlur(clear, (31, 31), 12)
    chosen = select_legible_keyframes([(0, blank), (1, clear), (2, blurred)])
    assert [f for f, _ in chosen] == [1]


def test_wrapper_can_be_injected_into_existing_splitter_without_contract_change():
    from app.features.split import _number_timeline_change_points

    class Backend:
        def predict(self, images):
            assert len(images) == 6
            return [
                JerseyDigitEvidence(str(n), 0.98, (0.99, 0.99)) for n in [23, 23, 23, 35, 35, 35]
            ]

    model = TrackCalibration(temperature=1, bias=2, abstention_threshold=0.6)
    wrapper = CalibratedTrackOCR(model, Backend(), legibility=lambda im: True)
    crops = [(f, np.zeros((32, 32, 3), np.uint8), 1.0) for f in (0, 20, 40, 60, 80, 100)]
    points = _number_timeline_change_points(crops, wrapper)
    assert len(points) == 1
    assert (points[0].left_number, points[0].right_number) == (23, 35)
    assert points[0].ocr_support == 3


def test_all_unreadable_frames_never_call_backend():
    class Backend:
        def predict(self, images):
            raise AssertionError("unreadable frames must never reach OCR")

    model = TrackCalibration(temperature=1, bias=0, abstention_threshold=0.6)
    wrapper = CalibratedTrackOCR(model, Backend())
    assert wrapper.read_track([(0, np.zeros((32, 32, 3), np.uint8))]).abstained


def test_raw_backend_exposes_digit_scores_and_rejects_unfinished_answer(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    import torch

    from app.features.ocr_track_calibration import EBQwenDigitBackend

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(GenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs)),
    )

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def decode(self, tokens, **kwargs):
            return "".join({1: "1", 2: "7", 3: ""}[t] for t in tokens)

    class Processor:
        tokenizer = Tokenizer()

        def __call__(self, **kwargs):
            return Inputs(
                input_ids=torch.zeros((2, 1), dtype=torch.long), pixel_values=torch.ones((2, 3))
            )

    class Model:
        generation_config = SimpleNamespace(bos_token_id=0, eos_token_id=3)

        def generate(self, **kwargs):
            probabilities = torch.tensor(
                [[0.01, 0.96, 0.02, 0.01], [0.2, 0.2, 0.2, 0.4], [0.01, 0.01, 0.01, 0.97]]
            )
            return SimpleNamespace(
                sequences=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 1]]),
                scores=tuple(p.log().repeat(2, 1) for p in probabilities),
            )

    backend = EBQwenDigitBackend(tmp_path, "cpu")
    backend.backend._model = Model()
    backend.backend._processor = Processor()
    backend.backend._prompt = "digits"
    from PIL import Image

    answers = backend.predict([Image.new("RGB", (32, 32))] * 2)
    assert answers[0].raw_text == "17"
    assert answers[0].digit_confidences == pytest.approx((0.96, 0.2))
    assert answers[0].raw_score == pytest.approx(0.96 * 0.2 * 0.97)
    assert answers[1].raw_score == 0 and answers[1].raw_text == ""
    assert backend.predict([]) == []
