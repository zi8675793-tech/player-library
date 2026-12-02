import inspect

import numpy as np
import pytest

import run_real_batches
from app.evaluation import run_full_pipeline
from app.features.ebqwen_jersey import EBQwenJerseyExtractor
from scripts import ingest_lal_min_162


def test_explicit_ebqwen_retains_frame_gates_and_temporal_support(monkeypatch, tmp_path):
    extractor = run_real_batches.build_jersey_extractor(
        ocr_backend="ebqwen", ocr_weights_path=tmp_path
    )
    assert isinstance(extractor._base, EBQwenJerseyExtractor)
    monkeypatch.setattr(
        "app.features.ebqwen_jersey.prepare_jersey_torso_roi",
        lambda image, **_: image if image[0, 0, 0] else None,
    )
    predictions = {1: ("27", 0.98), 2: ("NaN", 1.0), 3: ("00", 1.0), 4: ("27", 0.83)}
    calls = []

    def predict(images):
        codes = [image.getpixel((0, 0))[0] for image in images]
        calls.append(codes)
        return [predictions.get(code, ("27", 0.98)) for code in codes]

    monkeypatch.setattr(extractor._base.backend, "predict", predict)
    images = [np.full((32, 24, 3), code, dtype=np.uint8) for code in range(11)]
    decoded = extractor.extract_batch(images, batch_size=32)
    # Raw 0.83 for a two-digit answer maps to P(correct) ~0.94 and is admitted.
    assert [result.number for result in decoded[:5]] == [None, 27, None, None, 27]
    assert decoded[1].confidence == pytest.approx(extractor._base.calibration.probability(0.98, 2))
    assert calls == [list(range(1, 9)), [9, 10]]
    assert extractor.extract_track([images[1], images[5]]).number is None
    assert extractor.extract_track([images[1], images[5], images[6]]).number == 27
    assert len(calls) == 2


@pytest.mark.parametrize(
    "module,entry,flags",
    [
        (run_real_batches, "run_inference_batches", []),
        (run_full_pipeline, "run_full_pipeline", []),
        (ingest_lal_min_162, "run", ["--data", ".", "--videos", ".", "--out", "new"]),
    ],
)
def test_real_entry_points_default_to_vit_and_ebqwen(monkeypatch, module, entry, flags):
    observed = {}

    def capture(*args, **kwargs):
        observed.update(vars(args[0]) if args else kwargs)

    monkeypatch.setattr(module, entry, capture)
    monkeypatch.setattr("sys.argv", ["command", *flags])
    module.main()
    assert observed["appearance_backend"] == "vit" and observed["ocr_backend"] == "ebqwen"

    for backend in ("easyocr", "parseq"):
        monkeypatch.setattr("sys.argv", ["command", *flags, "--ocr-backend", backend])
        module.main()
        assert observed["ocr_backend"] == backend


def test_explicit_ebqwen_missing_checkpoint_stops_new_run_before_writing(tmp_path):
    destination = tmp_path / "new-run"
    with pytest.raises(FileNotFoundError, match="EBQwen checkpoint"):
        run_real_batches.run_inference_batches(
            run_dir=destination, ocr_backend="ebqwen", ocr_weights_path=tmp_path / "absent"
        )
    assert not destination.exists()
    for entry in (run_real_batches.run_inference_batches, run_full_pipeline.run_full_pipeline):
        defaults = inspect.signature(entry).parameters
        assert defaults["appearance_backend"].default == "vit"
        assert defaults["ocr_backend"].default == "ebqwen"
