"""512 metric projection head on the frozen ViT backbone (P1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from app.features.appearance import ViTAppearanceExtractor
from app.features.models.vit_dinov3 import DINOv3ViTB16


def _checkpoint(path: Path) -> Path:
    model = DINOv3ViTB16()
    state = {f"module.model.{key}": value.clone() for key, value in model.state_dict().items()}
    state["module.fc.0.weight"] = torch.randn(512, 768) * 0.02
    state["module.fc.0.bias"] = torch.zeros(512)
    state["module.fc.1.weight"] = torch.ones(512)
    state["module.fc.1.bias"] = torch.zeros(512)
    state["module.fc.1.running_mean"] = torch.zeros(512)
    state["module.fc.1.running_var"] = torch.ones(512)
    state["module.fc.1.num_batches_tracked"] = torch.tensor(0)
    state["module.classifier.weight"] = torch.randn(100, 512)
    state["module.classifier.bias"] = torch.zeros(100)
    torch.save({"state_dict": state, "epoch": 60}, path)
    return path


def _crop(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(35, 220, (128, 64, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    return _checkpoint(tmp_path_factory.mktemp("vit512") / "ckpt.pth")


def test_projection_returns_normalized_512(checkpoint: Path) -> None:
    extractor = ViTAppearanceExtractor(
        weights_path=checkpoint, device="cpu", use_fp16=False, projection="fc512"
    )
    result = extractor.extract(_crop())
    assert result.vector.shape == (512,)
    assert result.vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(result.vector.astype(np.float64)), 1.0, atol=1e-5)
    assert result.model_name.endswith("-fc512")


def test_projection_is_not_the_768_vector(checkpoint: Path) -> None:
    base = ViTAppearanceExtractor(weights_path=checkpoint, device="cpu", use_fp16=False)
    projected = ViTAppearanceExtractor(
        weights_path=checkpoint, device="cpu", use_fp16=False, projection="fc512"
    )
    image = _crop()
    assert base.extract(image).vector.shape == (768,)
    assert projected.extract(image).vector.shape == (512,)


def test_projection_is_deterministic(checkpoint: Path) -> None:
    extractor = ViTAppearanceExtractor(
        weights_path=checkpoint, device="cpu", use_fp16=False, projection="fc512"
    )
    first = extractor.extract(_crop(7)).vector
    second = extractor.extract(_crop(7)).vector
    assert np.array_equal(first, second)


def test_unknown_projection_rejected(checkpoint: Path) -> None:
    with pytest.raises(ValueError, match="fc512"):
        ViTAppearanceExtractor(weights_path=checkpoint, projection="fc256")
