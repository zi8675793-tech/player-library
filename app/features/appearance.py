"""Appearance features (512-dim OSNet / 768-dim DINOv3 ViT-B/16) and track medoids.

``AppearanceExtractor().extract(rgb)`` uses pretrained OSNet x1.0 (SportsMOT)
512-dim features by default for backward compatibility.
``ViTAppearanceExtractor().extract(rgb)`` / ``extract_batch(images, batch_size=32)``
uses SRITrack's DINOv3 ViT-B/16 backbone returning native 768-dim L2-normalized
float32 vectors, with CUDA acceleration and ``torch.cuda.amp.autocast()`` FP16
inference enabled by default when CUDA is available.

The frozen ``AppearanceEmbedding`` fields reproduce docs/data-contracts.md.
"""

import os
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from PIL import Image

from app.features.jersey_number import assess_image_quality, validate_rgb_image

_BASELINE_MODEL = "sports-osnet-x1.0-sportsmot"
_LEGACY_BASELINE_MODEL = "torchvision-resnet18-imagenet1k-v1"
_VIT_DINOV3_MODEL = "sritrack-dinov3-vit-b16"
_SUPPORTED_DIMS = (512, 768)
_AGGREGATION_ENV = "PLAYER_LIBRARY_APPEARANCE_AGGREGATION"


class TrackAggregation(StrEnum):
    """How one track's frame vectors collapse into a single track vector."""

    MEDOID = "medoid"
    MEAN = "mean"


def current_track_aggregation() -> TrackAggregation:
    """Read the rollback switch.

    An explicit ``PLAYER_LIBRARY_APPEARANCE_AGGREGATION`` always wins.  Without
    it the unified decision mode turns on the quality-weighted mean, while the
    legacy mode keeps the byte-identical medoid path.
    """
    raw = os.environ.get(_AGGREGATION_ENV)
    if raw is None:
        unified = (
            os.environ.get("PLAYER_LIBRARY_DECISION_MODE", "legacy").strip().lower() == "unified"
        )
        return TrackAggregation.MEAN if unified else TrackAggregation.MEDOID
    raw = raw.strip().lower()
    try:
        return TrackAggregation(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_AGGREGATION_ENV} must be one of "
            f"{[item.value for item in TrackAggregation]}, got {raw!r}"
        ) from exc


def aggregate_track_vectors(
    vectors: np.ndarray,
    weights: np.ndarray,
    mode: TrackAggregation | str = TrackAggregation.MEDOID,
) -> np.ndarray:
    """Collapse frame vectors without ever returning a zero vector.

    ``medoid`` keeps the legacy behaviour: the real frame closest to the
    quality-weighted centre, so the output is always an actual observation.
    ``mean`` returns the quality-weighted mean, re-normalized; when every weight
    is zero it falls back to a uniform mean instead of dividing by zero.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("vectors must be a non-empty (N, D) matrix")
    weight = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weight.shape[0] != matrix.shape[0]:
        raise ValueError("one weight per vector is required")
    if not np.isfinite(matrix).all() or not np.isfinite(weight).all():
        raise ValueError("vectors and weights must be finite")
    weight = np.maximum(weight, 0.0)
    if float(weight.sum()) <= 0.0:
        weight = np.ones_like(weight)

    resolved = TrackAggregation(mode)
    if resolved is TrackAggregation.MEAN:
        mean = (matrix * weight[:, None]).sum(0)
        return _normalize_vector(mean, expected_dim=matrix.shape[1])

    centered = matrix @ (weight @ matrix)
    best = int(np.argmax(centered))
    return _normalize_vector(matrix[best], expected_dim=matrix.shape[1])


@dataclass(frozen=True)
class AppearanceEmbedding:
    vector: np.ndarray
    quality_score: float
    model_name: str


def _normalize_vector(value: np.ndarray, *, expected_dim: int | None = None) -> np.ndarray:
    """Validate a real 512/768-vector and normalize without float32 overflow."""
    vector = np.asarray(value)
    if vector.ndim != 1 or vector.dtype.kind not in "iuf":
        raise ValueError("Appearance encoder must return a real 1D vector")
    if expected_dim is not None:
        if vector.shape != (expected_dim,):
            raise ValueError(f"Appearance encoder must return shape ({expected_dim},)")
    elif vector.shape[0] not in _SUPPORTED_DIMS:
        raise ValueError("Appearance encoder must return a vector with shape (512,) or (768,)")
    vector = vector.astype(np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Appearance encoder returned non-finite values")
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        raise ValueError("Appearance encoder returned a zero vector")
    scaled = vector / scale
    result = np.asarray(scaled / np.linalg.norm(scaled), dtype=np.float32)
    result.setflags(write=False)
    return result


class AppearanceExtractor:
    """Lazy pretrained sports OSNet x1.0 baseline or an explicitly named 512/768 encoder.

    ``weights_path`` accepts a trusted state dict, loaded with
    ``weights_only=True``; provide a custom ``model_name`` for those weights.
    No backend is imported, initialized, or downloaded at construction time.
    Unusable images raise ``ValueError`` rather than fabricating a feature.
    """

    def __init__(
        self,
        encoder: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        model_name: str | None = None,
        allow_download: bool = False,
        device: str = "cpu",
        weights_path: str | Path | None = None,
        batch_encoder: Callable[[Sequence[np.ndarray]], np.ndarray] | None = None,
        batch_size: int | None = None,
        expected_dim: int | None = None,
    ) -> None:
        if encoder is not None and not callable(encoder):
            raise TypeError("encoder must be callable")
        if batch_encoder is not None and not callable(batch_encoder):
            raise TypeError("batch_encoder must be callable")
        if encoder is not None and weights_path is not None:
            raise ValueError("Choose an injected encoder or weights_path")
        if batch_size is None:
            raw_batch = os.environ.get("PLAYER_LIBRARY_APPEARANCE_BATCH")
            batch_size = 32 if raw_batch is None or not raw_batch.strip() else int(raw_batch)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if expected_dim is not None and expected_dim not in _SUPPORTED_DIMS:
            raise ValueError(f"expected_dim must be one of {_SUPPORTED_DIMS}")
        if model_name is not None and (not isinstance(model_name, str) or not model_name.strip()):
            raise ValueError("model_name must be a nonempty, accurate model identifier")
        if (
            encoder is not None or batch_encoder is not None or weights_path is not None
        ) and model_name is None:
            raise ValueError("A custom encoder or weights_path requires model_name")
        if (
            encoder is None
            and batch_encoder is None
            and weights_path is None
            and type(self) is AppearanceExtractor
            and model_name not in (None, _BASELINE_MODEL, _LEGACY_BASELINE_MODEL)
        ):
            raise ValueError(f"The default baseline's model_name is {_BASELINE_MODEL!r}")
        self.model_name = model_name or _BASELINE_MODEL
        self._encoder = encoder
        self._batch_encoder = batch_encoder
        self._allow_download = allow_download
        self._device = device
        self._weights_path = Path(weights_path) if weights_path is not None else None
        self._batch_size = batch_size
        self._expected_dim = expected_dim

    def _load_encoder(self) -> Callable[[np.ndarray], np.ndarray]:
        if self._encoder is not None:
            return self._encoder
        if self._batch_encoder is not None:
            batch_fn = self._batch_encoder

            def single_from_batch(image: np.ndarray) -> np.ndarray:
                out = np.asarray(batch_fn([image]))
                return out[0] if out.ndim == 2 else out

            self._encoder = single_from_batch
            return single_from_batch

        try:
            import torch
            import torchvision.transforms as t_transforms

            from app.features.models.osnet import build_osnet
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "The default appearance backend needs compatible torch and torchvision; "
                "install them with `uv pip install torch torchvision` or inject an encoder"
            ) from exc

        weights_path = self._weights_path
        if weights_path is None:
            project_weights = (
                Path(__file__).resolve().parents[2] / "models" / "osnet_x1_0_sportsmot.pth"
            )
            cwd_weights = Path("models/osnet_x1_0_sportsmot.pth").resolve()
            if project_weights.is_file():
                weights_path = project_weights
            elif cwd_weights.is_file():
                weights_path = cwd_weights
            else:
                raise FileNotFoundError(f"OSNet weights not found at {project_weights}")
        elif not weights_path.is_file():
            raise FileNotFoundError(f"Appearance weights not found: {weights_path}")

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if any("conv2a" in k for k in state_dict):
            model = build_osnet("x1_0", num_classes=0)
            model.load_state_dict(state_dict, strict=True)
            model.eval().to(self._device)
            is_osnet = True
            backbone = None
        else:
            from torchvision.models import resnet18

            model = resnet18(weights=None)
            model.load_state_dict(state_dict, strict=True)
            backbone = torch.nn.Sequential(
                model.conv1,
                model.bn1,
                model.relu,
                model.maxpool,
                model.layer1,
                model.layer2,
                model.layer3,
                model.layer4,
            )
            backbone.eval().to(self._device)
            is_osnet = False

        preprocess = t_transforms.Compose(
            [
                t_transforms.Resize((256, 128)),
                t_transforms.ToTensor(),
                t_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        w_horiz = (
            torch.tensor([1.0, 1.5, 1.5, 1.0], device=self._device).view(1, 1, 4)
            if not is_osnet
            else None
        )

        def encode_batch(images: Sequence[np.ndarray]) -> np.ndarray:
            tensors = torch.stack([preprocess(Image.fromarray(img)) for img in images], dim=0).to(
                self._device
            )
            with torch.inference_mode():
                if is_osnet:
                    feats = model(tensors)
                    normed = torch.nn.functional.normalize(feats, dim=-1)
                    return normed.detach().cpu().numpy()
                fmap = backbone(tensors)
                fmap_w = fmap * w_horiz.unsqueeze(0)
                p_glob = torch.nn.functional.normalize(fmap_w.mean(dim=(2, 3)), dim=-1)
                p_top = torch.nn.functional.normalize(fmap_w[:, :, 0:3, :].mean(dim=(2, 3)), dim=-1)
                p_mid = torch.nn.functional.normalize(fmap_w[:, :, 3:5, :].mean(dim=(2, 3)), dim=-1)
                p_bot = torch.nn.functional.normalize(fmap_w[:, :, 5:8, :].mean(dim=(2, 3)), dim=-1)
                fused = 0.10 * p_glob + 0.50 * p_top + 0.10 * p_mid + 0.30 * p_bot
                fused = torch.nn.functional.normalize(fused, dim=-1)
                return fused.detach().cpu().numpy()

        def encode(image: np.ndarray) -> np.ndarray:
            return encode_batch([image])[0]

        self._batch_encoder = encode_batch
        self._encoder = encode
        return encode

    def _load_batch_encoder(self) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
        if self._batch_encoder is not None:
            return self._batch_encoder
        if self._encoder is not None:
            single = self._encoder

            def batch_from_single(images: Sequence[np.ndarray]) -> np.ndarray:
                return np.stack([np.asarray(single(img)) for img in images], axis=0)

            self._batch_encoder = batch_from_single
            return batch_from_single
        self._load_encoder()
        assert self._batch_encoder is not None
        return self._batch_encoder

    def _extract_usable(self, image: np.ndarray, quality: float) -> AppearanceEmbedding:
        vector = _normalize_vector(
            self._load_encoder()(image),
            expected_dim=self._expected_dim,
        )
        return AppearanceEmbedding(vector=vector, quality_score=quality, model_name=self.model_name)

    def extract(self, image: np.ndarray) -> AppearanceEmbedding:
        """Extract a finite, float32, L2-normalized vector from a usable RGB image."""
        image = validate_rgb_image(image)
        quality = assess_image_quality(image)
        if quality <= 0:
            raise ValueError("No usable appearance image: crop is blurred, backlit, or too small")
        return self._extract_usable(image, quality)

    def extract_batch(
        self,
        images: Iterable[np.ndarray],
        batch_size: int | None = None,
    ) -> list[AppearanceEmbedding]:
        """Extract L2-normalized embeddings for a sequence of usable RGB crops in mini-batches."""
        if batch_size is None:
            batch_size = self._batch_size
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        validated: list[tuple[np.ndarray, float]] = []
        for raw in images:
            image = validate_rgb_image(raw)
            quality = assess_image_quality(image)
            if quality <= 0:
                raise ValueError(
                    "No usable appearance image: crop is blurred, backlit, or too small"
                )
            validated.append((image, quality))
        if not validated:
            return []

        encode_batch = self._load_batch_encoder()
        results: list[AppearanceEmbedding] = []
        for start in range(0, len(validated), batch_size):
            chunk = validated[start : start + batch_size]
            raw_vectors = np.asarray(encode_batch([img for img, _ in chunk]))
            if raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(chunk):
                raise ValueError("Batch encoder returned unexpected shape")
            for idx, (_, quality) in enumerate(chunk):
                vector = _normalize_vector(raw_vectors[idx], expected_dim=self._expected_dim)
                results.append(
                    AppearanceEmbedding(
                        vector=vector,
                        quality_score=quality,
                        model_name=self.model_name,
                    )
                )
        return results

    def extract_track(self, images: Iterable[np.ndarray]) -> AppearanceEmbedding:
        """Select a quality-weighted cosine medoid, preserving a real frame vector."""
        usable_images: list[np.ndarray] = []
        usable_qualities: list[float] = []
        effective_weights: list[float] = []
        for image in images:
            image = validate_rgb_image(image)
            quality = assess_image_quality(image)
            if quality > 0:
                h, w = image.shape[:2]
                aspect = h / max(w, 1)
                aspect_weight = float(np.exp(-((aspect - 2.0) ** 2) / (2 * (1.0**2))))
                area = h * w
                scale_weight = float((area / 25000.0) ** 1.5)
                eff_weight = (quality**1.5) * aspect_weight * scale_weight
                usable_images.append(image)
                usable_qualities.append(quality)
                effective_weights.append(max(eff_weight, 1e-4))
        if not usable_images:
            raise ValueError("No usable appearance images in track")

        encode_batch = self._load_batch_encoder()
        embeddings: list[AppearanceEmbedding] = []
        for start in range(0, len(usable_images), self._batch_size):
            chunk_imgs = usable_images[start : start + self._batch_size]
            chunk_quals = usable_qualities[start : start + self._batch_size]
            raw_vectors = np.asarray(encode_batch(chunk_imgs))
            if raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(chunk_imgs):
                raise ValueError("Batch encoder returned unexpected shape")
            for idx, quality in enumerate(chunk_quals):
                vector = _normalize_vector(raw_vectors[idx], expected_dim=self._expected_dim)
                embeddings.append(
                    AppearanceEmbedding(
                        vector=vector,
                        quality_score=quality,
                        model_name=self.model_name,
                    )
                )

        vectors = np.stack([item.vector for item in embeddings]).astype(np.float64)
        weights = np.asarray(effective_weights, dtype=np.float64)
        mode = current_track_aggregation()
        if mode is TrackAggregation.MEAN:
            return AppearanceEmbedding(
                vector=aggregate_track_vectors(vectors, weights, mode),
                quality_score=float(
                    np.average([item.quality_score for item in embeddings], weights=weights)
                ),
                model_name=self.model_name,
            )
        # Sum of weighted cosine similarities; avoids allocating an N-by-N matrix.
        similarities = vectors @ (weights @ vectors)
        best = max(
            range(len(embeddings)),
            key=lambda i: (similarities[i], embeddings[i].quality_score, -i),
        )
        return embeddings[best]


class ViTAppearanceExtractor(AppearanceExtractor):
    """SRITrack DINOv3 ViT-B/16 native 768-dim extractor with CUDA FP16 batching.

    Defaults to CUDA acceleration with ``torch.cuda.amp.autocast()`` when a CUDA
    device is available, falling back to CPU when CUDA is unavailable (unless
    ``device="cuda"`` is explicitly requested).
    """

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        model_name: str | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        batch_size: int | None = None,
        input_size: tuple[int, int] = (384, 384),
        encoder: Callable[[np.ndarray], np.ndarray] | None = None,
        batch_encoder: Callable[[Sequence[np.ndarray]], np.ndarray] | None = None,
        projection: str | None = None,
    ) -> None:
        if len(input_size) != 2 or any(dim <= 0 or dim % 16 != 0 for dim in input_size):
            raise ValueError("input_size must be a pair of positive multiples of 16")
        if projection not in (None, "fc512"):
            raise ValueError("projection must be None or 'fc512'")
        resolved_name = model_name or _VIT_DINOV3_MODEL
        if projection == "fc512" and model_name is None:
            resolved_name = f"{_VIT_DINOV3_MODEL}-fc512"
        super().__init__(
            encoder=encoder,
            model_name=resolved_name,
            device=device or "auto",
            weights_path=weights_path,
            batch_encoder=batch_encoder,
            batch_size=batch_size,
            expected_dim=512 if projection == "fc512" else 768,
        )
        self._projection = projection
        self._requested_device = device
        self._use_fp16 = bool(use_fp16)
        self._input_size = (int(input_size[0]), int(input_size[1]))

    def _resolve_weights_path(self) -> Path:
        if self._weights_path is not None:
            if not self._weights_path.is_file():
                raise FileNotFoundError(f"ViT-B/16 weights not found: {self._weights_path}")
            return self._weights_path
        candidates = (
            Path(__file__).resolve().parents[2] / "models" / "model.pth.tar-60",
            Path("models/model.pth.tar-60").resolve(),
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"SRITrack ViT-B/16 weights not found at {candidates[0]}")

    def _load_encoder(self) -> Callable[[np.ndarray], np.ndarray]:
        if self._encoder is not None:
            return self._encoder
        if self._batch_encoder is not None:
            return super()._load_encoder()

        try:
            import torch
            import torchvision.transforms as t_transforms

            from app.features.models.vit_dinov3 import build_dinov3_vit_b16
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "ViTAppearanceExtractor needs compatible torch and torchvision; "
                "install them with `uv pip install torch torchvision` or inject an encoder"
            ) from exc

        if self._requested_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = self._requested_device
            if resolved_device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested for ViTAppearanceExtractor, but unavailable"
                )
        self._device = resolved_device

        weights_path = self._resolve_weights_path()
        model = build_dinov3_vit_b16(weights_path=weights_path)
        model.eval().to(resolved_device)

        fc = bn = None
        if self._projection == "fc512":
            from torch import nn

            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
            state = checkpoint.get("state_dict", checkpoint)
            cleaned = {}
            for key, value in state.items():
                key = key.removeprefix("module.").removeprefix("model.")
                cleaned[key] = value
            fc = nn.Linear(768, 512)
            fc.load_state_dict({"weight": cleaned["fc.0.weight"], "bias": cleaned["fc.0.bias"]})
            bn = nn.BatchNorm1d(512)
            bn.load_state_dict(
                {key[5:]: value for key, value in cleaned.items() if key.startswith("fc.1.")}
            )
            fc, bn = fc.to(resolved_device).eval(), bn.to(resolved_device).eval()

        preprocess = t_transforms.Compose(
            [
                t_transforms.Resize(self._input_size),
                t_transforms.ToTensor(),
                t_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        use_autocast = self._use_fp16 and resolved_device.startswith("cuda")

        def encode_batch(images: Sequence[np.ndarray]) -> np.ndarray:
            tensors = torch.stack([preprocess(Image.fromarray(img)) for img in images], dim=0).to(
                resolved_device, non_blocking=resolved_device.startswith("cuda")
            )
            autocast_ctx = torch.cuda.amp.autocast(enabled=True) if use_autocast else nullcontext()
            with torch.inference_mode():
                with autocast_ctx:
                    feats = model(tensors)
                    if fc is not None and bn is not None:
                        feats = bn(fc(feats.float()))
                normed = torch.nn.functional.normalize(feats.float(), dim=-1)
                return normed.detach().cpu().numpy()

        def encode(image: np.ndarray) -> np.ndarray:
            return encode_batch([image])[0]

        self._batch_encoder = encode_batch
        self._encoder = encode
        return encode
