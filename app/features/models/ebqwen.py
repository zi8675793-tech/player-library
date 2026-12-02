"""Offline BF16 inference for the pinned E-BARD jersey recognition model."""

import hashlib
import math
import platform
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

MODEL_ID = "GabrieleGiudici/EBQwen2.5-VL-3B"
MODEL_REVISION = "c6a93cbb325f9d20236f85bcaba7827a2808443e"
MODEL_DIRECTORY = Path(__file__).resolve().parents[3] / "models" / "EBQwen2.5-VL-3B"
MODEL_SHARDS = {
    "model-00001-of-00002.safetensors": "2b9e0d26a05aa59a68fe9e36926c2fc96c45b48385aef122190048fcd6745944",
    "model-00002-of-00002.safetensors": "7b485b303697c08f326bbfa30dd9d52e3cf9788e39994c6ddfa2dffaa953d45a",
}
_PROMPT = (
    "What is the jersey number of the player in this image? "
    "Reply with only the digits. If the number is unreadable or ambiguous, reply NaN."
)


def _minimum_patch_image(image: Image.Image) -> Image.Image:
    width, height = image.size
    patch_side = 28
    if min(width, height) >= patch_side:
        return image
    scale = patch_side / min(width, height)
    size = (max(patch_side, math.ceil(width * scale)), max(patch_side, math.ceil(height * scale)))
    return image.resize(size, Image.Resampling.BICUBIC)


def ebqwen_model_record(weights_path: Path | None) -> dict:
    directory = (weights_path or MODEL_DIRECTORY).resolve()
    if (
        not (directory / "config.json").is_file()
        or not (directory / "model.safetensors.index.json").is_file()
    ):
        raise FileNotFoundError(
            f"EBQwen checkpoint not found at {directory}; see docs/ebqwen-vit-default.md"
        )
    for name, expected in MODEL_SHARDS.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"EBQwen checkpoint SHA-256 mismatch: {directory / name}")
    return {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "directory": str(directory),
        "weight_sha256": MODEL_SHARDS.copy(),
    }


def validate_bf16_device(device: str) -> None:
    import torch

    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("EBQwen requires a BF16-capable CUDA GPU for --device cuda")
    if device == "mps" and (
        not torch.backends.mps.is_available() or int(platform.mac_ver()[0].split(".")[0]) < 14
    ):
        raise RuntimeError("EBQwen BF16 on MPS requires macOS 14 or newer")


def _decode_completed_answers(output, tokenizer, prompt_width: int, eos_ids: set[int]):
    """Score only completed answers using the unmasked generated-token probabilities."""
    import torch

    answer_ids = output.sequences[:, prompt_width:]
    step_log_probs = torch.stack(
        [
            logits.float().log_softmax(dim=-1).gather(1, answer_ids[:, step, None]).squeeze(1)
            for step, logits in enumerate(output.scores)
        ],
        dim=1,
    )
    answers = []
    for tokens, log_probs in zip(answer_ids.tolist(), step_log_probs.tolist(), strict=True):
        end = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
        if end is None:
            answers.append(("", 0.0))
            continue
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False).strip()
        score = sum(log_probs[: end + 1])
        answers.append((text, float(torch.tensor(score).exp().item())))
    return answers


class EBQwenBF16:
    """Generate one answer per torso crop, with batched independent prompts."""

    def __init__(self, directory: Path, device: str) -> None:
        self.directory = directory
        self.device = device
        self._model = None

    def _load(self) -> None:
        import torch

        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("Install EBQwen dependencies from requirements-ebqwen.txt") from exc

        validate_bf16_device(self.device)
        self._processor = AutoProcessor.from_pretrained(
            self.directory,
            local_files_only=True,
            use_fast=False,
            min_pixels=56**2,
            max_pixels=224**2,
        )
        self._processor.tokenizer.padding_side = "left"
        self._prompt = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": _PROMPT}],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.directory,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation="sdpa",
        ).eval()

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        import torch

        if not images:
            return []
        if self._model is None:
            self._load()
        from transformers import GenerationConfig

        model = self._model
        inputs = self._processor(
            text=[self._prompt] * len(images),
            images=[_minimum_patch_image(image) for image in images],
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        eos = model.generation_config.eos_token_id
        generation = GenerationConfig(
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=eos,
            pad_token_id=self._processor.tokenizer.pad_token_id,
            max_new_tokens=5,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        with torch.inference_mode():
            output = model.generate(
                **inputs, generation_config=generation, use_model_defaults=False
            )
        return _decode_completed_answers(
            output,
            self._processor.tokenizer,
            inputs["input_ids"].shape[1],
            {eos} if isinstance(eos, int) else set(eos),
        )
