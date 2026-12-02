from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from app.features.models.ebqwen import EBQwenBF16, _decode_completed_answers, ebqwen_model_record


def test_only_completed_generated_answers_are_scored():
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(str, ids)))
    tokens = torch.tensor([[3, 2, 7, 9], [3, 1, 5, 4], [3, 0, 9, 8]])
    logits = torch.full((3, 3, 10), -10.0)
    logits.scatter_(2, tokens[:, 1:, None], 10.0)
    output = SimpleNamespace(sequences=tokens, scores=logits.unbind(dim=1))
    assert _decode_completed_answers(output, tokenizer, 1, {9}) == [
        ("27", 1.0),
        ("", 0.0),
        ("0", 1.0),
    ]


def test_rejects_checkpoint_with_untrusted_shard(tmp_path):
    for name in ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ebqwen_model_record(tmp_path)


def test_published_sampling_defaults_do_not_override_greedy_decoding(tmp_path):
    pytest.importorskip("transformers")
    backend = EBQwenBF16(tmp_path, "cpu")
    tokens = torch.tensor([[1, 7, 9]])
    scores = torch.full((1, 2, 10), -10.0)
    scores.scatter_(2, tokens[:, 1:, None], 10.0)

    def generate(*, generation_config, use_model_defaults, pixel_values, **_):
        assert use_model_defaults is False
        assert generation_config.do_sample is False
        assert pixel_values.dtype == torch.bfloat16
        return SimpleNamespace(sequences=tokens, scores=scores.unbind(dim=1))

    class Inputs(dict):
        def to(self, _device):
            return self

    class Processor:
        tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **_: str(ids[0]))

        def __call__(self, *, images, **_):
            assert images[0].size == (28, 142)
            return Inputs(input_ids=tokens[:, :1], pixel_values=torch.ones(1))

    backend._model = SimpleNamespace(
        generation_config=SimpleNamespace(bos_token_id=1, eos_token_id=9, do_sample=True),
        generate=generate,
    )
    backend._processor = Processor()
    backend._prompt = "prompt"
    assert backend.predict([Image.new("RGB", (24, 121))]) == [("7", 1.0)]
