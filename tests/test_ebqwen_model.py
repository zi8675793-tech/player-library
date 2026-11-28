from types import SimpleNamespace

import pytest
import torch

from app.features.models.ebqwen import _decode_completed_answers, ebqwen_model_record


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
