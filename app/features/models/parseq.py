"""Pure-PyTorch PARSeq scene text recognition backbone for basketball jersey OCR.

Implements the Permutation Language Modeling (PARSeq) architecture compatible
with ``baudm/parseq`` checkpoints (``parseq-bb5792a6.pt``) without requiring
``timm`` or ``pytorch_lightning`` at inference time. Supports custom digit-only
tokenizers (``0-9`` + ``[E]`` empty/unreadable rejection) and remapping from
pretrained 94-character / 36-character checkpoints.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

BASKETBALL_DIGIT_CHARSET = "0123456789"
PRETRAINED_CHARSET_94 = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)
PRETRAINED_CHARSET_36 = "0123456789abcdefghijklmnopqrstuvwxyz"


class DigitTokenizer:
    """PARSeq-compatible tokenizer with [E] (EOS/empty), charset, [B] (begin), [P] (PAD)."""

    EOS = "[E]"
    BOS = "[B]"
    PAD = "[P]"

    def __init__(self, charset: str = BASKETBALL_DIGIT_CHARSET) -> None:
        if not charset or len(set(charset)) != len(charset):
            raise ValueError("charset must be nonempty with unique characters")
        self.charset = charset
        specials_first = (self.EOS,)
        specials_last = (self.BOS, self.PAD)
        self._itos = specials_first + tuple(charset) + specials_last
        self._stoi = {s: i for i, s in enumerate(self._itos)}
        self.eos_id, self.bos_id, self.pad_id = (
            self._stoi[self.EOS],
            self._stoi[self.BOS],
            self._stoi[self.PAD],
        )

    def __len__(self) -> int:
        return len(self._itos)

    def _tok2ids(self, tokens: str) -> list[int]:
        return [self._stoi[s] for s in tokens]

    def _ids2tok(self, token_ids: list[int], join: bool = True) -> str | list[str]:
        tokens = [self._itos[i] for i in token_ids]
        return "".join(tokens) if join else tokens

    def encode(self, labels: list[str], device: torch.device | None = None) -> Tensor:
        batch = [
            torch.as_tensor(
                [self.bos_id] + self._tok2ids(y) + [self.eos_id],
                dtype=torch.long,
                device=device,
            )
            for y in labels
        ]
        return pad_sequence(batch, batch_first=True, padding_value=self.pad_id)

    def _filter(self, probs: Tensor, ids: Tensor) -> tuple[Tensor, list[int]]:
        id_list = ids.tolist()
        try:
            eos_idx = id_list.index(self.eos_id)
        except ValueError:
            eos_idx = len(id_list)
        return probs[: eos_idx + 1], id_list[:eos_idx]

    def decode(self, token_dists: Tensor, raw: bool = False) -> tuple[list[str], list[Tensor]]:
        batch_tokens: list[str] = []
        batch_probs: list[Tensor] = []
        for dist in token_dists:
            probs, ids = dist.max(-1)
            if not raw:
                probs, ids = self._filter(probs, ids)
            tokens = self._ids2tok(ids, not raw)
            assert isinstance(tokens, str)
            batch_tokens.append(tokens)
            batch_probs.append(probs)
        return batch_tokens, batch_probs


class _PatchEmbed(nn.Module):
    """2D patch embedding matching timm's PatchEmbed."""

    def __init__(
        self,
        img_size: tuple[int, int] = (32, 128),
        patch_size: tuple[int, int] = (4, 8),
        in_chans: int = 3,
        embed_dim: int = 384,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _ViTAttention(nn.Module):
    """Multi-head self-attention matching timm's Attention."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(out.transpose(1, 2).reshape(bsz, seq_len, channels))


class _ViTMlp(nn.Module):
    """Feed-forward network matching timm's Mlp."""

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ViTBlock(nn.Module):
    """Transformer block matching timm's VisionTransformer Block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _ViTAttention(dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _ViTMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Encoder(nn.Module):
    """ViT encoder without CLS token matching PARSeq's timm VisionTransformer."""

    def __init__(
        self,
        img_size: tuple[int, int] = (32, 128),
        patch_size: tuple[int, int] = (4, 8),
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.blocks = nn.Sequential(
            *[_ViTBlock(embed_dim, num_heads, mlp_ratio, qkv_bias=qkv_bias) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        return self.norm(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_features(x)


class DecoderLayer(nn.Module):
    """Pre-LN two-stream XLNet-style Transformer decoder layer matching PARSeq."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm_q = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm_c = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward_stream(
        self,
        tgt: Tensor,
        tgt_norm: Tensor,
        tgt_kv: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None,
        tgt_key_padding_mask: Tensor | None,
    ) -> Tensor:
        tgt2, _ = self.self_attn(
            tgt_norm,
            tgt_kv,
            tgt_kv,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        tgt = tgt + self.dropout1(tgt2)
        tgt2, _ = self.cross_attn(self.norm1(tgt), memory, memory, need_weights=False)
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(tgt)))))
        return tgt + self.dropout3(tgt2)

    def forward(
        self,
        query: Tensor,
        content: Tensor,
        memory: Tensor,
        query_mask: Tensor | None = None,
        content_mask: Tensor | None = None,
        content_key_padding_mask: Tensor | None = None,
        update_content: bool = True,
    ) -> tuple[Tensor, Tensor]:
        query_norm = self.norm_q(query)
        content_norm = self.norm_c(content)
        query = self.forward_stream(
            query, query_norm, content_norm, memory, query_mask, content_key_padding_mask
        )
        if update_content:
            content = self.forward_stream(
                content,
                content_norm,
                content_norm,
                memory,
                content_mask,
                content_key_padding_mask,
            )
        return query, content


class Decoder(nn.Module):
    """Stack of PARSeq DecoderLayers."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, depth: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query: Tensor,
        content: Tensor,
        memory: Tensor,
        query_mask: Tensor | None = None,
        content_mask: Tensor | None = None,
        content_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        for i, mod in enumerate(self.layers):
            last = i == len(self.layers) - 1
            query, content = mod(
                query,
                content,
                memory,
                query_mask,
                content_mask,
                content_key_padding_mask,
                update_content=not last,
            )
        return self.norm(query)


class TokenEmbedding(nn.Module):
    """Scaled token embedding matching PARSeq."""

    def __init__(self, charset_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(charset_size, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, tokens: Tensor) -> Tensor:
        return math.sqrt(self.embed_dim) * self.embedding(tokens)


class PARSeq(nn.Module):
    """PARSeq scene text recognition model."""

    def __init__(
        self,
        num_tokens: int = 13,
        max_label_length: int = 25,
        img_size: tuple[int, int] = (32, 128),
        patch_size: tuple[int, int] = (4, 8),
        embed_dim: int = 384,
        enc_num_heads: int = 6,
        enc_mlp_ratio: int = 4,
        enc_depth: int = 12,
        dec_num_heads: int = 12,
        dec_mlp_ratio: int = 4,
        dec_depth: int = 1,
        decode_ar: bool = True,
        refine_iters: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_label_length = max_label_length
        self.decode_ar = decode_ar
        self.refine_iters = refine_iters

        self.encoder = Encoder(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=enc_depth,
            num_heads=enc_num_heads,
            mlp_ratio=enc_mlp_ratio,
        )
        self.decoder = Decoder(
            d_model=embed_dim,
            nhead=dec_num_heads,
            dim_feedforward=embed_dim * dec_mlp_ratio,
            dropout=dropout,
            depth=dec_depth,
        )
        self.head = nn.Linear(embed_dim, num_tokens - 2)
        self.text_embed = TokenEmbedding(num_tokens, embed_dim)
        self.pos_queries = nn.Parameter(torch.Tensor(1, max_label_length + 1, embed_dim))
        self.dropout = nn.Dropout(p=dropout)
        self._init_non_encoder_weights()

    def _init_non_encoder_weights(self) -> None:
        for name, module in self.named_modules():
            if name.startswith("encoder"):
                continue
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
        nn.init.trunc_normal_(self.pos_queries, std=0.02)

    @property
    def _device(self) -> torch.device:
        return next(self.head.parameters(recurse=False)).device

    def encode(self, img: Tensor) -> Tensor:
        return self.encoder(img)

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        tgt_padding_mask: Tensor | None = None,
        tgt_query: Tensor | None = None,
        tgt_query_mask: Tensor | None = None,
    ) -> Tensor:
        bsz, seq_len = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])
        tgt_emb = self.pos_queries[:, : seq_len - 1] + self.text_embed(tgt[:, 1:])
        tgt_emb = self.dropout(torch.cat([null_ctx, tgt_emb], dim=1))
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :seq_len].expand(bsz, -1, -1)
        tgt_query = self.dropout(tgt_query)
        return self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)

    def forward(
        self,
        tokenizer: DigitTokenizer,
        images: Tensor,
        max_length: int | None = None,
        *,
        early_stop: bool | None = None,
    ) -> Tensor:
        testing = early_stop if early_stop is not None else (max_length is None)
        eff_max_len = (
            self.max_label_length if max_length is None else min(max_length, self.max_label_length)
        )
        bsz = images.shape[0]
        num_steps = eff_max_len + 1
        memory = self.encode(images)
        pos_queries = self.pos_queries[:, :num_steps].expand(bsz, -1, -1)
        tgt_mask = query_mask = torch.triu(
            torch.ones((num_steps, num_steps), dtype=torch.bool, device=self._device), 1
        )

        if self.decode_ar:
            tgt_in = torch.full(
                (bsz, num_steps), tokenizer.pad_id, dtype=torch.long, device=self._device
            )
            tgt_in[:, 0] = tokenizer.bos_id
            step_logits: list[Tensor] = []
            for i in range(num_steps):
                j = i + 1
                tgt_out = self.decode(
                    tgt_in[:, :j],
                    memory,
                    tgt_mask[:j, :j],
                    tgt_query=pos_queries[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )
                p_i = self.head(tgt_out)
                step_logits.append(p_i)
                if j < num_steps:
                    tgt_in[:, j] = p_i[:, 0, :].argmax(-1)
                    if testing and (tgt_in == tokenizer.eos_id).any(dim=-1).all():
                        break
            logits = torch.cat(step_logits, dim=1)
        else:
            tgt_in = torch.full((bsz, 1), tokenizer.bos_id, dtype=torch.long, device=self._device)
            tgt_out = self.decode(tgt_in, memory, tgt_query=pos_queries)
            logits = self.head(tgt_out)

        if self.refine_iters:
            query_mask[
                torch.triu(
                    torch.ones(num_steps, num_steps, dtype=torch.bool, device=self._device), 2
                )
            ] = 0
            bos = torch.full((bsz, 1), tokenizer.bos_id, dtype=torch.long, device=self._device)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                tgt_padding_mask = (tgt_in == tokenizer.eos_id).int().cumsum(-1) > 0
                tgt_out = self.decode(
                    tgt_in,
                    memory,
                    tgt_mask,
                    tgt_padding_mask,
                    pos_queries,
                    query_mask[:, : tgt_in.shape[1]],
                )
                logits = self.head(tgt_out)
        return logits


def extract_parseq_state_dict(raw_checkpoint: Any) -> dict[str, Tensor]:
    """Extract a clean PARSeq model state_dict from raw or Lightning checkpoints."""
    if isinstance(raw_checkpoint, dict) and "state_dict" in raw_checkpoint:
        state_dict = raw_checkpoint["state_dict"]
    elif isinstance(raw_checkpoint, dict):
        state_dict = raw_checkpoint
    else:
        raise ValueError("Unsupported PARSeq checkpoint format")

    cleaned: dict[str, Tensor] = {}
    for key, value in state_dict.items():
        if not isinstance(value, Tensor):
            continue
        k = key[len("model.") :] if key.startswith("model.") else key
        cleaned[k] = value
    return cleaned


def _infer_source_charset(num_tokens: int) -> str:
    if num_tokens == len(BASKETBALL_DIGIT_CHARSET) + 3:
        return BASKETBALL_DIGIT_CHARSET
    if num_tokens == len(PRETRAINED_CHARSET_36) + 3:
        return PRETRAINED_CHARSET_36
    if num_tokens == len(PRETRAINED_CHARSET_94) + 3:
        return PRETRAINED_CHARSET_94
    raise ValueError(f"Unsupported source token count in PARSeq checkpoint: {num_tokens}")


def remap_parseq_state_dict(
    state_dict: dict[str, Tensor],
    *,
    target_charset: str = BASKETBALL_DIGIT_CHARSET,
    source_charset: str | None = None,
) -> dict[str, Tensor]:
    """Slice head & text_embed rows to match a specialized target charset."""
    if "text_embed.embedding.weight" not in state_dict:
        raise ValueError("Missing text_embed.embedding.weight in PARSeq checkpoint")
    src_embed = state_dict["text_embed.embedding.weight"]
    src_charset = source_charset or _infer_source_charset(src_embed.shape[0])
    if src_charset == target_charset:
        return dict(state_dict)

    src_tok = DigitTokenizer(src_charset)
    tgt_tok = DigitTokenizer(target_charset)
    embed_idx = torch.tensor([src_tok._stoi[ch] for ch in tgt_tok._itos], dtype=torch.long)
    head_idx = torch.tensor(
        [src_tok._stoi[ch] for ch in tgt_tok._itos[:-2]],
        dtype=torch.long,
    )

    remapped = OrderedDict(state_dict)
    remapped["text_embed.embedding.weight"] = src_embed[embed_idx].clone()
    remapped["head.weight"] = state_dict["head.weight"][head_idx].clone()
    remapped["head.bias"] = state_dict["head.bias"][head_idx].clone()
    return remapped


def load_parseq_state_dict(
    model: PARSeq,
    checkpoint_path: str | Path,
    *,
    target_charset: str = BASKETBALL_DIGIT_CHARSET,
) -> list[str]:
    """Load fine-tuned or pretrained PARSeq weights into ``model``."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"PARSeq weights not found: {path}")
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(path, map_location="cpu", weights_only=False)

    src_charset = raw.get("charset") if isinstance(raw, dict) else None
    sd = extract_parseq_state_dict(raw)
    sd = remap_parseq_state_dict(sd, target_charset=target_charset, source_charset=src_charset)
    model_sd = model.state_dict()
    missing = [k for k in model_sd if k not in sd or sd[k].shape != model_sd[k].shape]
    if missing:
        raise ValueError(f"PARSeq checkpoint {path} missing/mismatched keys: {missing[:5]}")
    model.load_state_dict(sd, strict=True)
    return list(model_sd.keys())


def build_parseq(
    weights_path: str | Path | None = None,
    *,
    charset: str = BASKETBALL_DIGIT_CHARSET,
    max_label_length: int = 25,
    img_size: tuple[int, int] = (32, 128),
    decode_ar: bool = True,
    refine_iters: int = 1,
    dropout: float = 0.1,
) -> tuple[PARSeq, DigitTokenizer]:
    """Build a PARSeq model + DigitTokenizer and optionally load weights."""
    tokenizer = DigitTokenizer(charset)
    model = PARSeq(
        num_tokens=len(tokenizer),
        max_label_length=max_label_length,
        img_size=img_size,
        decode_ar=decode_ar,
        refine_iters=refine_iters,
        dropout=dropout,
    )
    if weights_path is not None:
        load_parseq_state_dict(model, weights_path, target_charset=charset)
    return model, tokenizer
