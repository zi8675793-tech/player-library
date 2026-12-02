"""DINOv3 ViT-B/16 ReID backbone compatible with SRITrack checkpoints.

Implements the pure-PyTorch Vision Transformer architecture corresponding to
``timm``'s ``vit_base_patch16_dinov3.lvd1689m`` (used by SRITrack's
``dinov3_vit_b_16``), returning native 768-dimensional features without
the 512-dim projection head.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rot_embed_cat(
    x: torch.Tensor,
    emb: torch.Tensor,
    *,
    half: bool = True,
) -> torch.Tensor:
    sin_emb, cos_emb = emb.chunk(2, dim=-1)
    if half:
        out = x * cos_emb + _rope_rotate_half(x) * sin_emb
    else:
        rot = torch.stack([-x[..., 1::2], x[..., ::2]], -1).reshape(x.shape)
        out = x * cos_emb + rot * sin_emb
    return out.to(dtype=x.dtype)


class RotaryEmbeddingDinoV3(nn.Module):
    """2D Rotary Position Embedding matching timm's DINOv3 port."""

    def __init__(self, dim: int = 64, temperature: float = 100.0) -> None:
        super().__init__()
        self.dim = dim
        self.temperature = float(temperature)
        self.register_buffer("periods", torch.empty(dim // 4), persistent=False)
        self._init_buffers()

    def _compute_periods(self, device: torch.device | str = "cpu") -> torch.Tensor:
        half_dim = self.dim // 4
        exponents = (
            2.0 * torch.arange(half_dim, device="cpu", dtype=torch.float32) / (self.dim // 2)
        )
        periods = self.temperature**exponents
        return periods.to(device=device, dtype=torch.float32)

    def _init_buffers(self) -> None:
        self.periods.copy_(self._compute_periods(device=self.periods.device))

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> RotaryEmbeddingDinoV3:
        module = super()._apply(fn, *args, **kwargs)
        if self.periods.dtype != torch.float32:
            self.register_buffer(
                "periods",
                self._compute_periods(device=self.periods.device),
                persistent=False,
            )
        return module

    def get_embed(self, shape: tuple[int, int]) -> torch.Tensor:
        h, w = shape
        t_h = torch.arange(0.5, h, device="cpu", dtype=torch.float32) / float(h)
        t_w = torch.arange(0.5, w, device="cpu", dtype=torch.float32) / float(w)
        grid = torch.stack(torch.meshgrid(t_h, t_w, indexing="ij"), dim=-1)
        coords = (2.0 * grid - 1.0).flatten(0, -2)  # (H*W, 2)
        coords = coords[:, :, None].to(device=self.periods.device, dtype=torch.float32)
        angles = (2.0 * math.pi * coords / self.periods[None, None, :]).flatten(1)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
        return torch.cat([sin, cos], dim=-1)


class _PatchEmbed(nn.Module):
    """2D patch embedding returning NHWC tokens for dynamic image sizes."""

    def __init__(
        self,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.permute(0, 2, 3, 1)  # NHWC


class _DinoV3Attention(nn.Module):
    """Multi-head self-attention with prefix-preserving DINOv3 RoPE."""

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        num_prefix_tokens: int = 5,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_prefix_tokens = num_prefix_tokens
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if rope is not None:
            npt = self.num_prefix_tokens
            q = torch.cat(
                [q[:, :, :npt, :], _apply_rot_embed_cat(q[:, :, npt:, :], rope, half=True)],
                dim=2,
            ).type_as(v)
            k = torch.cat(
                [k[:, :, :npt, :], _apply_rot_embed_cat(k[:, :, npt:, :], rope, half=True)],
                dim=2,
            ).type_as(v)

        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, channels)
        return self.proj(attn_out)


class _DinoV3Mlp(nn.Module):
    """Standard ViT feed-forward network matching timm Mlp."""

    def __init__(self, in_features: int = 768, hidden_features: int = 3072) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _DinoV3Block(nn.Module):
    """Pre-norm Transformer block with LayerScale matching timm EvaBlock."""

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_prefix_tokens: int = 5,
        init_values: float = 1e-5,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _DinoV3Attention(
            dim=dim,
            num_heads=num_heads,
            num_prefix_tokens=num_prefix_tokens,
            qkv_bias=qkv_bias,
        )
        self.gamma_1 = nn.Parameter(torch.full((dim,), init_values))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _DinoV3Mlp(dim, int(dim * mlp_ratio))
        self.gamma_2 = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.gamma_1 * self.attn(self.norm1(x), rope=rope)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class DINOv3ViTB16(nn.Module):
    """DINOv3 ViT-B/16 backbone outputting native 768-dim features."""

    feature_dim: int = 768

    def __init__(
        self,
        *,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_reg_tokens: int = 4,
        mlp_ratio: float = 4.0,
        init_values: float = 1e-5,
        qkv_bias: bool = False,
        global_pool: str = "avg",
    ) -> None:
        super().__init__()
        if global_pool not in {"avg", "token"}:
            raise ValueError(f"Unsupported global_pool: {global_pool!r}")
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + num_reg_tokens
        self.global_pool = global_pool

        self.patch_embed = _PatchEmbed(
            patch_size=patch_size,
            in_chans=3,
            embed_dim=embed_dim,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = (
            nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim)) if num_reg_tokens > 0 else None
        )
        self.rope = RotaryEmbeddingDinoV3(dim=embed_dim // num_heads, temperature=100.0)
        self.blocks = nn.ModuleList(
            [
                _DinoV3Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    num_prefix_tokens=self.num_prefix_tokens,
                    init_values=init_values,
                    qkv_bias=qkv_bias,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        bsz, gh, gw, channels = x.shape
        x = x.reshape(bsz, gh * gw, channels)
        rot_pos_embed = self.rope.get_embed((gh, gw))

        prefix = [self.cls_token.expand(bsz, -1, -1)]
        if self.reg_token is not None:
            prefix.append(self.reg_token.expand(bsz, -1, -1))
        x = torch.cat([*prefix, x], dim=1)

        for blk in self.blocks:
            x = blk(x, rope=rot_pos_embed)
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        if self.global_pool == "token":
            return tokens[:, 0]
        return tokens[:, self.num_prefix_tokens :].mean(dim=1)


def _extract_backbone_state_dict(raw_checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw_checkpoint, dict) and "state_dict" in raw_checkpoint:
        state_dict = raw_checkpoint["state_dict"]
    elif isinstance(raw_checkpoint, dict):
        state_dict = raw_checkpoint
    else:
        raise ValueError("Unsupported checkpoint format: expected dict or state_dict wrapper")

    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        k = key
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("model."):
            k = k[len("model.") :]
        # Discard SRITrack's 512-dim projection head (`fc.*`) and classifier (`classifier.*`, `head.*`)
        if k.startswith(("fc.", "classifier.", "head.")):
            continue
        cleaned[k] = value
    return cleaned


def load_sritrack_vit_b16_state_dict(
    model: DINOv3ViTB16,
    checkpoint_path: str | Path,
) -> list[str]:
    """Load SRITrack ``model.pth.tar-60`` backbone weights into ``DINOv3ViTB16``.

    Strips ``module.`` and ``model.`` prefixes and intentionally drops the 512-dim
    ``fc`` / ``classifier`` layers to preserve the native 768-dim representation.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"SRITrack ViT-B/16 checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Torchreid/SRITrack .pth.tar checkpoints may wrap metadata alongside state_dict.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    candidate_sd = _extract_backbone_state_dict(checkpoint)
    model_sd = model.state_dict()
    matched: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in candidate_sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            matched[k] = v

    missing = [k for k in model_sd if k not in matched]
    if missing:
        raise ValueError(
            f"Checkpoint {path} is missing {len(missing)} backbone keys (e.g. {missing[:5]})"
        )
    model.load_state_dict(matched, strict=True)
    return list(matched.keys())


def build_dinov3_vit_b16(
    weights_path: str | Path | None = None,
    *,
    global_pool: str = "avg",
) -> DINOv3ViTB16:
    """Build a 768-dim DINOv3 ViT-B/16 backbone and optionally load SRITrack weights."""
    model = DINOv3ViTB16(global_pool=global_pool)
    if weights_path is not None:
        load_sritrack_vit_b16_state_dict(model, weights_path)
    return model
