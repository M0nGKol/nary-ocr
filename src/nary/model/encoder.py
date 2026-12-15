"""Encoder: a conv stem, then three stages that mix convolution and attention (SVTRv2-style).

Shapes: B batch, W image width, T = W/8 columns, C channels (a different width per stage).
Blocks work channels-last, (B, H, W, C).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def valid_columns(widths: torch.Tensor, stride: int) -> torch.Tensor:
    return torch.div(widths + stride - 1, stride, rounding_mode="floor")


def column_mask(widths: torch.Tensor | None, stride: int, columns: int) -> torch.Tensor | None:
    if widths is None:
        return None
    cols = valid_columns(widths, stride).clamp(1, columns)
    return torch.arange(columns, device=widths.device)[None, :] < cols[:, None]


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class ConvMixer(nn.Module):
    """Grouped k x k convolutions (groups = channels / 32) with GELU between them."""

    def __init__(self, dim: int, kernel: list[int], groups: int, layers: int = 2):
        super().__init__()
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.convs = nn.ModuleList(nn.Conv2d(dim, dim, tuple(kernel), padding=pad, groups=groups)
                                   for _ in range(layers))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        y = x.permute(0, 3, 1, 2)
        for i, conv in enumerate(self.convs):
            y = conv(self.act(y) if i else y)
        return y.permute(0, 2, 3, 1)


class Attention(nn.Module):
    """Global multi-head self-attention over all H x W positions; padded columns are masked out."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        B, H, W, C = x.shape
        qkv = self.qkv(x.reshape(B, H * W, C)).reshape(B, H * W, 3, self.heads, C // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, :].expand(B, H, W).reshape(B, 1, 1, H * W)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(y.transpose(1, 2).reshape(B, H, W, C))


class Block(nn.Module):
    def __init__(self, dim: int, mixer: str, heads: int, conv_kernel: list[int], conv_groups: int,
                 conv_layers: int, mlp_ratio: float, drop_path: float, layer_scale: float | None = None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = (Attention(dim, heads) if mixer == "attn"
                      else ConvMixer(dim, conv_kernel, conv_groups, conv_layers))
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = DropPath(drop_path)
        self.gamma1 = nn.Parameter(torch.full((dim,), layer_scale)) if layer_scale else None
        self.gamma2 = nn.Parameter(torch.full((dim,), layer_scale)) if layer_scale else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        y = self.mixer(self.norm1(x), mask)
        x = x + self.drop_path(y * self.gamma1 if self.gamma1 is not None else y)
        y = self.mlp(self.norm2(x))
        return x + self.drop_path(y * self.gamma2 if self.gamma2 is not None else y)


class Downsample(nn.Module):
    def __init__(self, cin: int, cout: int, stride: list[int]):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=tuple(stride), padding=1)
        self.norm = nn.LayerNorm(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))


class Encoder(nn.Module):
    """(B, 1, 48, W) grey line image -> (B, 3, W/8, C) channels-last feature map.

    stem     two 3x3 convs, stride 2, BatchNorm, GELU              -> (B, 12, W/4, C0)
    stage 1  convolution blocks, then downsample (2, 2)             -> (B, 6, W/8, C1)
    stage 2  convolution then attention blocks, downsample (2, 1)   -> (B, 3, W/8, C2)
    modality embedding added (print, scene, handwriting, whiteboard, generic)
    stage 3  attention blocks                                       -> (B, 3, W/8, C2)

    No absolute position encoding, so any width works. `widths` (the real pixel width of
    each line before right padding) masks padded columns out of attention.
    """

    def __init__(self, in_channels: int, stem_channels: list[int], dims: list[int],
                 depths: list[int], mixers: list[list[str]], num_modalities: int = 5,
                 drop_path: float = 0.1, conv_kernel: list[int] = (5, 5),
                 groups_per_channel: float = 1 / 32, conv_layers: int = 2,
                 heads_per_channel: float = 1 / 32, downsample_strides=((2, 2), (2, 1)),
                 mlp_ratio: float = 4.0, layer_scale: float | None = None):
        super().__init__()
        c0, c1 = stem_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, 3, 2, 1), nn.BatchNorm2d(c0), nn.GELU(),
            nn.Conv2d(c0, c1, 3, 2, 1), nn.BatchNorm2d(c1), nn.GELU())
        self.stem_proj = nn.Identity() if c1 == dims[0] else nn.Linear(c1, dims[0])
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stages, self.downs, k = nn.ModuleList(), nn.ModuleList(), 0
        for i, (dim, depth, kinds) in enumerate(zip(dims, depths, mixers)):
            assert len(kinds) == depth, f"stage {i}: {len(kinds)} mixers for depth {depth}"
            heads = max(1, round(dim * heads_per_channel))
            groups = max(1, round(dim * groups_per_channel))
            self.stages.append(nn.ModuleList(
                Block(dim, kind, heads, list(conv_kernel), groups, conv_layers, mlp_ratio, rates[k + j],
                      layer_scale if kind == "attn" else None)
                for j, kind in enumerate(kinds)))
            k += depth
            if i < len(dims) - 1:
                self.downs.append(Downsample(dim, dims[i + 1], list(downsample_strides[i])))
        self.modality = nn.Embedding(num_modalities, dims[-1])
        nn.init.normal_(self.modality.weight, std=0.02)
        self.norm = nn.LayerNorm(dims[-1])
        self.out_dim = dims[-1]
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, images: torch.Tensor, modality: torch.Tensor,
                widths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """images (B, 1, 48, W), modality ids (B,), widths (B,) -> features (B, 3, W/8, C), mask (B, W/8)"""
        x = self.stem_proj(self.stem(images).permute(0, 2, 3, 1))
        stride = images.shape[-1] // x.shape[2]
        for i, blocks in enumerate(self.stages):
            if i == len(self.stages) - 1:
                x = x + self.modality(modality)[:, None, None, :]
            mask = column_mask(widths, stride, x.shape[2])
            for block in blocks:
                x = block(x, mask)
            if i < len(self.downs):
                x = self.downs[i](x)
                stride = images.shape[-1] // x.shape[2]
        return self.norm(x), column_mask(widths, stride, x.shape[2])


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

