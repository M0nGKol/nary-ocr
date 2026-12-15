"""Row-attention pooling and the CTC heads (compositional, or plain for ablation A5).

Shapes: B batch, C channels, T columns (time steps), V vocabulary size, P parts.
"""
from __future__ import annotations

import math
import re

import torch
from torch import nn

PART_RE = re.compile("្.|.", re.S)


class RowAttentionPool(nn.Module):
    """(B, R, T, C) -> (B, T, C): squeezes the encoder's rows (3) into one per column.

    A learned selecting token scores each row of each column, so stacked subscripts are not
    blurred away the way averaging would (SVTRv2's vertical rearranging step).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim)
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.key(self.norm(x)) @ self.query / math.sqrt(x.shape[-1])
        weights = scores.softmax(dim=1).unsqueeze(-1)
        return self.out_norm((weights * x).sum(dim=1))


def unit_parts(units: list[str], specials: int) -> tuple[list[str], list[list[int]]]:
    """Split each unit into parts: the base character, each subscript (coeng + consonant) and each
    other mark. Specials and single characters are their own part."""
    names: dict[str, int] = {}
    per_unit = []
    for i, u in enumerate(units):
        parts = [f"<{u}>"] if i < specials else (PART_RE.findall(u) or [u])
        per_unit.append([names.setdefault(p, len(names)) for p in parts])
    return list(names), per_unit


class CompositionalCTCHead(nn.Module):
    """(B, T, C) -> CTC logits (B, T, V).

    Each unit's output weight is the sum of its parts' embeddings plus a learned residual
    (starting at residual_init), so rare clusters share what the model learns about their parts.
    `weight()` gives the composed (V, C) matrix, which export folds into a plain linear layer.
    """

    def __init__(self, dim: int, units: list[str], residual_init: float = 0.0, specials: int = 5):
        super().__init__()
        names, per_unit = unit_parts(units, specials)
        incidence = torch.zeros(len(units), len(names))
        for i, ids in enumerate(per_unit):
            for j in ids:
                incidence[i, j] += 1.0
        self.register_buffer("incidence", incidence, persistent=False)
        self.parts = nn.Parameter(torch.randn(len(names), dim) * 0.02)
        self.residual = nn.Parameter(torch.full((len(units), dim), float(residual_init)))
        self.bias = nn.Parameter(torch.zeros(len(units)))
        self.num_parts = len(names)

    def weight(self) -> torch.Tensor:
        return self.incidence.to(self.parts.dtype) @ self.parts + self.residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight().to(x.dtype).t() + self.bias.to(x.dtype)


class PlainCTCHead(nn.Linear):
    """Independent weight per unit; the baseline for ablation A5."""

    def __init__(self, dim: int, units: list[str], **_):
        super().__init__(dim, len(units))
        nn.init.trunc_normal_(self.weight, std=0.02)
        nn.init.zeros_(self.bias)
