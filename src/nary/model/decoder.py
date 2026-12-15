"""Small autoregressive decoder, used to guide training and to rescore hard lines.

Shapes: B batch, R rows (3), T columns, S = R x T memory length, C channels, L target length,
V vocabulary size.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def sinusoid(positions: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device) / half)
    angles = positions.float()[:, None] * freq[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mem, mask=None, causal=False):
        B, L, D = x.shape
        q = self.q(x).view(B, L, self.heads, -1).transpose(1, 2)
        k, v = self.kv(mem).view(B, mem.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, L, D))


class DecoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, dropout: float):
        super().__init__()
        self.n1, self.self_attn = nn.LayerNorm(d), MultiHeadAttention(d, heads, dropout)
        self.n2, self.cross_attn = nn.LayerNorm(d), MultiHeadAttention(d, heads, dropout)
        self.n3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, memory_mask):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, causal=True))
        if memory is not None:
            x = x + self.drop(self.cross_attn(self.n2(x), memory, mask=memory_mask))
        return x + self.drop(self.ffn(self.n3(x)))


class Decoder(nn.Module):
    """Reads the encoder's stage-3 feature map (B, R, T, C), flattened to (B, S, C), and predicts
    unit ids after <bos>, ending with <eos>. Memory positions get a row embedding plus a sinusoidal
    column code, since the encoder has no absolute positions.

    With memory=None the cross-attention is skipped, so the same decoder can first be pretrained
    as a Khmer language model on plain text. The output layer is tied to the token embedding.
    """

    def __init__(self, vocab_size: int, layers: int = 2, d: int = 256, heads: int = 8,
                 ffn: int = 1024, max_len: int = 128, memory_dim: int = 256, dropout: float = 0.1,
                 max_rows: int = 8):
        super().__init__()
        self.d, self.max_len = d, max_len
        self.embed = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len + 1, d)
        self.mem_proj = nn.Identity() if memory_dim == d else nn.Linear(memory_dim, d)
        self.mem_row = nn.Embedding(max_rows, d)
        self.layers = nn.ModuleList(DecoderLayer(d, heads, ffn, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def memory(self, features: torch.Tensor, mask: torch.Tensor | None):
        """features (B, R, T, C), column mask (B, T) -> memory (B, S, d), attention mask (B, 1, 1, S)"""
        B, R, T, _ = features.shape
        m = self.mem_proj(features)
        m = m + self.mem_row.weight[:R, None, :] + sinusoid(torch.arange(T, device=m.device), self.d)[None]
        m = m.reshape(B, R * T, self.d)
        if mask is None:
            return m, None
        return m, mask[:, None, :].expand(B, R, T).reshape(B, 1, 1, R * T)

    def forward(self, tokens: torch.Tensor, features: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher forcing: tokens (B, L) starting with <bos> -> logits (B, L, V)."""
        L = tokens.shape[1]
        x = self.embed(tokens) + self.pos.weight[:L][None]
        memory, mem_mask = self.memory(features, mask) if features is not None else (None, None)
        for layer in self.layers:
            x = layer(x, memory, mem_mask)
        return self.norm(x) @ self.embed.weight.t() + self.out_bias

    @torch.no_grad()
    def generate(self, features: torch.Tensor, mask: torch.Tensor | None, bos: int, eos: int,
                 max_len: int | None = None) -> list[list[int]]:
        """Greedy decoding -> one id list per line, without <bos>/<eos>."""
        B = features.shape[0]
        tokens = torch.full((B, 1), bos, dtype=torch.long, device=features.device)
        done = torch.zeros(B, dtype=torch.bool, device=features.device)
        for _ in range(min(max_len or self.max_len, self.max_len)):
            nxt = self.forward(tokens, features, mask)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
            done |= nxt == eos
            if done.all():
                break
        out = []
        for row in tokens[:, 1:].tolist():
            out.append(row[: row.index(eos)] if eos in row else row)
        return out
