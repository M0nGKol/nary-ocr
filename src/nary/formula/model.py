"""A small convolutional encoder and a small Transformer decoder, 8M parameters. Training only; the shipped model is ONNX."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

DIM, HEADS, LAYERS, MAX_LEN = 256, 8, 4, 200


class Block(nn.Module):                                  # ConvNeXt block
    def __init__(self, d: int):
        super().__init__()
        self.dw, self.norm = nn.Conv2d(d, d, 7, padding=3, groups=d), nn.GroupNorm(1, d)
        self.up, self.down = nn.Conv2d(d, 4 * d, 1), nn.Conv2d(4 * d, d, 1)
        self.scale = nn.Parameter(torch.full((d, 1, 1), 0.1))

    def forward(self, x):
        return x + self.scale * self.down(F.gelu(self.up(self.norm(self.dw(x)))))


def sinus(n: torch.Tensor, d: int) -> torch.Tensor:
    w = torch.exp(torch.arange(0, d, 2, device=n.device, dtype=torch.float32) * (-math.log(10000.0) / d))
    a = n.float()[:, None] * w[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Attention(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.h, self.q, self.kv, self.out = h, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def split(self, x):
        return x.unflatten(-1, (self.h, -1)).transpose(1, 2)

    def keys(self, x):
        k, v = self.kv(x).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, x, k, v, causal: bool = False, mask=None):
        y = F.scaled_dot_product_attention(self.split(self.q(x)), k, v, attn_mask=mask, is_causal=causal)
        return self.out(y.transpose(1, 2).flatten(2))


class Layer(nn.Module):
    def __init__(self, d: int, h: int, cross: bool, drop: float = 0.1):
        super().__init__()
        self.n1, self.self_attn = nn.LayerNorm(d), Attention(d, h)
        self.n2, self.cross = (nn.LayerNorm(d), Attention(d, h)) if cross else (None, None)
        self.n3, self.ff, self.drop = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)), nn.Dropout(drop)


class FormulaReader(nn.Module):
    """images (B, 1, H, W) in 0..1, 1 = ink, H and W multiples of 8 -> LaTeX token logits."""

    def __init__(self, vocab: int):
        super().__init__()
        c = (48, 96, 192)
        self.stem = nn.Sequential(nn.Conv2d(1, c[0], 3, 2, 1), nn.GroupNorm(1, c[0]), Block(c[0]), Block(c[0]),
                                  nn.Conv2d(c[0], c[1], 2, 2), nn.GroupNorm(1, c[1]), *[Block(c[1]) for _ in range(3)],
                                  nn.Conv2d(c[1], c[2], 2, 2), nn.GroupNorm(1, c[2]), *[Block(c[2]) for _ in range(6)])
        self.proj = nn.Conv2d(c[2], DIM, 1)
        self.enc, self.enc_norm = nn.ModuleList([Layer(DIM, HEADS, False) for _ in range(2)]), nn.LayerNorm(DIM)
        self.emb, self.pos = nn.Embedding(vocab, DIM), nn.Parameter(torch.randn(MAX_LEN, DIM) * 0.02)
        self.dec, self.dec_norm = nn.ModuleList([Layer(DIM, HEADS, True) for _ in range(LAYERS)]), nn.LayerNorm(DIM)
        nn.init.normal_(self.emb.weight, std=0.02)

    def encode(self, x):
        x = self.proj(self.stem(x))
        h, w = x.shape[2], x.shape[3]
        py, px = sinus(torch.arange(h, device=x.device), DIM // 2), sinus(torch.arange(w, device=x.device), DIM // 2)
        pos = torch.cat([py[:, None].expand(h, w, DIM // 2), px[None].expand(h, w, DIM // 2)], -1).reshape(1, h * w, DIM)
        x = x.flatten(2).transpose(1, 2) + pos.to(x.dtype)
        for m in self.enc:
            y = m.n1(x)
            x = x + m.drop(m.self_attn(y, *m.self_attn.keys(y)))
            x = x + m.drop(m.ff(m.n3(x)))
        return self.enc_norm(x)

    def forward(self, images, ids):
        """Teacher forcing: ids (B, T) start with BOS; the logits at t predict ids[t + 1]."""
        mem = self.encode(images)
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for m in self.dec:
            y = m.n1(x)
            x = x + m.drop(m.self_attn(y, *m.self_attn.keys(y), causal=True))
            x = x + m.drop(m.cross(m.n2(x), *m.cross.keys(mem)))
            x = x + m.drop(m.ff(m.n3(x)))
        return self.dec_norm(x) @ self.emb.weight.T


class EncoderExport(nn.Module):
    """image -> the keys and values of every decoder layer's look at the picture, computed once per formula."""

    def __init__(self, m: FormulaReader):
        super().__init__()
        self.m = m

    def forward(self, images):
        mem = self.m.encode(images)
        kv = [d.cross.keys(mem) for d in self.m.dec]
        return torch.stack([k for k, _ in kv]), torch.stack([v for _, v in kv])


class StepExport(nn.Module):
    """One token more: (token, past keys and values) -> logits, and the past with this token added."""

    def __init__(self, m: FormulaReader):
        super().__init__()
        self.m = m

    def forward(self, token, cross_k, cross_v, past_k, past_v):
        n = past_k.shape[3]
        x = self.m.emb(token) + self.m.pos[n:n + 1]
        ks, vs = [], []
        for i, m in enumerate(self.m.dec):
            y = m.n1(x)
            k, v = m.self_attn.keys(y)
            k, v = torch.cat([past_k[i], k], 2), torch.cat([past_v[i], v], 2)
            ks.append(k), vs.append(v)
            x = x + m.self_attn(y, k, v)
            x = x + m.cross(m.n2(x), cross_k[i], cross_v[i])
            x = x + m.ff(m.n3(x))
        return (self.m.dec_norm(x) @ self.m.emb.weight.T)[:, 0], torch.stack(ks), torch.stack(vs)
