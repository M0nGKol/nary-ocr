"""Text-line detector: a small DBNet (Liao et al., 2020, "Real-time Scene Text Detection with
Differentiable Binarization") for Khmer document lines, built for CPU.

    gray page (1 x H x W, H and W multiples of 32)
      -> backbone: stem to stride 4, then four stages at strides 4, 8, 16, 32 made of inverted
         residual blocks (1x1 expand, depthwise, 1x1 project). From stride 8 on the depthwise
         kernels are 3 x 7: wide, so a line's words join into one region across word gaps.
      -> FPN to `neck` channels, all levels upsampled to stride 4 and fused
      -> two heads, each up to full resolution with two transposed convolutions:
           prob   probability that a pixel is in a line's shrunk core (used at inference)
           thresh learned threshold map (training only, for the differentiable binarization)

Only `prob` is exported; inference is prob > 0.3 -> regions -> boxes grown back (postprocess.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

SIZES = {
    #        stem, stage channels,        blocks per stage, neck
    "tiny": (16, (24, 48, 96, 160), (1, 2, 3, 1), 48),
    "small": (24, (32, 64, 128, 192), (2, 3, 4, 2), 64),
}


def conv_bn(cin, cout, k=3, s=1, groups=1, act=True):
    pad = (k[0] // 2, k[1] // 2) if isinstance(k, tuple) else k // 2
    layers = [nn.Conv2d(cin, cout, k, s, pad, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride=1, expand=4, k=(3, 3)):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.body = nn.Sequential(
            conv_bn(cin, mid, 1),
            conv_bn(mid, mid, k, stride, groups=mid),
            conv_bn(mid, cout, 1, act=False),
        )

    def forward(self, x):
        y = self.body(x)
        return x + y if self.use_res else y


class Backbone(nn.Module):
    def __init__(self, stem, chans, blocks):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(1, stem, 3, 2), conv_bn(stem, stem, 3, 1, groups=stem),
                                  conv_bn(stem, chans[0], 1))
        self.stages = nn.ModuleList()
        cin = chans[0]
        for i, (c, n) in enumerate(zip(chans, blocks)):
            k = (3, 3) if i == 0 else (3, 7)
            layers = [InvertedResidual(cin, c, stride=2, k=k)]
            layers += [InvertedResidual(c, c, k=k) for _ in range(n - 1)]
            self.stages.append(nn.Sequential(*layers))
            cin = c

    def forward(self, x):
        x = self.stem(x)  # stride 2
        out = []
        for st in self.stages:  # strides 4, 8, 16, 32
            x = st(x)
            out.append(x)
        return out


class FPN(nn.Module):
    def __init__(self, chans, n):
        super().__init__()
        self.lateral = nn.ModuleList(conv_bn(c, n, 1) for c in chans)
        self.smooth = nn.ModuleList(nn.Sequential(conv_bn(n, n, 3, groups=n), conv_bn(n, n // 4, 1)) for _ in chans)
        self.fuse = conv_bn(n, n, 3)

    def forward(self, feats):
        lat = [m(f) for m, f in zip(self.lateral, feats)]
        for i in range(len(lat) - 2, -1, -1):
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="nearest")
        size = lat[0].shape[-2:]
        outs = [F.interpolate(s(x), size=size, mode="nearest") if i else s(x)
                for i, (s, x) in enumerate(zip(self.smooth, lat))]
        return self.fuse(torch.cat(outs, 1))


class Head(nn.Module):
    def __init__(self, n):
        super().__init__()
        m = n // 4
        self.body = nn.Sequential(
            conv_bn(n, m, 3),
            nn.ConvTranspose2d(m, m, 2, 2, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(m, 1, 2, 2),
        )

    def forward(self, x):
        return self.body(x)  # logits, full resolution


class LineDetector(nn.Module):
    def __init__(self, size: str = "small"):
        super().__init__()
        stem, chans, blocks, neck = SIZES[size]
        self.backbone = Backbone(stem, chans, blocks)
        self.neck = FPN(chans, neck)
        self.prob = Head(neck)
        self.thresh = Head(neck)
        # start the probability map near 1% so early training is not swamped by background
        nn.init.constant_(self.prob.body[-1].bias, -4.6)

    def forward(self, x: torch.Tensor, with_thresh: bool = True) -> dict:
        f = self.neck(self.backbone(x))
        out = {"prob_logits": self.prob(f)}
        if with_thresh:
            out["thresh"] = torch.sigmoid(self.thresh(f))
        return out


class ExportWrapper(nn.Module):
    """uint8-range grey page (N x 1 x H x W, float) -> probability map (N x 1 x H x W)."""

    def __init__(self, model: LineDetector):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(normalize(x), with_thresh=False)["prob_logits"])


def normalize(x: torch.Tensor) -> torch.Tensor:
    return x / 127.5 - 1.0
