"""Layout detector: a small CenterNet-style box detector (Zhou et al., 2019, "Objects as Points";
elliptical Gaussian targets as in TTFNet, Liu et al., 2020) on the line detector's backbone, for CPU.

    grey page (1 x H x W, H and W multiples of 32, long side about 1024)
      -> backbone as nary.detect (inverted residual blocks, strides 4/8/16/32; wider here)
      -> context block at stride 32 (dilated depthwise convolutions: a region can be page-wide)
      -> FPN to `neck` channels, fused at stride 4
      -> three heads at stride 4:
           heat    one map per label: a peak at each region's centre (sigmoid)
           size    log(width / 4), log(height / 4) of the region whose centre is here
           offset  sub-cell position of the centre (0..1)

Decoding (nary.layoutdet.targets.decode): peaks of `heat` (3 x 3 local maxima above a threshold),
boxes from size and offset, then class-agnostic non-maximum suppression.
"""
from __future__ import annotations

import torch
from torch import nn

from ..detect.model import FPN, Backbone, conv_bn, normalize
from ..layout import LABELS
from .targets import STRIDE
SIZES = {
    #          stem, stage channels,        blocks per stage, neck
    "tiny": (16, (24, 48, 96, 160), (1, 2, 3, 1), 48),
    "small": (24, (32, 64, 128, 256), (2, 3, 6, 3), 96),
}


class Context(nn.Module):
    """Residual block of dilated depthwise convolutions: a wide view at the coarsest level."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(conv_bn(c, c, 3, groups=c), *[
            nn.Sequential(nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c, bias=False), nn.BatchNorm2d(c),
                          nn.ReLU(inplace=True)) for d in (2, 4, 8)], conv_bn(c, c, 1, act=False))

    def forward(self, x):
        return torch.relu(x + self.body(x))


def _head(n: int, out: int, bias: float = 0.0) -> nn.Sequential:
    h = nn.Sequential(conv_bn(n, n, 3, groups=n), conv_bn(n, n, 1), nn.Conv2d(n, out, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


class LayoutDetector(nn.Module):
    def __init__(self, size: str = "small", n_labels: int = len(LABELS)):
        super().__init__()
        stem, chans, blocks, neck = SIZES[size]
        self.backbone = Backbone(stem, chans, blocks)
        self.context = Context(chans[-1])
        self.neck = FPN(chans, neck)
        self.heat = _head(neck, n_labels, bias=-2.19)      # sigmoid(-2.19) = 0.1 at the start
        self.size = _head(neck, 2)
        self.offset = _head(neck, 2)

    def forward(self, x: torch.Tensor) -> dict:
        f = self.backbone(x)
        f[-1] = self.context(f[-1])
        f = self.neck(f)
        return {"heat_logits": self.heat(f), "size": self.size(f), "offset": torch.sigmoid(self.offset(f))}


class ExportWrapper(nn.Module):
    """uint8-range grey page (N x 1 x H x W, float) -> heat (N x L x H/4 x W/4), size, offset."""

    def __init__(self, model: LayoutDetector):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(normalize(x))
        return torch.sigmoid(out["heat_logits"]), out["size"], out["offset"]
