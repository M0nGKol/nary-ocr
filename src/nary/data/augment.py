"""Line augmentation: per-line geometry on the CPU, per-batch photometry on the GPU.

CPU (`cpu_augment`, in the loader workers, on the 48 px uint8 line before width bucketing):
  light  synthetic data, which already has rendering damage: small rotation, shear or x-scale,
         thin/thick strokes, slight blur, each with low probability
  full   real data in Phase 2: also perspective, motion blur, JPEG artifacts, and elastic
         distortion on handwriting (probability from configs/data/phase2.yaml)
GPU (`gpu_augment`, in the training step on the whole batch): contrast, brightness, gamma,
Gaussian noise, blur, and (full only) inversion, so workers spend their time decoding.

Two optional CPU steps, off unless the data config sets a probability (old runs reproduce):
  box_jitter  the line as a text detector would crop it (`_box_jitter`): a box a little too
              tight (top vowels or subscripts cut), too loose, shifted up or down, with part of
              the neighbouring line showing, and extra space at the ends. The label never
              changes and the ends are never cut, so no character is removed.
  scan        a scanner-app look on printed lines (`_scan_style`): flattened background, hard
              black-and-white, over-sharpening, and resolution loss.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

LIGHT = {"geom": 0.5, "angle": 1.5, "shear": 0.15, "xscale": 0.12, "morph": 0.15, "blur": 0.15,
         "perspective": 0.0, "motion": 0.0, "jpeg": 0.0}
FULL = {"geom": 0.7, "angle": 3.0, "shear": 0.3, "xscale": 0.2, "morph": 0.2, "blur": 0.3,
        "perspective": 0.3, "motion": 0.2, "jpeg": 0.3}


def _affine(img, rng, p):
    h, w = img.shape
    kind = rng.integers(3)
    if kind == 0:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-p["angle"], p["angle"]), 1.0)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if kind == 1:
        s = rng.uniform(-p["shear"], p["shear"])
        pad = int(abs(s) * h) + 1
        m = np.float32([[1, s, pad if s < 0 else 0], [0, 1, 0]])
        return cv2.warpAffine(img, m, (w + pad, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nw = max(8, int(round(w * rng.uniform(1 - p["xscale"], 1 + p["xscale"]))))
    return cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)


def _perspective(img, rng):
    h, w = img.shape
    d = 0.08 * h
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-d, d, size=(4, 2)).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _morph(img, rng):
    k = np.ones((2, 2) if rng.random() < 0.5 else (1, 2), np.uint8)
    return cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)


def _motion(img, rng):
    n = int(rng.choice([3, 5]))
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0 / n
    m = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, m, (n, n))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def _jpeg(img, rng):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 80))])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else img


def _elastic(img, rng, alpha=2.0, sigma=6.0):
    h, w = img.shape
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * sigma
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * sigma
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# Box jitter, as fractions of the 48 px line height. Stored crops carry PAD = 0.1 of the text
# height on every side (about 4 px of 48), so cutting up to 0.12 (about 6 px) can reach the
# outer edge of top vowels and subscripts, the way a slightly tight detector box does.
BOX = {"cut": 0.12, "grow": 0.3, "bleed": 0.5, "ends": 0.3}


def _box_jitter(img, rng, q=BOX):
    """Crop the line again as a detector might: each edge moves in (cut) or out (grow) on its own;
    grown rows show part of a neighbouring line on `bleed` of edges, else the background."""
    h = img.shape[0]
    edges = []
    for _ in range(2):  # top, bottom
        r = rng.random()
        if r < 0.35:
            edges.append(-int(rng.integers(1, max(2, int(q["cut"] * h) + 1))))
        elif r < 0.8:
            edges.append(int(rng.integers(1, max(2, int(q["grow"] * h) + 1))))
        else:
            edges.append(0)
    top, bottom = edges
    out = img[max(0, -top): h - max(0, -bottom)]
    pieces = []
    if top > 0:
        pieces.append(_grown_rows(img, top, rng, "top", q["bleed"]))
    pieces.append(out)
    if bottom > 0:
        pieces.append(_grown_rows(img, bottom, rng, "bottom", q["bleed"]))
    out = np.vstack(pieces)
    left, right = (int(rng.integers(0, int(q["ends"] * h) + 1)) for _ in range(2))
    if left or right:
        out = cv2.copyMakeBorder(out, 0, 0, left, right, cv2.BORDER_REPLICATE)
    nh, nw = out.shape
    return cv2.resize(out, (max(8, round(nw * h / nh)), h), interpolation=cv2.INTER_AREA)


def _grown_rows(img, k, rng, side, bleed):
    """k rows to add on one side: the line's own background, or with `bleed` probability the
    opposite edge of its text, shifted sideways, standing in for the line above or below."""
    h, w = img.shape
    if rng.random() >= bleed:
        row = img[:1] if side == "top" else img[-1:]
        return np.repeat(row, k, axis=0)
    m = max(1, round(0.1 * h / 1.2))  # the stored margin, so the strip holds ink
    strip = img[h - m - k: h - m] if side == "top" else img[m: m + k]
    if strip.shape[0] < k:
        strip = np.vstack([strip, np.repeat(strip[-1:], k - strip.shape[0], axis=0)])
    return np.roll(strip, int(rng.integers(0, w)), axis=1)


def _scan_style(img, rng):
    """A phone scanner-app look: background flattened to white, then hard thresholding,
    over-sharpening, or a resolution loss (each picked on its own)."""
    out = img.astype(np.float32)
    k = int(img.shape[0] * 0.75) | 1
    bg = cv2.dilate(out, np.ones((k, k), np.uint8))  # paper brightness (text is dark)
    out = np.clip(out / np.maximum(bg, 1.0) * 255.0, 0, 255)
    if rng.random() < 0.5:
        block = int(rng.choice([15, 21, 31]))
        bw = cv2.adaptiveThreshold(out.astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, float(rng.uniform(5, 15)))
        a = rng.uniform(0.5, 1.0)
        out = a * bw + (1 - a) * out
    if rng.random() < 0.5:
        soft = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 1.5))
        out = out + rng.uniform(0.8, 2.0) * (out - soft)
    if rng.random() < 0.5:
        h, w = img.shape
        f = rng.uniform(0.45, 0.8)
        small = cv2.resize(out, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0, 255).astype(np.uint8)


def cpu_augment(image: np.ndarray, strength: str = "light", rng: np.random.Generator | None = None,
                modality: str = "print", elastic: float = 0.0, box_jitter: float = 0.0,
                scan: float = 0.0) -> np.ndarray:
    """(48, W) uint8 -> (48, W') uint8; W' can differ by a few pixels (shear, x-scale), and by
    more with box_jitter (a looser or tighter box changes the line's scale)."""
    if strength in (None, "none", False):
        return image
    rng = rng or np.random.default_rng()
    p = FULL if strength == "full" else LIGHT
    img = image
    if box_jitter and rng.random() < box_jitter:
        img = _box_jitter(img, rng)
    if modality == "handwriting" and elastic and rng.random() < elastic:
        img = _elastic(img, rng)
    if rng.random() < p["geom"]:
        img = _affine(img, rng, p)
    if p["perspective"] and rng.random() < p["perspective"]:
        img = _perspective(img, rng)
    if rng.random() < p["morph"]:
        img = _morph(img, rng)
    if p["motion"] and rng.random() < p["motion"]:
        img = _motion(img, rng)
    elif rng.random() < p["blur"]:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.9))
    if scan and modality == "print" and rng.random() < scan:
        img = _scan_style(img, rng)
    if p["jpeg"] and rng.random() < p["jpeg"]:
        img = _jpeg(img, rng)
    return np.ascontiguousarray(img)


def gpu_augment(images: torch.Tensor, strength: str = "light") -> torch.Tensor:
    """images (B, 1, H, W) in [0, 1] -> augmented copy, per-line random parameters."""
    if strength in (None, "none", False):
        return images
    full = strength == "full"
    B, dev = images.shape[0], images.device
    u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    x = images
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4) + mean + u(-0.12, 0.12)
    x = x.clamp(0, 1) ** torch.exp(u(-0.3, 0.3))
    blur = (torch.rand(B, 1, 1, 1, device=dev) < (0.25 if full else 0.15)).to(x.dtype)
    k = torch.tensor([1.0, 2.0, 1.0], device=dev, dtype=x.dtype)
    k = (k[:, None] * k[None, :] / 16).view(1, 1, 3, 3)
    x = blur * F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k) + (1 - blur) * x
    x = x + torch.randn_like(x) * u(0.0, 0.06 if full else 0.03)
    if full:
        inv = (torch.rand(B, 1, 1, 1, device=dev) < 0.1).to(x.dtype)
        x = inv * (1 - x) + (1 - inv) * x
    return x.clamp(0, 1)
