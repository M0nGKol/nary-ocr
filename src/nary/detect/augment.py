"""Extra damage for detector training pages, made on the fly: what real receipts and photos have and the drawn pages lack.

    leaders(img, polys, rng)  rows of dots or dashes under text rows and between the texts of a row (the "......" of
                              thermal receipts and fill-in forms). The labels stay as they are: dots are no text, so
                              the detector learns to keep "name ..... 1  1,500" as separate boxes.
    bend(img, polys, rng)     curled paper: every column of pixels moved up or down along a smooth arc, the
                              polygons with it.

Both work on the whole page, before the crop. Nary v1.0.0's detector found the goods rows of real receipts as one box
over the dotted rule in about half the readings of a test photo (claude/nary-stability-check.md); these two are the
training answer to the repair rules `page.unstick` and `tables.column_cuts`.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def _rows(polys: list[np.ndarray]) -> list[list[int]]:
    """Polygons grouped into text rows by their middles (for drawing only)."""
    if not polys:
        return []
    mid = [float(p[:, 1].mean()) for p in polys]
    ht = float(np.median([p[:, 1].max() - p[:, 1].min() for p in polys]))
    rows: list[list[int]] = []
    for i in sorted(range(len(polys)), key=mid.__getitem__):
        if rows and mid[i] - np.mean([mid[j] for j in rows[-1]]) < 0.5 * ht:
            rows[-1].append(i)
        else:
            rows.append([i])
    return rows


def leaders(img: np.ndarray, polys: list[np.ndarray], rng: random.Random, share: float = 0.6) -> np.ndarray:
    """Dotted or dashed rules drawn on a copy of the grey page: under `share` of the rows that hold two or more texts
    (across the row's width, at the feet of the letters), or from each text to the next one on its row."""
    rows = [r for r in _rows(polys) if len(r) >= 2]
    if not rows:
        return img
    out = img.copy()
    ink = int(np.percentile(img, 2))
    kind = rng.choice(("under", "under", "between"))
    dash = rng.random() < 0.25
    for r in rows:
        if rng.random() > share:
            continue
        r = sorted(r, key=lambda i: polys[i][:, 0].min())
        ht = float(np.median([polys[i][:, 1].max() - polys[i][:, 1].min() for i in r]))
        size = max(1, int(round(ht * rng.uniform(0.04, 0.09))))
        step = max(size + 2, int(round(ht * rng.uniform(0.16, 0.3))))
        if kind == "under":
            spans = [(polys[r[0]][:, 0].min(), polys[r[-1]][:, 0].max(), max(polys[i][:, 1].max() for i in r) + rng.uniform(-0.08, 0.12) * ht)]
        else:
            spans = [(polys[a][:, 0].max() + 0.3 * ht, polys[b][:, 0].min() - 0.3 * ht,
                      0.5 * (polys[a][:, 1].max() + polys[b][:, 1].max()) - rng.uniform(0.05, 0.2) * ht) for a, b in zip(r, r[1:])]
        for x0, x1, y in spans:
            for x in np.arange(x0, x1, step):
                p, q = (int(round(x)), int(round(y))), (int(round(x + (0.5 * step if dash else 0))), int(round(y)))
                cv2.line(out, p, q, ink, size, cv2.LINE_AA) if dash else cv2.circle(out, p, max(1, size // 2 + size % 2), ink, -1, cv2.LINE_AA)
    return out


def bend(img: np.ndarray, polys: list[np.ndarray], rng: random.Random, most: float = 0.03):
    """(page, polygons) with the paper curled: columns of pixels moved by up to `most` of the page's width along one
    arc (a parabola whose top is somewhere in the page)."""
    h, w = img.shape[:2]
    top = rng.uniform(0.2, 0.8) * w
    sag = rng.choice((-1, 1)) * rng.uniform(0.3, 1.0) * most * w
    move = lambda x: sag * ((np.asarray(x, np.float32) - top) / max(top, w - top)) ** 2       # noqa: E731
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fill = int(np.median(img[:: max(1, h // 64), :: max(1, w // 64)]))
    out = cv2.remap(img, xs, ys - move(xs), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out, [np.stack([p[:, 0], p[:, 1] + move(p[:, 0])], 1).astype(np.float32) for p in polys]
