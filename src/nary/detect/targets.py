"""DBNet training targets for one image.

    prob        1 inside each line's shrunk core (geometry.shrink), else 0
    prob_mask   0 where the loss must not look: lines too small to learn (height < MIN_HEIGHT px)
                and lines whose core collapses; 1 elsewhere
    thresh      in [0.3, 0.7]: highest (0.7) on a line's border, falling to 0.3 at distance D from it,
                where D = SHRINK * line height (the band between core and border grown by D)
    thresh_mask 1 inside that band (border grown by D), else 0
ignore polygons (untranscribed text) are 0 in both masks. On a partial page (only some text
boxed) prob_mask is also 0 farther than NEAR line heights from every boxed line, so unboxed text
elsewhere in the photo is never taught as background.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import SHRINK, line_height, offset, shrink

MIN_HEIGHT = 4.0
NEAR = 0.35        # line heights around each boxed line where a partial page still teaches background
T_MIN, T_MAX = 0.3, 0.7


def _seg_dist(xs: np.ndarray, ys: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = ((xs - a[0]) * ab[0] + (ys - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9)
    t = np.clip(t, 0, 1)
    return np.hypot(xs - (a[0] + t * ab[0]), ys - (a[1] + t * ab[1]))


def make_targets(h: int, w: int, polygons: list[np.ndarray], ignore=(), partial: bool = False) -> dict[str, np.ndarray]:
    prob = np.zeros((h, w), np.float32)
    prob_mask = np.ones((h, w), np.float32)
    thresh = np.zeros((h, w), np.float32)
    thresh_mask = np.zeros((h, w), np.float32)
    for poly in polygons:
        poly = np.asarray(poly, np.float32).reshape(-1, 2)
        x0, y0 = poly.min(0)
        x1, y1 = poly.max(0)
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        lh = line_height(poly)
        core = shrink(poly) if lh >= MIN_HEIGHT else None
        if core is None:
            cv2.fillPoly(prob_mask, [poly.round().astype(np.int32)], 0.0)
            continue
        cv2.fillPoly(prob, [core.round().astype(np.int32)], 1.0)
        d = SHRINK * lh
        band = offset(poly, d)
        if band is None:
            continue
        bx0, by0 = np.floor(band.min(0)).astype(int)
        bx1, by1 = np.ceil(band.max(0)).astype(int)
        cx0, cy0, cx1, cy1 = max(bx0, 0), max(by0, 0), min(bx1, w - 1), min(by1, h - 1)
        if cx1 < cx0 or cy1 < cy0:
            continue
        cv2.fillPoly(thresh_mask, [band.round().astype(np.int32)], 1.0)
        ys, xs = np.mgrid[cy0:cy1 + 1, cx0:cx1 + 1].astype(np.float32)
        dist = np.full(xs.shape, np.inf, np.float32)
        for i in range(len(poly)):
            dist = np.minimum(dist, _seg_dist(xs, ys, poly[i], poly[(i + 1) % len(poly)]))
        val = np.clip(1 - dist / max(d, 1e-6), 0, 1)
        sub = thresh[cy0:cy1 + 1, cx0:cx1 + 1]
        np.maximum(sub, val, out=sub)
    thresh = thresh * (T_MAX - T_MIN) + T_MIN
    if partial:
        near = np.zeros((h, w), np.uint8)
        for poly in polygons:
            poly = np.asarray(poly, np.float32).reshape(-1, 2)
            grown = offset(poly, NEAR * line_height(poly))
            cv2.fillPoly(near, [(grown if grown is not None else poly).round().astype(np.int32)], 1)
        prob_mask *= near
        thresh_mask *= near
    for poly in ignore:
        q = np.asarray(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
        cv2.fillPoly(prob_mask, [q], 0.0)
        cv2.fillPoly(thresh_mask, [q], 0.0)
    return {"prob": prob, "prob_mask": prob_mask, "thresh": thresh, "thresh_mask": thresh_mask}
