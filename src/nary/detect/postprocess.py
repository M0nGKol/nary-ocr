"""Probability map -> line polygons, and a first reading order.

    prob > thresh -> connected regions -> minimum-area rectangle of each region
    -> drop regions whose mean probability < box_thresh or whose core is under min_core px tall
    -> grow each rectangle back to the full line box (geometry.grow_rect, inverse of training shrink),
       then take `edge` px off every side (the soft edge of the map; see boxes())

Reading order: nary.detect.order (XY-cut that reads tables, receipts and forms row by row).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import grow_rect, offset, order_quad


EDGE = 2.0


def boxes(prob: np.ndarray, thresh: float = 0.3, box_thresh: float = 0.5, min_core: float = 1.5,
          max_lines: int = 2000, edge: float = EDGE) -> list[tuple[np.ndarray, float]]:
    """(polygon in prob-map pixels, tl/tr/br/bl order; mean probability of its region)."""
    binary = (prob > thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    out = []
    for i in range(1, min(n, max_lines + 1)):
        x, y, w, h, area = stats[i]
        if area < 3:
            continue
        sub = labels[y:y + h, x:x + w] == i
        score = float(prob[y:y + h, x:x + w][sub].mean())
        if score < box_thresh:
            continue
        ys, xs = np.nonzero(sub)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        if min(rect[1]) < min_core:
            continue
        # minAreaRect of pixel centres is one pixel short in each direction
        rect = (rect[0], (rect[1][0] + 1, rect[1][1] + 1), rect[2])
        box = grow_rect(rect)
        # the region above `thresh` is about one pixel wider on each side than the trained core
        # (the map is soft at its edge), and growing scales that up: measured on dev_rendered, boxes
        # came out about 4 px (map pixels) too wide and too tall, whatever their size. Take `edge`
        # px off every side; it matters most for one- and two-character cells.
        if edge:
            tight = offset(box, -edge)
            box = tight if tight is not None else box
        out.append((order_quad(box), score))
    return out


def reading_order(polys: list[np.ndarray]) -> list[int]:
    """Indices of polys in reading order (nary.detect.order)."""
    from .order import reading_order as _order
    return _order(polys)
