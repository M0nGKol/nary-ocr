"""Polygon helpers shared by training targets and inference.

Shrink rule (training) and grow rule (inference) are exact inverses for rectangles:
  line height h = short side of the polygon's minimum-area rectangle
  core          = polygon moved in by D = SHRINK * h on every edge   (core height (1 - 2 SHRINK) h)
  box from core = core moved out by SHRINK / (1 - 2 SHRINK) * core height
"""
from __future__ import annotations

import cv2
import numpy as np

SHRINK = 0.3


def line_height(poly: np.ndarray) -> float:
    (_, _), (w, h), _ = cv2.minAreaRect(poly.astype(np.float32))
    return float(min(w, h))


def offset(poly: np.ndarray, d: float) -> np.ndarray | None:
    """Move every edge of a convex polygon outwards by d (inwards when d < 0); None if it collapses."""
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return None
    area2 = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if abs(area2) < 1e-6:
        return None
    if area2 < 0:  # make it counter-clockwise (in y-down image coordinates: clockwise on screen)
        p = p[::-1]
    nxt = np.roll(p, -1, axis=0)
    e = nxt - p
    lens = np.linalg.norm(e, axis=1)
    keep = lens > 1e-6
    p, e, lens = p[keep], e[keep], lens[keep]
    if len(p) < 3:
        return None
    n = np.stack([e[:, 1], -e[:, 0]], 1) / lens[:, None]  # outward normal for this winding
    a = p + d * n  # a point on each moved edge
    out = []
    for i in range(len(p)):
        j = i - 1  # previous edge
        # intersect line (a[j] + t e[j]) with line (a[i] + s e[i])
        m = np.array([e[j], -e[i]]).T
        det = np.linalg.det(m)
        if abs(det) < 1e-9:
            out.append(a[i])
            continue
        t = np.linalg.solve(m, a[i] - a[j])[0]
        out.append(a[j] + t * e[j])
    q = np.array(out)
    if area2 < 0:
        q = q[::-1]
    # collapsed: moved inwards past the middle (orientation flips) or area vanishes
    a2 = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    if np.sign(a2) != np.sign(area2) or abs(a2) < 1e-3:
        return None
    return q.astype(np.float32)


def shrink(poly: np.ndarray) -> np.ndarray | None:
    return offset(poly, -SHRINK * line_height(poly))


def grow_rect(rect) -> np.ndarray:
    """cv2.minAreaRect of a predicted core -> the line box (4 points, cv2.boxPoints order)."""
    (cx, cy), (w, h), a = rect
    core = min(w, h)
    d = SHRINK / (1 - 2 * SHRINK) * core
    return cv2.boxPoints(((cx, cy), (w + 2 * d, h + 2 * d), a)).astype(np.float32)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Four points -> top-left, top-right, bottom-right, bottom-left (for a mostly horizontal line)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(ang)]  # clockwise on screen, starting near the left
    # start at the point with the smallest x + y (top-left)
    k = int(np.argmin(p.sum(1)))
    p = np.roll(p, -k, axis=0)
    return p
