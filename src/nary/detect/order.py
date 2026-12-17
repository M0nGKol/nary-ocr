"""Reading order for detected lines (Phase 1, step 5).

Recursive XY-cut with three additions, tuned on 600 rendered training pages (not the dev pages):

1. Deskew: lines are rotated by the median angle of their top edges before anything else.
2. Tilted gutters: the blank gap between columns is searched after shearing x by k * (y - mid)
   for k in [-0.10, 0.10] (and y by up to 0.02 for rows), so a straight gutter that leans in a
   photo still splits the page.
3. Rows before columns where lines pair up. A vertical cut is refused, and the region is read row by
   row, when every line on the smaller side has a partner on the other side in the same row (centres
   within half a line height), unless
     - both sides are text columns: at least 3 lines each, median line length >= 5.5 x line height;
     - or the smaller side is one or two lines set against the right margin (a date, an exam's
       duration and score): that is a block of its own, read after the block to its left.
   This reads tables, receipts and label/value forms row by row, cells left to right, and text in
   columns column by column. When both sides have the same number of lines, the right side still
   counts as such a block if its lines are wider than their row partners (an official letter's
   dates beside the ministry and number; receipt amounts are narrower than their items).
4. Blocks side by side, then the line below: when a column cut leaves a header block on the left
   and a block of two or three lines on the right, the one or two left lines that start below the
   right block (the student's name under an exam header) are read after the right block.

At each step the region is cut at the widest blank gap, vertical or horizontal (upper part before
lower, left before right), except that two text columns side by side are always cut apart first,
after cutting off a line that runs across their gutter (a byline or heading over both). A region
with no gap is read in row bands, left to right.

On those 600 pages (order-only CER: true line texts, true boxes, shuffled, put back in order) the
error went from 9.5% (plain XY-cut) to 1.9%: tables 53% -> 2.3%, receipts 14.5% -> 0.3%,
forms 7.2% -> 0%, columns 7.7% -> 0.6%, official 0.4% -> 2.4%, school 7.3% -> 7.3%. On the 100 dev
pages (not used for tuning): 11.7% -> 2.4%. With detected boxes and read text on the dev pages, the
page CER in reading order went from 12.9% to 3.0% (1.2% if order is ignored).
Rules 3 (wider right block) and 4 (17 Dec 2026), same measures: 600 tuning pages 1.79% -> 0.47%
(official 2.37% -> 0.42%, school 7.02% -> 0.08%); 100 dev pages 2.42% -> 0.81%; page reader on the
dev pages (detected boxes, read text, dots collapsed) 2.96% -> 1.49% in reading order.
What is left: tables (dev 3.2% order-only), photographed tables, a few column pages.
"""
from __future__ import annotations

import cv2
import numpy as np

SHEAR_X = np.linspace(-0.10, 0.10, 21)
SHEAR_Y = np.linspace(-0.02, 0.02, 5)
SAME_ROW = 0.5          # centre distance, in line heights, for two lines to share a row
COLUMN_ASPECT = 5.5     # median length / height of a text column's lines
COLUMN_LINES = 3
RIGHT_MARGIN = 0.02     # of the text width: "set against the right margin"


def _aspect(p: np.ndarray) -> float:
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(p, np.float32))
    return max(w, h) / max(min(w, h), 1.0)


def deskew(polys: list[np.ndarray], min_deg: float = 0.3) -> list[np.ndarray]:
    ang = [np.degrees(np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
           for p in polys if len(p) >= 4 and _aspect(p) >= 3]
    if not ang:
        return [np.asarray(p, np.float64) for p in polys]
    a = float(np.median(ang))
    if abs(a) < min_deg or abs(a) > 30:
        return [np.asarray(p, np.float64) for p in polys]
    t = np.radians(-a)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return [np.asarray(p, np.float64) @ R.T for p in polys]


def _split(lo: np.ndarray, hi: np.ndarray, ids: list[int]) -> tuple[list[list[int]], float]:
    """Split ids in two at the widest blank gap of their [lo, hi] projections ([] if none)."""
    order = sorted(ids, key=lambda i: lo[i])
    end, best, at = hi[order[0]], 0.0, -1
    for k, i in enumerate(order[1:], 1):
        if lo[i] - end > best:
            best, at = lo[i] - end, k
        end = max(end, hi[i])
    return ([order[:at], order[at:]], best) if at > 0 else ([], 0.0)


def _sheared_split(pts: list[np.ndarray], ids: list[int], axis: int, shears) -> tuple[list[list[int]], float]:
    other = 1 - axis
    mid = float(np.mean([pts[i][:, other].mean() for i in ids]))
    best: tuple[list[list[int]], float] = ([], 0.0)
    lo, hi = np.zeros(len(pts)), np.zeros(len(pts))
    for k in shears:
        for i in ids:
            v = pts[i][:, axis] - k * (pts[i][:, other] - mid)
            lo[i], hi[i] = v.min(), v.max()
        parts, gap = _split(lo, hi, ids)
        if parts and gap > best[1] + 1e-6:
            best = (parts, gap)
    return best


def reading_order(polys: list[np.ndarray]) -> list[int]:
    """Indices of the line polygons in reading order."""
    if not polys:
        return []
    asp = np.array([_aspect(p) for p in polys])
    P = deskew(polys)
    b = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in P])
    h = np.maximum(b[:, 3] - b[:, 1], 1.0)
    cy = (b[:, 1] + b[:, 3]) / 2
    # polygons with 15% of their height off top and bottom: touching margins are not text
    shrunk = []
    for p in P:
        q = p.copy()
        c = q[:, 1].mean()
        q[:, 1] = c + (q[:, 1] - c) * 0.7
        shrunk.append(q)
    right, width = b[:, 2].max(), max(b[:, 2].max() - b[:, 0].min(), 1.0)

    def same_row(i: int, j: int) -> bool:
        return abs(cy[i] - cy[j]) < SAME_ROW * min(h[i], h[j])

    def is_column(side: list[int]) -> bool:
        return len(side) >= COLUMN_LINES and float(np.median(asp[side])) >= COLUMN_ASPECT

    def margin_block(A: list[int], B: list[int]) -> bool:
        """The right side is a block of one or two lines set against the right margin (a date, an
        exam's duration and score) that is not a column of values: it is the smaller side, or its
        lines are wider than the lines they share a row with (dates beside a ministry name, not
        amounts beside receipt items)."""
        left, rgt = (A, B) if b[B, 0].min() > b[A, 0].min() else (B, A)
        if len(rgt) > 2 or not all(b[i, 2] >= right - RIGHT_MARGIN * width for i in rgt):
            return False
        if len(rgt) < len(left):
            return True
        w = b[:, 2] - b[:, 0]
        partner = [max((j for j in left if same_row(i, j)), key=lambda j: w[j], default=None) for i in rgt]
        return all(j is not None and w[i] > w[j] for i, j in zip(rgt, partner))

    def rows_first(A: list[int], B: list[int]) -> bool:
        small, big = (A, B) if len(A) <= len(B) else (B, A)
        if not all(any(same_row(i, j) for j in big) for i in small):
            return False
        if is_column(A) and is_column(B):
            return False
        return not margin_block(A, B)

    def after_block(L: list[int], R: list[int]) -> tuple[list[int], list[int]]:
        """A header block on the left with a short block to its right (school, subject | duration,
        score) and a line below that starts under the right block (the student's name): the left
        block, then the right block, then that line. Returns (left lines above, lines after R)."""
        if not 2 <= len(R) <= 3 or is_column(R):     # one line on the right: a signature
            return L, []
        bottom = float(b[R, 3].max())
        tail = [i for i in L if cy[i] > bottom]
        head = [i for i in L if i not in tail]
        if not head or not tail or len(tail) > 2 or min(b[tail, 1]) < max(b[head, 3]) - 0.3 * float(np.median(h[L])):
            return L, []
        return head, tail

    def bands(ids: list[int]) -> list[int]:
        out: list[list] = []
        for i in sorted(ids, key=lambda i: cy[i]):
            if out and abs(cy[i] - out[-1][0]) < SAME_ROW * min(h[i], out[-1][1]):
                out[-1][2].append(i)
            else:
                out.append([cy[i], h[i], [i]])
        return [i for _, _, g in out for i in sorted(g, key=lambda i: b[i, 0])]

    def two_columns(ids: list[int]) -> bool:
        cols, _ = _sheared_split(shrunk, ids, 0, SHEAR_X)
        return bool(cols) and is_column(cols[0]) and is_column(cols[1])

    def peel(ids: list[int]) -> list[list[int]]:
        """A line across the gutter (a byline, a heading over both columns) blocks the column cut:
        cut it off at the nearest gap above or below when the rest is two text columns."""
        for top in (True, False):
            seq = sorted(ids, key=lambda i: b[i, 1]) if top else sorted(ids, key=lambda i: -b[i, 3])
            for k in range(1, min(len(seq) - 2 * COLUMN_LINES, 4) + 1):
                head, rest = seq[:k], seq[k:]
                if top:
                    gap = min(b[i, 1] for i in rest) - max(b[i, 3] for i in head)
                else:
                    gap = min(b[i, 1] for i in head) - max(b[i, 3] for i in rest)
                if gap > -0.3 * float(np.median(h[ids])) and two_columns(rest):
                    return [head, rest] if top else [rest, head]
        return []

    def rec(ids: list[int]) -> list[int]:
        if len(ids) <= 1:
            return ids
        rows, gy = _sheared_split(shrunk, ids, 1, SHEAR_Y)
        cols, gx = _sheared_split(shrunk, ids, 0, SHEAR_X)
        if cols and rows_first(*cols):
            cols = []
        if not cols and len(ids) > 2 * COLUMN_LINES:
            peeled = peel(ids)
            if peeled:
                return rec(peeled[0]) + rec(peeled[1])
        # two text columns side by side: read them as columns even when a paragraph break that
        # lines up across both is wider than the gutter
        parts = cols if cols and (not rows or gx > gy or (is_column(cols[0]) and is_column(cols[1]))) else rows
        if not parts:
            return bands(ids)
        if parts is cols:
            head, tail = after_block(parts[0], parts[1])
            if tail:
                return rec(head) + rec(parts[1]) + rec(tail)
        return rec(parts[0]) + rec(parts[1])

    return [int(i) for i in rec(list(range(len(polys))))]
