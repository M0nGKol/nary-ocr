"""Form fields from layout regions: which text is the name of a field and which is its answer.

The line detector takes "Name ...... Sok" as one line, the layout detector marks the name (form_key) and the
answer (form_value) as two regions. `cuts` splits such a line at the border between the two, so that each
part is read on its own; `pairs` joins every answer to its field by position on the page. numpy and OpenCV
only. Tables have their own rules (nary.tables).
"""
from __future__ import annotations

import re

import cv2
import numpy as np

FORM = ("form_key", "form_value")
REST = 1.2                 # line heights: text this wide next to a form region is a part of its own
BLANK = re.compile(r"\u2026|\.{3,}")
BLANKS = 2                 # a line with this many blanks ("day ... month ... year") is a sentence, not a field
FAR = 14.0                 # line heights: how far from its field name an answer without a region may be


def _box(poly) -> tuple[float, float, float, float]:
    p = np.asarray(poly, np.float32).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _strip(gray: np.ndarray, q: np.ndarray, length: int, height: int) -> np.ndarray:
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [length, 0], [length, height], [0, height]]))
    return cv2.warpPerspective(gray, M, (length, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def cuts(lines: list[dict], regions: list[dict], gray: np.ndarray) -> dict:
    """{line id: [(start, end), ...]}, shares of the line's length, for lines that run over two or more form
    regions, or over one and well past it. A cut goes through the free space nearest to the end of the region on the left (dotted leaders on
    the base line do not count as ink); without free space there is no cut. A sentence with several blanks to fill in
    (BLANKS) stays whole."""
    form = [r["box"] for r in regions if r["label"] in FORM]
    out = {}
    for ln in lines:
        q = np.asarray(ln["polygon"], np.float32)
        if q.shape != (4, 2) or not (ln.get("text") or "").strip() or len(BLANK.findall(ln["text"])) >= BLANKS:
            continue
        x0, y0, x1, y1 = _box(q)
        ht = float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        length = float(np.linalg.norm(q[1] - q[0]))
        if ht < 4 or length < 1.5 * ht or q[1][0] - q[0][0] < 0.8 * length:      # upright text only
            continue
        slope = (q[1][1] - q[0][1]) / max(1.0, q[1][0] - q[0][0])
        on = []
        for b in form:
            u0, u1 = max(x0, b[0]), min(x1, b[2])
            if u1 - u0 < 0.5 * min(b[2] - b[0], x1 - x0) or u1 - u0 < 0.3 * ht:
                continue
            mid = (q[0][1] + q[3][1]) / 2 + slope * ((u0 + u1) / 2 - q[0][0])     # the line's middle, there
            if min(b[3], mid + ht / 2) - max(b[1], mid - ht / 2) >= 0.5 * min(ht, b[3] - b[1]):
                on.append((u0, u1))
        on.sort()
        # a region inside another one, or mostly over it, is not a second part
        parts = []
        for u in on:
            if parts and min(parts[-1][1], u[1]) - u[0] > 0.5 * min(u[1] - u[0], parts[-1][1] - parts[-1][0]):
                parts[-1] = (parts[-1][0], max(parts[-1][1], u[1]))
            else:
                parts.append(u)
        if not parts:
            continue
        L, H = max(8, round(length)), max(8, round(ht))
        strip = _strip(gray, q, L, H)
        dark = strip < np.percentile(strip, 90) - 0.35 * (np.percentile(strip, 90) - np.percentile(strip, 1))
        free = ~dark[round(0.1 * H):round(0.72 * H)].any(0)
        # text before the first region, after the last one or in a wide space between two is a part of its own
        # (a name or an answer the layout detector missed); free space and leaders are not
        ink = lambda u, v: free[max(0, round((u - x0) / (x1 - x0) * L)):max(0, round((v - x0) / (x1 - x0) * L))]   # noqa: E731
        text = lambda u, v: v - u >= REST * ht and np.count_nonzero(~ink(u, v)) >= 0.25 * REST * ht                # noqa: E731
        whole, at_x = [], x0
        for u in parts + [None]:
            end = u[0] if u else x1
            if text(at_x + 0.2 * ht, end - 0.2 * ht):
                whole.append((at_x, end))
            if u:
                whole.append(u)
                at_x = u[1]
        parts = whole
        if len(parts) < 2:
            continue
        at, kept = [0.0], [parts[0]]                 # cut places; the regions between them
        for a, b in zip(parts, parts[1:]):
            left, right = (a[1] - x0) / (x1 - x0) * L, (b[0] - x0) / (x1 - x0) * L
            lo, hi = max(1, int(min(left, right) - 0.7 * ht)), min(L - 1, int(max(left, right) + 0.7 * ht))
            best, start = None, None
            for i in range(lo, hi + 1):
                if i < hi and free[i]:
                    start = i if start is None else start
                elif start is not None:
                    if i - start >= 0.1 * ht:
                        near = min(max(left, start), i)
                        key = (abs(near - left), -(i - start))
                        if best is None or key < best[0]:
                            best = (key, (start + i) / 2 if i - start < 0.6 * ht else min(max(left + 0.15 * ht, start + 0.1 * ht), i - 0.1 * ht))
                    start = None
            if best is not None:                     # no free space: a word would be cut, so the two stay together
                at.append(best[1] / L)
                kept.append(b)
            else:
                kept[-1] = (kept[-1][0], max(kept[-1][1], b[1]))
        at.append(1.0)
        if len(at) > 2 and all(b - a > 0.2 * ht / length for a, b in zip(at, at[1:])):
            out[ln["id"]] = []
            for a, b, (u0, u1) in zip(at, at[1:], kept):       # leaders far from the text are left out
                u0, u1 = (u0 - x0) / (x1 - x0), (u1 - x0) / (x1 - x0)
                room = 0.35 * ht / length
                out[ln["id"]].append((u0 - room if u0 - a > REST * ht / length else a, u1 + room if b - u1 > REST * ht / length else b))
    return out


def pairs(regions: list[dict]) -> dict[int, list[int]]:
    """{form_key region id: [form_value region ids]}: each answer goes to the nearest field name on its left in
    the same row, with no other field name between them, else to the one just above it."""
    keys = [r for r in regions if r["label"] == "form_key"]
    out: dict[int, list[int]] = {}
    values = sorted((r for r in regions if r["label"] == "form_value"), key=lambda r: r["order"])
    for v in values:
        a = v["box"]
        best = None
        for k in keys:
            b = k["box"]
            h = min(b[3] - b[1], a[3] - a[1])
            if min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * h and b[0] < a[0] and b[2] <= a[0] + 0.8 * (b[3] - b[1]) + 0.3 * (b[2] - b[0]):
                cand = (0, a[0] - b[2], k["id"])
            elif -0.3 * h <= a[1] - b[3] <= 1.2 * h and min(a[2], b[2]) - max(a[0], b[0]) >= 0.5 * min(a[2] - a[0], b[2] - b[0]):
                cand = (1, a[1] - b[3], k["id"])
            else:
                continue
            if best is None or cand < best:
                best = cand
        if best is not None:
            out.setdefault(best[2], []).append(v["id"])
    return out


def fill(lines: list[dict], regions: list[dict]) -> list[dict]:
    """New regions for the half of a field that the layout detector missed: text outside every region, right of
    a form_key that has no answer (a form_value), or left of a form_value that has no name (a form_key)."""
    filler = lambda t: not any(c.isalnum() for c in t or "")                    # noqa: E731
    by_id = {x["id"]: x for x in lines}
    filled = {r["id"] for r in regions if any(not filler(by_id[i].get("text")) for i in r["lines"] if i in by_id)}
    joined = pairs(regions)
    named = {v for vals in joined.values() for v in vals}
    loose = [(x, _box(x["polygon"])) for x in lines if x.get("region") is None and not filler(x.get("text"))]
    out, taken = [], set()
    for r in sorted(regions, key=lambda r: r["order"]):
        key = r["label"] == "form_key" and not any(v in filled for v in joined.get(r["id"], ()))
        value = r["label"] == "form_value" and r["id"] in filled and r["id"] not in named
        if not key and not value:
            continue
        a = r["box"]
        best = None
        for x, b in loose:
            h = min(a[3] - a[1], b[3] - b[1])
            if x["id"] in taken or min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * h:
                continue
            gap = b[0] - a[2] if key else a[0] - b[2]
            if not -0.5 * h <= gap <= FAR * h or (best and gap >= best[0]):
                continue
            lo, hi = (a[2], b[0]) if key else (b[2], a[0])                       # nothing else in between
            if any(q is not r and q["id"] in filled and min(q["box"][3], b[3]) - max(q["box"][1], b[1]) >= 0.5 * h
                   and q["box"][0] < hi and q["box"][2] > lo + 0.3 * h for q in regions):
                continue
            best = (gap, x, b)
        if best is not None:
            taken.add(best[1]["id"])
            out.append({"label": "form_value" if key else "form_key", "score": r.get("score"), "box": list(best[2])})
    return out
