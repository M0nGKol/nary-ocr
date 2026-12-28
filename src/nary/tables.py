"""Table cells from text lines and drawn lines (v0.3). numpy and OpenCV only, no torch.

    cells(lines, box, gray) -> [{row, col, rowspan, colspan, lines, align, valign, breaks}, ...]

`lines` are the text lines of one table region, `box` its box and `gray` the page. Two ways:

1. Drawn grid (_drawn): the ruling lines are found with long thin filters, and every closed area
   between them is a cell. A merged cell is simply a bigger area, and text that wraps stays in its
   area. The grid is straightened with its four corners first, so scans and photos work too.
2. No vertical lines (_gaps): columns come from the empty gaps between texts, rows from the texts'
   heights and any horizontal lines. A lone text under a filled cell continues that cell; a label with only an
   amount at the end of the table ("Total ... $5") spans the columns before the amount.

How the text sits in its cell is kept too (_look): `align` (center, right; nothing for left), `valign` (top,
bottom; nothing for the middle) and `breaks`, the lines after which the next one starts on purpose and
not because the cell was full ("Khmer name / English name").

Without `gray` (a PDF text layer) only the second way is used.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

SIDE = 1400             # the table is looked at with its long side at most this many pixels
KHMER = re.compile(r"[\u1780-\u17d3]")
LATIN = re.compile(r"[A-Za-z]")
BULLET = re.compile(r"[-\u2013\u2022\u25cf\u25aa]\s?[^\W\d]|[0-9\u17e0-\u17e9]{1,2}[.)]\s")     # "- item", "2. item"
DIGIT = re.compile(r"[0-9\u17e0-\u17e9]")


def cells(lines: list[dict], box=None, gray: np.ndarray | None = None) -> list[dict]:
    """The table's cells, row by row. Lines without text are left out; empty cells of a drawn grid
    are kept, a table without a grid gets its empty cells from `grid`."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if not items:
        return []
    quads = [_quad(x["polygon"]) for x in items]
    ids = [x["id"] for x in items]
    texts = [x["text"] for x in items]
    rules = None
    if gray is not None and box is not None:
        quads, rules, h = _rules(quads, box, gray)
        if rules is not None:
            got = _drawn(quads, texts, rules, h)
            if got is not None:
                return _named(*got[:3], ids, texts)
    return _named(*_gaps(quads, texts, rules), ids, texts)


def snap(regions: list[dict], gray: np.ndarray, same: float = 0.5) -> list[dict]:
    """Table boxes moved to the drawn grid they belong to: the layout detector's box is often a row or a column
    too small or too big. The grid is a connected group of long horizontal and vertical lines whose box overlaps
    the table's by `same` (intersection over union). Text regions inside a moved table are its cells and go."""
    tables = [r for r in regions if r["label"] == "table"]
    if not tables:
        return regions
    H, W = gray.shape[:2]
    s = min(1.0, 1600 / max(H, W))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    ink = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    n = max(24, round(min(small.shape) / 28))
    flat = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
    tall = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    grid = cv2.dilate(cv2.bitwise_or(flat, tall), np.ones((5, 5), np.uint8))
    count, lab, stat, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    found = [(stat[i, 0] / s, stat[i, 1] / s, (stat[i, 0] + stat[i, 2]) / s, (stat[i, 1] + stat[i, 3]) / s, i) for i in range(1, count)
             if stat[i, 2] > 3 * n and stat[i, 3] > 1.5 * n]

    def share(a, b) -> float:
        both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return both / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)

    moved = []
    for r in tables:
        g = max(found, key=lambda g: share(g, r["box"]), default=None)
        if g is None or share(g, r["box"]) < same:
            continue
        part = lab == g[4]
        k = np.ones(max(5, round(0.012 * max(small.shape))), np.float32)              # a scan is never quite straight
        across = np.convolve(((flat > 0) & part).sum(1), k, "same") > 0.4 * stat[g[4], 2]
        down = np.convolve(((tall > 0) & part).sum(0), k, "same") > 0.4 * stat[g[4], 3]
        if np.count_nonzero(np.diff(np.r_[0, across].astype(int)) == 1) >= 3 and np.count_nonzero(np.diff(np.r_[0, down].astype(int)) == 1) >= 3:
            ys, xs, half = np.flatnonzero(across), np.flatnonzero(down), len(k) // 2
            box = [(xs[0] + half) / s, (ys[0] + half) / s, (xs[-1] - half) / s, (ys[-1] - half) / s]     # the outer long lines, not a stamp on them
            tilt = 1.2 * half / s
            box = [max(box[0] - tilt, g[0]), max(box[1] - tilt, g[1]), min(box[2] + tilt, g[2]), min(box[3] + tilt, g[3])]
            r = dict(r, box=[float(v) for v in box], was=id(r))
            moved.append(r)
    if not moved:
        return regions
    out = [r for r in regions if id(r) not in {m["was"] for m in moved}]
    for m in moved:
        b = m["box"]

        def inside(r, b=b) -> bool:
            a = r["box"]
            both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            return both >= 0.8 * max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        out = [r for r in out if r["label"] in ("picture", "figure", "stamp", "signature", "ornament") or not inside(r)]
    return out + [{k: v for k, v in m.items() if k != "was"} for m in moved]


def cuts(lines: list[dict], box, gray: np.ndarray) -> dict:
    """Where a drawn vertical line runs through a text line (the text detector took two cells for one):
    {line id: [(start, end), ...]}, the parts between the lines as shares of its length."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 4:
        return {}
    quads, rules, h = _rules([_quad(x["polygon"]) for x in items], box, gray)
    if rules is None or not rules[3].any():
        return {}
    n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(rules[3], np.ones((5, 1), np.uint8)), connectivity=8)
    tall = np.isin(lab, [i for i in range(1, n) if stat[i, 3] >= 3.5 * h])
    out = {}
    for x, q in zip(items, quads):
        length, ht = float(np.linalg.norm(q[1] - q[0])), _height(q)
        m = int(length)
        if m < 1.2 * h:
            continue
        t = np.linspace(0, 1, m)[:, None]
        hit = np.zeros(m)
        levels = np.linspace(0.12, 0.88, 7)
        for v in levels:
            a, b = q[0] + (q[3] - q[0]) * v, q[1] + (q[2] - q[1]) * v
            p = np.round(a + (b - a) * t).astype(int)
            hit += tall[p[:, 1].clip(0, tall.shape[0] - 1), p[:, 0].clip(0, tall.shape[1] - 1)]
        on = cv2.dilate((hit >= 6).astype(np.uint8)[None], np.ones((1, max(3, int(0.12 * ht))), np.uint8))[0]
        parts, start = [], None
        for i in range(m + 1):
            free = i < m and not on[i]
            if free and start is None:
                start = i
            if not free and start is not None:
                if i - start >= 0.3 * ht:
                    parts.append((start / m, i / m))
                start = None
        if len(parts) > 1:
            out[x["id"]] = parts
    return out


def short(lines: list[dict], box, gray: np.ndarray) -> dict:
    """Text boxes that stop before their text does (a digit against the cell's side is easily cut off):
    {line id: [(start, end)]}, shares of the length as in `cuts`, below 0 or above 1. A box grows over
    ink that follows closely, never over a drawn line or another text."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 4:
        return {}
    quads, rules, h = _rules([_quad(x["polygon"]) for x in items], box, gray)
    if rules is None or not rules[1].any():
        return {}
    walls = cv2.dilate(cv2.bitwise_or(rules[1], rules[3]), np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(rules[4], cv2.bitwise_not(cv2.dilate(cv2.bitwise_or(rules[0], walls), np.ones((3, 1), np.uint8))))
    taken = np.zeros(ink.shape, np.int32)
    for k, q in enumerate(quads):
        cv2.fillConvexPoly(taken, np.round(q).astype(np.int32), k + 1)
    H, W = ink.shape
    out = {}
    for k, (x, q) in enumerate(zip(items, quads)):
        length, ht = float(np.linalg.norm(q[1] - q[0])), _height(q)
        if length < 0.3 * h or ht < 0.5 * h or ht > 1.8 * h:
            continue
        ends = []
        for e, (top, low) in enumerate(((q[0], q[3]), (q[1], q[2]))):
            step = (q[1] - q[0]) / length * (1 if e else -1)
            grown, gap = 0, 0
            for d in range(1, int(3 * ht)):
                p = np.round(top + step * d + (low - top) * np.linspace(0.15, 0.85, 15)[:, None]).astype(int)
                if p[:, 0].min() < 0 or p[:, 0].max() >= W or p[:, 1].min() < 0 or p[:, 1].max() >= H:
                    break
                if walls[p[:, 1], p[:, 0]].mean() > 180 or (np.isin(taken[p[:, 1], p[:, 0]], (0, k + 1), invert=True)).mean() > 0.3:
                    break
                if np.count_nonzero(ink[p[:, 1], p[:, 0]]) >= 2:
                    grown, gap = d, 0
                else:
                    gap += 1
                    if gap > 0.3 * ht:
                        break
            ends.append(grown if grown >= 0.18 * ht else 0)
        if any(ends):
            out[x["id"]] = [(-ends[0] / length, 1 + ends[1] / length)]
    return out


def missed(lines: list[dict], box, gray: np.ndarray) -> list[np.ndarray]:
    """Text in cells of a drawn grid where no text line was found: four corners on the page for each, around
    the cell's ink. Specks, ticks as thin as a line and cells full of ink are left out."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 4:
        return []
    quads, rules, h = _rules([_quad(x["polygon"]) for x in items], box, gray)
    got = _drawn(quads, [x["text"] for x in items], rules, h) if rules is not None else None
    if got is None:
        return []
    x0, y0, s = rules[5]
    lined = cv2.dilate(cv2.bitwise_or(rules[0], rules[1]), np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(rules[4], cv2.bitwise_not(lined))
    high = float(np.median([_height(q) for q in quads]))
    out = []
    for q in got[3]:
        w, t = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        if w < 0.6 * h or t < 0.8 * h or t > 4 * h:
            continue
        pad = 2
        M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, t], [0, t]]))
        cell = cv2.warpPerspective(ink, M, (int(w), int(t)), flags=cv2.INTER_NEAREST)
        cell[:pad], cell[-pad:], cell[:, :pad], cell[:, -pad:] = 0, 0, 0, 0
        n, _, stat, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
        good = [i for i in range(1, n) if stat[i, 3] >= 0.3 * high and stat[i, 4] >= 0.02 * high * high and stat[i, 3] < 1.4 * high]
        if not good or np.count_nonzero(cell) > 0.35 * cell.size:
            continue
        a, b = min(stat[i, 0] for i in good), min(stat[i, 1] for i in good)
        c, d = max(stat[i, 0] + stat[i, 2] for i in good), max(stat[i, 1] + stat[i, 3] for i in good)
        if d - b > 1.6 * high or d - b < 0.35 * high:
            continue
        m = 0.12 * (d - b)
        back = cv2.perspectiveTransform(np.float32([[[a - m, b - m], [c + m, b - m], [c + m, d + m], [a - m, d + m]]]), np.linalg.inv(M))[0]
        out.append(back / s + np.float32([x0, y0]))
    return out


def _quad(poly) -> np.ndarray:
    """Four corners, clockwise from the top left (a longer polygon gives its box)."""
    p = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(p) != 4:
        x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return p


def _named(cs: list[tuple], flat: list[tuple], room: dict, ids: list, texts: list) -> list[dict]:
    """(row, col, rowspan, colspan, item numbers) -> dicts. flat: each text's straightened box; room: the
    height each cell's area has, (row, col) -> (top, bottom), where it is known."""
    quads = [np.float32([[a, b], [c, b], [c, d], [a, d]]) for a, b, c, d in flat]
    look = _look(cs, flat, room)
    out = []
    for r, c, rs, cs_, its in sorted(cs, key=lambda x: (x[0], x[1])):
        order = _reading(its, quads)
        cell = {"row": int(r), "col": int(c), "rowspan": int(rs), "colspan": int(cs_), "lines": [ids[i] for i in order]}
        align, valign, width = look.get((r, c), (None, None, 0))
        if align:
            cell["align"] = align
        if valign:
            cell["valign"] = valign
        # a new line although its first word had room on the line before: it was meant
        breaks = []
        for i, j in zip(order, order[1:]):
            t = texts[j].strip()
            word = len(t.split(" ")[0]) / max(1, len(t)) * (flat[j][2] - flat[j][0])
            ht = flat[i][3] - flat[i][1]
            free = flat[i][2] - flat[i][0] + 1.15 * word < 0.88 * width
            # without drawn lines the cell's width is a guess: a step to the right or English under Khmer also tells
            told = not room and (flat[j][0] - flat[i][0] > 0.4 * ht and not align or
                                 KHMER.search(texts[i]) and not KHMER.search(t) and LATIN.search(t))
            if (free or told or BULLET.match(t)) and \
                    (flat[j][1] + flat[j][3]) / 2 > flat[i][3] - 0.2 * (flat[i][3] - flat[i][1]):
                breaks.append(ids[i])
        if breaks:
            cell["breaks"] = breaks
        out.append(cell)
    return out


def _look(cs: list[tuple], flat: list[tuple], room: dict) -> dict:
    """(row, col) -> (align, valign, width of the cell). A column's sides are where most of its cells' sides
    are; a text that fills its cell says nothing, it follows the rest of its column."""
    if not flat:
        return {}
    h = float(np.median([b[3] - b[1] for b in flat]))
    lefts, rights = {}, {}
    for r, c, _, w, its in cs:
        if (r, c) in room and room[r, c][2] is not None:
            lefts.setdefault(c, []).append(room[r, c][2])
            rights.setdefault(c + w, []).append(room[r, c][3])
        elif its and (r, c) not in room:
            lefts.setdefault(c, []).append(min(flat[i][0] for i in its))
            rights.setdefault(c + w, []).append(max(flat[i][2] for i in its))
    drawn = any(v[2] is not None for v in room.values())
    lo = {c: float(np.median(v) if drawn else min(v)) for c, v in lefts.items()}
    hi = {c: float(np.median(v) if drawn else max(v)) for c, v in rights.items()}
    out, votes = {}, {}
    for r, c, _, w, its in cs:
        if not its or c not in lo or c + w not in hi:
            continue
        x0, x1 = min(flat[i][0] for i in its), max(flat[i][2] for i in its)
        a, b = x0 - lo[c], hi[c + w] - x1
        free = a + b
        align = None
        if free > (1.2 if drawn else 0.6) * h:
            align = "center" if abs(a - b) < max(0.5 * h, 0.16 * free) else "left" if a < b else "right"
            if len(its) > 1 and align != "left":           # "left" when the lines share their left side but not the right
                l_, r_ = np.ptp([flat[i][0] for i in its]), np.ptp([flat[i][2] for i in its])
                if l_ < 0.25 * h < r_ and a < 1.5 * h:
                    align = "left"
        valign = None
        if (r, c) in room and room[r, c][0] is not None:
            up, down = min(flat[i][1] for i in its) - room[r, c][0], room[r, c][1] - max(flat[i][3] for i in its)
            if up + down > 1.6 * h and abs(up - down) > 0.5 * (up + down):
                valign = "top" if up < down else "bottom"
        out[r, c] = [align, valign, hi[c + w] - lo[c]]
        if align:                                          # headings follow the other headings, data its column
            votes.setdefault("top" if r == 0 else c if w == 1 else None, []).append(align)
    for (r, c), v in out.items():
        like = votes.get("top" if r == 0 and "top" in votes else c)
        if v[0] is None and like:
            v[0] = max(sorted(set(like)), key=like.count)
    return {k: (None if v[0] == "left" else v[0], v[1], v[2]) for k, v in out.items()}


def _reading(its, quads) -> list[int]:
    """Items of one cell top to bottom, then left to right."""
    its = list(its)
    if len(its) < 2:
        return its
    mid = {i: float(quads[i][:, 1].mean()) for i in its}
    ht = float(np.median([_height(quads[i]) for i in its]))
    out, row = [], []
    for i in sorted(its, key=lambda i: mid[i]):
        if row and mid[i] - mid[row[0]] > 0.5 * ht:
            out += sorted(row, key=lambda j: quads[j][:, 0].min())
            row = []
        row.append(i)
    return out + sorted(row, key=lambda j: quads[j][:, 0].min())


def _height(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


# --- drawn lines ---------------------------------------------------------------------------------------

def _rules(quads, box, gray):
    """The table's ruling lines: (quads in crop pixels, (horizontal mask, vertical mask), text height)."""
    H, W = gray.shape[:2]
    pts = np.concatenate(quads)
    x0, y0 = min(box[0], pts[:, 0].min()), min(box[1], pts[:, 1].min())
    x1, y1 = max(box[2], pts[:, 0].max()), max(box[3], pts[:, 1].max())
    m = 0.4 * float(np.median([_height(q) for q in quads])) + 3
    x0, y0, x1, y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(W, x1 + m)), int(min(H, y1 + m))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return quads, None, 0.0
    crop = gray[y0:y1, x0:x1]
    s = min(1.0, SIDE / max(crop.shape))
    if s < 1.0:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    quads = [(q - np.float32([x0, y0])) * s for q in quads]
    h = max(6.0, float(np.median([_height(q) for q in quads])))
    ink = cv2.adaptiveThreshold(cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_REPLICATE), 255,
                                cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, int(1.2 * h) | 1, 7)[2:-2, 2:-2]
    raw = ink.copy()
    for q in quads:                                        # letters are not lines
        c = q.mean(0)
        cv2.fillConvexPoly(ink, np.round(c + (q - c) * [0.98, 0.7]).astype(np.int32), 0)

    def lines_of(length: int, flat: bool, ink=ink, gap=0) -> np.ndarray:
        gap = gap or max(3, int(0.35 * h))
        k = (lambda a, b: np.ones((b, a), np.uint8)) if flat else (lambda a, b: np.ones((a, b), np.uint8))
        thick = cv2.dilate(ink, k(1, 3))                   # a slightly turned line steps by one pixel
        long_ = cv2.morphologyEx(cv2.morphologyEx(thick, cv2.MORPH_CLOSE, k(gap, 1)), cv2.MORPH_OPEN, k(length, 1))
        # of a solid area (a black heading, a photo) only the outline is a line
        solid = cv2.morphologyEx(long_, cv2.MORPH_OPEN, np.ones((max(6, int(0.45 * h)),) * 2, np.uint8))
        if not solid.any():
            return long_
        out = cv2.bitwise_and(long_, cv2.bitwise_not(cv2.dilate(solid, np.ones((3, 3), np.uint8))))
        cont = [c for c in cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(c) > 8 * h]
        edge = cv2.drawContours(np.zeros_like(solid), cont, -1, 255, 2)
        return cv2.bitwise_or(out, cv2.morphologyEx(edge, cv2.MORPH_OPEN, k(length // 2, 1)))

    # the edge of a shaded row counts as a line between rows (not as a grid line)
    soft = cv2.blur(crop, (max(3, int(0.8 * h)), 1)).astype(np.int16)
    step = np.zeros(crop.shape, np.uint8)
    step[2:-2] = (np.abs(soft[4:] - soft[:-4]) > 14) * np.uint8(255)
    for q in quads:
        c = q.mean(0)
        cv2.fillConvexPoly(step, np.round(c + (q - c) * [1.0, 1.0]).astype(np.int32), 0)
    step = cv2.morphologyEx(cv2.dilate(step, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, max(24, int(5 * h))), np.uint8))
    tall = lines_of(max(16, int(2.3 * h)), False, raw, 3)      # letters under each other leave gaps, a line does not
    up = cv2.bitwise_or(lines_of(max(12, int(1.5 * h)), False), tall)
    flat = cv2.bitwise_or(lines_of(max(16, int(3.0 * h)), True), lines_of(max(24, int(4.5 * h)), True, raw, 3))
    return quads, (flat, up, step, tall, raw, (x0, y0, s)), h


def _drawn(quads, texts, rules, h):
    """Cells as the closed areas between the drawn lines, or None when the table has no such grid."""
    flat, up = rules[:2]
    if not up.any() or not flat.any():
        return None
    # a line's ends often stop a little before the line they should meet
    e = max(3, int(0.45 * h)) | 1
    mask = cv2.bitwise_or(cv2.dilate(flat, np.ones((1, e), np.uint8)), cv2.dilate(up, np.ones((e, 1), np.uint8)))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if max(stat[i, 2], stat[i, 3]) >= 3 * h]
    if not keep:
        return None
    big = max(keep, key=lambda i: stat[i, 2] * stat[i, 3])
    bx, by, bw, bh = stat[big, :4]
    keep = [i for i in keep if stat[i, 0] >= bx - h and stat[i, 1] >= by - h and
            stat[i, 0] + stat[i, 2] <= bx + bw + h and stat[i, 1] + stat[i, 3] <= by + bh + h]
    mask = np.isin(lab, keep).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
    cv2.polylines(mask, [hull], True, 255, 2)              # a table with open sides gets them here
    inside = np.zeros_like(mask)
    cv2.fillConvexPoly(inside, hull, 255)
    n, area, stat2, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(inside, cv2.bitwise_not(mask)), connectivity=4)
    owner = []
    for q in quads:                                        # the area most of the text's middle lies in
        a, b = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
        p = np.round(a + (b - a) * np.linspace(0.06, 0.94, 25)[:, None]).astype(int)
        p[:, 0] = p[:, 0].clip(0, mask.shape[1] - 1)
        p[:, 1] = p[:, 1].clip(0, mask.shape[0] - 1)
        v = area[p[:, 1], p[:, 0]]
        v = v[v > 0]
        owner.append(int(np.bincount(v).argmax()) if len(v) else 0)
    pairs = _beside(quads)
    if sum(owner[a] != owner[b] and owner[a] and owner[b] for a, b in pairs) < max(1, 0.6 * len(pairs)):
        return None
    if len(set(owner) - {0}) < 3 or owner.count(0) > 0.15 * len(owner):
        return None
    # straighten with the grid's corners, then read rows and columns off the areas' edges
    p = np.stack([xs, ys], 1).astype(np.float32)
    s, d = p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]
    src = np.float32([p[s.argmin()], p[d.argmax()], p[s.argmax()], p[d.argmin()]])
    w = float(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    t = float(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    if w < 2 * h or t < h:
        return None
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [w, 0], [w, t], [0, t]]))
    boxes = {}
    used = set(owner) - {0}
    for k in range(1, n):
        x, y, cw, ch = stat2[k, :4]
        if k not in used and (cw < 0.6 * h or ch < 0.6 * h or stat2[k, 4] < 0.4 * cw * ch):
            continue
        part = (area[y:y + ch, x:x + cw] == k).astype(np.uint8)
        cont = max(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        g = cv2.perspectiveTransform((cont.reshape(1, -1, 2) + [x, y]).astype(np.float32), M)[0]
        boxes[k] = _sides(g)
    for wider in (1.0, 1.6, 2.4):                          # a bent photo needs more play between the sides
        X, xs_ = _edges(boxes, 0, 0.6 * h * wider)
        Y, ys_ = _edges(boxes, 1, 0.5 * h * wider)
        X, xs_ = _prune(X, Y, xs_, used, 1.3 * h)
        Y, ys_ = _prune(Y, X, ys_, used, 0.9 * h)
        if not (_askew(X, used) or _askew(Y, used)):
            break
    else:
        return None
    out, taken, kept = [], {}, []
    its_of = lambda k: [i for i, o in enumerate(owner) if o == k]
    for k in sorted(boxes, key=lambda k: k not in used):   # cells with text first, empty ones where there is room
        (c0, c1), (r0, r1) = X[k], Y[k]
        if c1 <= c0 or r1 <= r0:
            if its_of(k):
                return None
            continue
        its = its_of(k)
        spots = [(r, c) for r in range(r0, r1) for c in range(c0, c1)]
        if any(s in taken for s in spots):
            if not its:
                continue
            return None                                    # areas that overlap are no grid
        for s_ in spots:
            taken[s_] = k
        out.append((r0, c0, r1 - r0, c1 - c0, its))
        kept.append(k)
    for i, o in enumerate(owner):                          # text outside every area: the nearest cell
        if not o:
            c = quads[i].mean(0)[None, None]
            x, y = cv2.perspectiveTransform(c.astype(np.float32), M)[0, 0]
            j = min(range(len(out)), key=lambda j: _away(_box_of(boxes[kept[j]]), x, y))
            out[j][4].append(i)
    mids = {i: cv2.perspectiveTransform(quads[i].mean(0)[None, None].astype(np.float32), M)[0, 0] for i in range(len(quads))}
    out = _split_rows(_squeeze(_split_areas(out, xs_, ys_, mids, quads)), quads, texts)
    home = {i: k for k, c in enumerate(out) for i in c[4]}
    if sum(home[a] == home[b] for a, b in pairs) > 0.08 * len(pairs):
        return None
    cols = max(c[1] + c[3] for c in out)
    if len({k for c in out if c[4] for k in range(c[1], c[1] + (c[3] if c[3] < cols else 1))}) < 0.7 * cols:
        return None
    flat = []
    for q in quads:
        g = cv2.perspectiveTransform(q[None].astype(np.float32), M)[0]
        flat.append((float((g[0, 0] + g[3, 0]) / 2), float((g[0, 1] + g[1, 1]) / 2),
                     float((g[1, 0] + g[2, 0]) / 2), float((g[2, 1] + g[3, 1]) / 2)))
    room, seen = {}, {}
    for r, c, _, _, its in out:
        ks = {owner[i] for i in its} - {0}
        if len(ks) == 1:
            seen.setdefault(ks.pop(), []).append((r, c))
    for k, at in seen.items():
        if len(at) == 1:                                   # an area that was split says nothing about its parts
            x0, y0, x1, y1 = _box_of(boxes[k])
            room[at[0]] = (y0, y1, x0, x1)
    empty = [cv2.perspectiveTransform(np.float32([[[a, b], [c, b], [c, d], [a, d]]]), np.linalg.inv(M))[0]
             for k, (a, b, c, d) in ((k, _box_of(boxes[k])) for k in boxes if k not in used)]
    return out, flat, room, empty


def _split_areas(cs, xs, ys, mids, quads):
    """An area over several columns with texts side by side (a heading without lines), or over several
    rows with one text per row (a missing line): one cell per column or row."""
    out = []
    for r, c, a, b, its in cs:
        beside = {j for p in _beside([quads[i] for i in its]) for j in p} if len(its) > 1 and b > 1 else ()
        if beside:
            by: dict[int, list[int]] = {}
            for i in its:
                by.setdefault(min(range(c, c + b), key=lambda q: abs((xs[q] + xs[q + 1]) / 2 - mids[i][0])
                                  if not xs[q] <= mids[i][0] <= xs[q + 1] else -1), []).append(i)
            if len(by) > 1:
                out += [(r, q, a, 1, by.get(q, [])) for q in range(c, c + b)]
                continue
        if a > 1 and b > 1 and len(its) > 1:
            by = {}
            for i in its:
                by.setdefault(min(range(r, r + a), key=lambda q: abs((ys[q] + ys[q + 1]) / 2 - mids[i][1])), []).append(i)
            if len(by) == a:
                out += [(q, c, 1, b, by[q]) for q in range(r, r + a)]
                continue
        out.append((r, c, a, b, its))
    return out


def _sides(g: np.ndarray, bins: int = 12) -> np.ndarray:
    """An area's sides, (left, top, right, bottom), each measured near both ends: 4 x 2 numbers. Medians
    over slices of the outline, so one gap or bump does not move a side."""
    out = np.zeros((4, 2))
    for ax in (0, 1):
        v, along = g[:, ax], g[:, 1 - ax]
        k = ((along - along.min()) / (np.ptp(along) + 1e-6) * bins).astype(int).clip(0, bins - 1)
        s = [(i, v[k == i].min(), v[k == i].max()) for i in range(1, bins - 1) if (k == i).any()] or [(0, v.min(), v.max())]
        for e, part in enumerate(([x for x in s if x[0] < bins / 2] or s, [x for x in s if x[0] >= bins / 2] or s)):
            out[ax, e] = np.median([x[1] for x in part])
            out[ax + 2, e] = np.median([x[2] for x in part])
    return out


def _box_of(b: np.ndarray) -> tuple:
    return tuple(b.mean(1))


def _away(b, x, y) -> float:
    return max(b[0] - x, 0, x - b[2]) + max(b[1] - y, 0, y - b[3])


def _edges(boxes: dict, ax: int, tol: float):
    """Number the grid's lines along one axis: ({area: (first line, last line)}, line positions). Sides of
    areas that touch are one line when they are within `tol` where they meet, so a line may drift or
    bend slowly over the page (photos)."""
    keys = list(boxes)
    parent = list(range(2 * len(keys)))                    # node 2k: the start of area k, 2k+1: its end

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    B = np.array([boxes[k] for k in keys])                 # areas x (left, top, right, bottom) x (near, far end)
    m = B.mean(2)
    lo, hi = m[:, ax], m[:, ax + 2]
    slo, shi = m[:, 1 - ax], m[:, 3 - ax]
    for i in range(len(keys)):
        for j in range(len(keys)):
            if i == j:
                continue
            beside = min(shi[i], shi[j]) - max(slo[i], slo[j])
            if beside > 0.25 * min(shi[i] - slo[i], shi[j] - slo[j]) and abs(hi[i] - lo[j]) < 1.4 * tol:
                parent[find(2 * i + 1)] = find(2 * j)      # j follows i
            if -0.6 * tol < slo[j] - shi[i] < 2.5 * tol:     # j starts where i stops, across
                for p, e in ((ax, 0), (ax + 2, 1)):
                    for q, f in ((ax, 0), (ax + 2, 1)):
                        if e == f and abs(B[i, p, 1] - B[j, q, 0]) < tol:
                            parent[find(2 * i + e)] = find(2 * j + f)
    pos: dict[int, list[float]] = {}
    for i in range(len(keys)):
        pos.setdefault(find(2 * i), []).append(lo[i])
        pos.setdefault(find(2 * i + 1), []).append(hi[i])
    order = sorted(pos, key=lambda n: np.mean(pos[n]))
    # lines that never meet a common neighbour but lie at the same place
    number, mids = {}, []
    for n in order:
        v = float(np.mean(pos[n]))
        if mids and v - mids[-1] < 0.7 * tol:
            number[n] = len(mids) - 1
        else:
            mids.append(v)
            number[n] = len(mids) - 1
    return {k: (number[find(2 * i)], number[find(2 * i + 1)]) for i, k in enumerate(keys)}, mids


def _prune(along: dict, across: dict, mids: list, used: set, thin: float):
    """Take out grid lines that are no real ones: the second of two close lines with no text just between
    them (one line, found at two places), and a line in under a quarter of the rows that has no text on
    both sides in any of them (a stamp, a scribble, a watermark)."""
    along, mids = dict(along), list(mids)
    n = max((b for _, b in across.values()), default=0)

    def rows_at(k):
        return len({r for a, v in along.items() if k in v for r in range(*across[a])})

    def remove(k, same=False):                             # one line twice: join them; no line: join its two sides
        for a, (p, q) in along.items():
            along[a] = (p - (p >= k), q - (q >= k if same else q > k))
        mids.pop(k)

    k = 1                                                  # a strip without text that only some rows have
    while k < len(mids):
        strip = [a for a, v in along.items() if v == (k - 1, k)]
        if strip and not any(a in used for a in strip) and len(mids) > 3 and \
                len({r for a in strip for r in range(*across[a])}) < 0.6 * n:
            j = k if k < len(mids) - 1 and (k == 1 or rows_at(k) <= rows_at(k - 1)) else k - 1
            if 0 < j < len(mids) - 1:
                remove(j)
                continue
        k += 1
    k = 1
    while k < len(mids):
        between = any(along[a] == (k - 1, k) for a in used if a in along)
        drop = same = not between and mids[k] - mids[k - 1] < thin and len(mids) > 2
        if not drop and k < len(mids) - 1:
            touch = [a for a, v in along.items() if k in v]
            rows = {r for a in touch for r in range(*across[a])}
            side = [{r for a, v in along.items() if a in used and v[e] == k for r in range(*across[a])} for e in (0, 1)]
            drop = len(rows) < 0.25 * n and not side[0] & side[1]
        if not drop:
            k += 1
            continue
        remove(k, same)
    return along, mids


def _askew(spans: dict, used: set) -> bool:
    """Do areas half overlap (1-3 next to 2-4) along this axis? In a real grid they nest or stay apart."""
    v = [spans[k] for k in used]
    bad = sum(any(a[0] < b[0] < a[1] < b[1] or b[0] < a[0] < b[1] < a[1] for b in v) for a in v)
    return bad > 0.1 * len(v)


def _squeeze(cs: list[tuple]) -> list[tuple]:
    """Drop rows and columns that no cell starts in (two edges of one line)."""
    rs, ks = sorted({c[0] for c in cs}), sorted({c[1] for c in cs})
    R = lambda v: sum(q < v for q in rs)
    C = lambda v: sum(q < v for q in ks)
    return [(R(r), C(c), max(1, R(r + a) - R(r)), max(1, C(c + b) - C(c)), its) for r, c, a, b, its in cs]


def _split_rows(cs: list[tuple], quads, texts) -> list[tuple]:
    """A grid with vertical lines but none between its rows: one tall area per column. Split such a
    grid row by the text rows in it when they are numbered or the table has
    hardly any horizontal line. Otherwise the text rows are one cell's wrapped text."""
    shift, out = 0, []
    grid_rows = max(c[0] + c[2] for c in cs)
    for r in sorted({c[0] for c in cs}):
        row = [c for c in cs if c[0] == r]
        its = [i for c in row for i in c[4]]
        col = {i: c[1] for c in row for i in c[4]}
        bands = _bands(quads, its)
        full = [b for b in bands if len({col[i] for i in b}) >= max(2, 0.6 * sum(bool(c[4]) for c in row))]
        used = [c for c in row if c[4]]
        two = r > 0 and len(bands) == len(full) == 2 and len(used) > 2 and all(len(c[4]) == 2 for c in used)
        # every row numbered in its first column, or a table with hardly any line between its rows
        first = [[i for i in b if col[i] == used[0][1]] for b in full] if used else []
        numbered = bool(first) and all(len(b) == 1 and DIGIT.search(texts[b[0]]) and len(texts[b[0]]) < 6 for b in first)
        bare = grid_rows <= 3 and len(full) >= 4
        if any(c[2] > 1 for c in row) or not (numbered and (two or len(full) >= 3) or bare) or len(full) < 0.6 * len(bands):
            out += [(c[0] + shift, *c[1:]) for c in row]
            continue
        parts: list[list[int]] = []
        for b in bands:
            if parts and b not in full:
                parts[-1] += b
            else:
                parts.append(list(b))
        for j, b in enumerate(parts):
            out += [(r + shift + j, c[1], 1, c[3], [i for i in b if col[i] == c[1]]) for c in row]
        shift += len(parts) - 1
    return out


def _beside(quads) -> list[tuple[int, int]]:
    """Pairs of texts next to each other on one text row."""
    out = []
    b = [(q[:, 0].min(), (q[0, 1] + q[1, 1]) / 2, q[:, 0].max(), (q[2, 1] + q[3, 1]) / 2) for q in quads]
    for i, a in enumerate(quads):
        best, gap = None, None
        yr = (a[1, 1] + a[2, 1]) / 2
        for j, c in enumerate(quads):
            if i == j or b[j][0] < b[i][2] - 0.3 * _height(a):
                continue
            yl = (c[0, 1] + c[3, 1]) / 2
            if abs(yl - yr) < 0.5 * min(_height(a), _height(c)):
                g = b[j][0] - b[i][2]
                if gap is None or g < gap:
                    best, gap = j, g
        if best is not None:
            out.append((i, best))
    return out


# --- no vertical lines ---------------------------------------------------------------------------------

def _level(quads):
    """Turn the texts level (their median slope) and lean the columns upright (the lean that leaves the
    widest empty gaps). Returns (boxes, the same transform for other points)."""
    d = np.array([q[1] - q[0] + q[2] - q[3] for q in quads])
    wide = d[:, 0] > np.median(d[:, 0]) * 0.6
    c0 = np.concatenate(quads).mean(0)
    mid = np.array([q.mean(0) for q in quads])
    slope = d[:, 1] / np.maximum(d[:, 0], 1)
    a, b = float(np.median(slope[wide])), 0.0
    if wide.sum() >= 6 and np.ptp(mid[wide, 1]) > 0:       # a photo from an angle: the slope changes down the page
        b = float(np.polyfit(mid[wide, 1] - c0[1], slope[wide], 1)[0])
        if abs(b) * np.ptp(mid[:, 1]) > 0.12:
            b = 0.0

    def flat(p):
        p = np.asarray(p, np.float32).reshape(-1, 2)
        y = p[:, 1] - (a + b * (p[:, 1] - c0[1])) * (p[:, 0] - c0[0])
        return np.stack([p[:, 0], y], 1)

    qs = [flat(q) for q in quads]
    best, lean = None, 0.0
    if len(qs) > 5:
        for k in np.linspace(-0.12, 0.12, 25):
            iv = [((q[:, 0] - k * (q[:, 1] - c0[1])).min(), (q[:, 0] - k * (q[:, 1] - c0[1])).max()) for q in qs]
            score = _emptiness(iv) - 0.02 * abs(k)
            if best is None or score > best + 1e-6:
                best, lean = score, float(k)

    def move(p):
        p = flat(p)
        return np.stack([p[:, 0] - lean * (p[:, 1] - c0[1]), p[:, 1]], 1)

    out = []
    for q in quads:
        p = move(q)
        out.append((float((p[0, 0] + p[3, 0]) / 2), float((p[0, 1] + p[1, 1]) / 2),
                    float((p[1, 0] + p[2, 0]) / 2), float((p[2, 1] + p[3, 1]) / 2)))
    return out, move


def _emptiness(iv) -> float:
    """How clearly the intervals stand in columns: the mean square of how many texts share each x."""
    lo, hi = min(a for a, _ in iv), max(b for _, b in iv)
    n = 200
    c = np.zeros(n + 1)
    for a, b in iv:
        i, j = int((a - lo) / (hi - lo + 1e-6) * n), int((b - lo) / (hi - lo + 1e-6) * n)
        c[i] += 1
        c[min(n, j + 1)] -= 1
    c = np.cumsum(c)[:n]
    return float((c ** 2).mean() / (c.mean() ** 2 + 1e-6))


def _bands(quads_or_boxes, its=None) -> list[list[int]]:
    """Texts grouped into rows, top to bottom: a text joins the row it overlaps by 30% of the smaller
    height with any of its texts that stand beside it."""
    b = [(float(q[:, 0].min()), float((q[0, 1] + q[1, 1]) / 2), float(q[:, 0].max()), float((q[2, 1] + q[3, 1]) / 2))
         if isinstance(q, np.ndarray) else q for q in quads_or_boxes]
    its = list(range(len(b))) if its is None else list(its)
    out: list[list[int]] = []
    for i in sorted(its, key=lambda i: (b[i][1] + b[i][3]) / 2):
        hit = []
        for g, band in enumerate(out):
            for j in band:
                over = min(b[i][3], b[j][3]) - max(b[i][1], b[j][1])
                side = min(b[i][2], b[j][2]) - max(b[i][0], b[j][0])
                if over >= 0.3 * min(b[i][3] - b[i][1], b[j][3] - b[j][1]) and side < 0.2 * min(b[i][2] - b[i][0], b[j][2] - b[j][0]):
                    hit.append(g)
                    break
        if not hit:
            out.append([i])
        else:
            out[hit[0]].append(i)
            for g in hit[:0:-1]:
                out[hit[0]] += out.pop(g)
    return sorted(out, key=lambda g: np.mean([(b[i][1] + b[i][3]) / 2 for i in g]))


def _columns(boxes, bands) -> list[tuple[float, float]]:
    """Column intervals from the rows with the most texts."""
    most = max(len(b) for b in bands)
    rows = [b for b in bands if len(b) >= max(2, 0.7 * most)] or bands
    iv = sorted((boxes[i][0], boxes[i][2]) for b in rows for i in b)
    lo, hi = iv[0][0], max(b for _, b in iv)
    n = max(50, int(hi - lo) + 1)
    cover = np.zeros(n + 2)
    k = (n - 1) / max(1e-6, hi - lo)
    for b in rows:
        row = np.zeros(n + 2)
        for i in b:
            w = 0.02 * (boxes[i][2] - boxes[i][0])
            row[int((boxes[i][0] + w - lo) * k):int((boxes[i][2] - w - lo) * k) + 1] = 1
        cover += row
    full = cover[:n] > 0.12 * len(rows)
    out, start = [], None
    for x in range(n + 1):
        on = x < n and full[x]
        if on and start is None:
            start = x
        if not on and start is not None:
            out.append((lo + start / k, lo + x / k))
            start = None
    # two neighbours that no row fills both are one column (a short number under a wider name)
    at = lambda i: max(range(len(out)), key=lambda c: min(boxes[i][2], out[c][1]) - max(boxes[i][0], out[c][0]))
    c = 0
    while c + 1 < len(out):
        if any({c, c + 1} <= {at(i) for i in b} for b in bands):
            c += 1
        else:
            out[c:c + 2] = [(out[c][0], out[c + 1][1])]
    return out


def _gaps(quads, texts, rules) -> tuple:
    boxes, move = _level(quads)
    bands = _bands(boxes)
    cols = _columns(boxes, bands)
    h = float(np.median([b[3] - b[1] for b in boxes]))
    n = len(cols)

    def col_of(i) -> int:
        b = boxes[i]
        over = [min(b[2], c[1]) - max(b[0], c[0]) for c in cols]
        if max(over) > 0:
            return int(np.argmax(over))
        return int(np.argmin([abs((b[0] + b[2]) / 2 - (c[0] + c[1]) / 2) for c in cols]))

    col = [col_of(i) for i in range(len(boxes))]
    cuts = _flat_lines(rules, move, boxes) if rules is not None else []
    mids = [float(np.mean([(boxes[i][1] + boxes[i][3]) / 2 for i in b])) for b in bands]
    zone = [sum(y < m for y in cuts) for m in mids]        # which space between horizontal lines a row is in
    rows: list[list[int]] = []
    spans = len(set(zone))
    most = max(len(b) for b in bands)
    of = lambda b: {col[i] for i in b}
    single = all(len(of(a) & of(b)) < 2 for (a, y), (b, z) in zip(zip(bands, zone), zip(bands[1:], zone[1:])) if y == z and y != zone[0])
    if zone.count(zone[0]) > 1 and not all(_names(b, texts) for b, y in zip(bands, zone) if y == zone[0]):
        single = False
    if spans >= 3 and single:                              # a line under every row
        for z in sorted(set(zone)):
            rows.append([i for b, y in zip(bands, zone) if y == z for i in b])
    else:
        head = 1
        while head < len(bands) and zone[head] == zone[0] and len(set(zone)) > 1 and head < 3 and \
                len(bands) - head >= 1 and _names(bands[head], texts):
            head += 1
        if head == 1 and len(bands) > 2 and len(bands[1]) >= 0.6 * len(bands[0]) and zone[0] == zone[1] and \
                _names(bands[0], texts) and _names(bands[1], texts) and \
                _latin(bands[1], texts) > 0.6 and _latin(bands[0], texts) < 0.4 and \
                _latin([i for b in bands[2:] for i in b], texts) >= 0:
            head = 2                                       # the heading in Khmer, then in English
        rows.append([i for b in bands[:head] for i in b])
        ups = [min(boxes[i][1] for i in q) - max(boxes[i][3] for i in p) for p, q in zip(bands[head:], bands[head + 1:])]
        usual = float(np.median(ups)) if ups else 0.0
        for k in range(head, len(bands)):
            b, prev = bands[k], rows[-1]
            cs = {col[i] for i in b}
            above = {col[i] for i in prev}
            up = min(boxes[i][1] for i in b) - max(boxes[i][3] for i in bands[k - 1])
            down = min(boxes[i][1] for i in bands[k + 1]) - max(boxes[i][3] for i in b) if k + 1 < len(bands) else None
            alone = len(cs) == 1 and n > 1 and max(cs) < n - 1
            inset = min(boxes[i][0] for i in b) - min((boxes[i][0] for i in prev if col[i] in cs), default=0)
            close = inset > 0.4 * h or up < usual - 0.2 * h or _latin(b, texts) == 1 and \
                _latin([i for i in prev if col[i] in cs], texts) == 0
            if len(rows) > 1 and alone and cs <= above and len(above) > 1 and zone[k] == zone[k - 1] and \
                    inset > -0.5 * h and close and (down is None or up <= down + 0.25 * h):
                rows[-1] = prev + b
            elif k + 1 < len(bands) and alone and zone[k] == zone[k + 1] and down < min(up, usual) - 0.2 * h and abs(inset) < 1.2 * h and \
                    _latin(b, texts) == 0 and \
                    cs < of(bands[k + 1]):                 # the first line of a cell whose neighbours stand lower
                bands[k + 1] = b + bands[k + 1]
            else:
                rows.append(list(b))
    out = []
    r, first = 0, None
    for k in (3, 2, 1):                                    # the heading may be spread over up to three text rows
        its = [i for b in rows[:k] for i in b]
        if len(rows) > k and _names(its, texts):
            first = _heading(its, boxes, cols)
            if first:
                out += first
                r, rows = 2, rows[k:]
                break
    last_full = max((k for k, b in enumerate(rows) if len({col[i] for i in b}) >= max(3, 0.7 * most)), default=-1)
    for k, b in enumerate(rows):
        by: dict[int, list[int]] = {}
        for i in b:
            by.setdefault(col[i], []).append(i)
        ks = sorted(by)
        if len(b) == 1 and n > 1 and ks[0] == 0 and (k > 0 or first or len(rows) > 1):
            out.append((r, 0, 1, n, b))                    # a line of its own over the whole table
            r += 1
            continue
        if n > 2 and k > last_full and len(ks) == 2 and ks[1] == n - 1 and (k > 0 or first):
            out.append((r, 0, 1, n - 1, by[ks[0]]))        # "Total ... $5"
            out.append((r, n - 1, 1, 1, by[ks[1]]))
        elif n > 3 and len(b) == 2 and ks[0] == 0 and len(by) == 2 and \
                abs((boxes[by[ks[1]][0]][0] + boxes[by[ks[1]][0]][2] - cols[1][0] - cols[-1][1]) / 2) < 0.06 * (cols[-1][1] - cols[1][0]):
            out.append((r, 0, 1, 1, by[0]))                # "10:00 | break", centred over all the columns
            out.append((r, 1, 1, n - 1, by[ks[1]]))
        else:
            for c in ks:
                end = c + 1
                x1 = max(boxes[i][2] for i in by[c])
                while end < n and end not in by and len(b) < most and x1 > cols[end][0] + 0.6 * (cols[end][1] - cols[end][0]):
                    end += 1                               # a text over the next, empty column
                out.append((r, c, 1, end - c, by[c]))
        r += 1
    return out, boxes, {}


def _flat_lines(rules, move, boxes) -> list[float]:
    """Heights (levelled) of horizontal lines that cross at least 60% of the table."""
    flat = cv2.bitwise_or(rules[0], rules[2])
    w = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    h = float(np.median([b[3] - b[1] for b in boxes]))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(flat, np.ones((1, 9), np.uint8)), connectivity=8)
    found = []
    for i in range(1, n):
        if stat[i, 2] < 0.12 * w:
            continue
        x0, y0, cw, ch = stat[i, :4]
        ys, xs = np.nonzero(lab[y0:y0 + ch, x0:x0 + cw] == i)
        p = move(np.stack([xs[::7] + x0, ys[::7] + y0], 1)) if len(xs) > 7 else None
        if p is not None and np.ptp(np.percentile(p[:, 1], [5, 95])) < 12 + 0.02 * cw:
            found.append((float(np.median(p[:, 1])), float(p[:, 0].max() - p[:, 0].min())))
    found.sort()
    out: list[list[float]] = []
    for y, cw in found:
        if out and y - out[-1][0] < 0.5 * h:
            out[-1][1] += cw
        else:
            out.append([y, cw])
    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
    return [y for y, cw in out if cw >= 0.6 * w and top < y < bottom]


def _names(band, texts) -> bool:
    """Column names: hardly any text has a digit."""
    return sum(bool(DIGIT.search(texts[i])) for i in band) <= 0.2 * len(band)


def _latin(band, texts) -> float:
    return sum(len(LATIN.findall(texts[i])) > len(KHMER.findall(texts[i])) for i in band) / max(1, len(band))


def _heading(its, boxes, cols):
    """A heading with a wide name over several column names: (cells of its two rows) or None. Names that
    stand between the two rows' heights span both."""
    if len(its) < 4:
        return None
    n = len(cols)
    mid = {i: (boxes[i][1] + boxes[i][3]) / 2 for i in its}
    h = float(np.median([boxes[i][3] - boxes[i][1] for i in its]))
    top, low = min(mid.values()), max(mid.values())
    if low - top < 0.7 * h:
        return None
    level = {i: (mid[i] - top) / (low - top) for i in its}
    lower = [i for i in its if level[i] > 0.72]
    at = {}
    for i in its:
        over = [min(boxes[i][2], c[1]) - max(boxes[i][0], c[0]) for c in cols]
        at[i] = int(np.argmax(over)) if max(over) > 0 else \
            int(np.argmin([abs((boxes[i][0] + boxes[i][2]) / 2 - (c[0] + c[1]) / 2) for c in cols]))
    low_cols = {at[i] for i in lower}
    out, done = [], set()
    for u in sorted((i for i in its if level[i] < 0.28), key=lambda i: boxes[i][0]):
        x = (boxes[u][0] + boxes[u][2]) / 2
        best = None
        for a in range(n):
            for b in range(a + 1, n):
                cs = range(a, b + 1)
                if not all(c in low_cols and c not in done for c in cs) or \
                        any(at[i] in cs and i not in lower and i != u for i in its):
                    continue
                off = abs(x - (cols[a][0] + cols[b][1]) / 2)
                if off < 0.25 * (cols[b][1] - cols[a][0]) and (best is None or off - 0.5 * h * (b - a) < best[0]):
                    best = (off - 0.5 * h * (b - a), a, b)
        if best is None:
            continue
        _, a, b = best
        out.append((0, a, 1, b - a + 1, [u]))
        for c in range(a, b + 1):
            out.append((1, c, 1, 1, [i for i in lower if at[i] == c]))
            done.add(c)
    if not out:
        return None
    rest: dict[int, list[int]] = {}
    for i in its:
        if at[i] not in done:
            rest.setdefault(at[i], []).append(i)
    return out + [(0, c, 2, 1, v) for c, v in rest.items()]
