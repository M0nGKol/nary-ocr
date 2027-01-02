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
import zlib
from copy import deepcopy

import cv2
import numpy as np

SIDE = 1400             # the table is looked at with its long side at most this many pixels
KHMER = re.compile(r"[\u1780-\u17d3]")
LATIN = re.compile(r"[A-Za-z]")
BULLET = re.compile(r"[-\u2013\u2022\u25cf\u25aa]\s?[^\W\d]|[0-9\u17e0-\u17e9]{1,2}[.)]\s")     # "- item", "2. item"
RULE = re.compile(r"^\s*(?:[.\u2026\u00b7_][\s.\u2026\u00b7_]*|[-=~*][\s\-=~*]{2,})$")      # a separator read as text ("-" is a value)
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
        quads, rules, h, got = _grid(quads, texts, box, gray)
        if got is not None:
            return _named(*got[:3], ids, texts)
    keep = [k for k, t in enumerate(texts) if not RULE.match(t)]      # a dotted line across the table fills no column
    if 1 < len(keep) < len(texts):
        quads, ids, texts = ([v[k] for k in keep] for v in (quads, ids, texts))
    return _named(*_gaps(quads, texts, rules), ids, texts)


def has_grid(lines: list[dict], box, gray: np.ndarray) -> bool:
    """Are the cells of this table drawn on the page?"""
    items = [x for x in lines if (x.get("text") or "").strip()]
    return bool(items) and _grid([_quad(x["polygon"]) for x in items], [x["text"] for x in items], box, gray)[3] is not None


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


def column_cuts(lines: list[dict], box, gray: np.ndarray) -> dict:
    """The same as `cuts` for a table without drawn upright lines: a text box that lies over two or more of the table's
    columns ("2 3.500", two column names found as one) is cut where its ink leaves a gap between those columns.
    The columns come from all rows together (_columns), so one such box does not change them.
    Read the parts with page.read_parts(..., keep=0.8): a cut that loses letters or digits is not taken."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 6:
        return {}
    quads, rules, h = _rules([_quad(x["polygon"]) for x in items], box, gray)
    if rules is None or rules[3].any():
        return {}
    return _column_cuts(items, quads, rules[4], h)


def _column_cuts(items: list[dict], quads: list, ink: np.ndarray, h: float) -> dict:
    keep = [k for k, x in enumerate(items) if not RULE.match(x["text"])]
    if len(keep) < 6:
        return {}
    qs = [quads[k] for k in keep]
    boxes, move = _level(qs)
    bands = _bands(boxes)
    cols = _columns(boxes, bands) if len(bands) >= 3 else []
    if len(cols) < 2:
        return {}
    row = {i: len(b) for b in bands for i in b}
    out = {}
    for n, (k, q) in enumerate(zip(keep, qs)):
        b = boxes[n]
        over = [c for c, (a, z) in enumerate(cols) if min(b[2], z) - max(b[0], a) >= 0.5 * (z - a)]
        m, ht = int(np.linalg.norm(q[1] - q[0])), _height(q)
        if len(over) < 2 or m < 1.2 * h:
            continue
        t = np.linspace(0, 1, m)[:, None]
        hit = np.zeros(m)
        for v in np.linspace(0.2, 0.8, 7):
            a, z = q[0] + (q[3] - q[0]) * v, q[1] + (q[2] - q[1]) * v
            pts = np.round(a + (z - a) * t).astype(int)
            hit += ink[pts[:, 1].clip(0, ink.shape[0] - 1), pts[:, 0].clip(0, ink.shape[1] - 1)] > 0
        free = hit < 2                                     # a row of dots under the text is no ink
        xs = move((q[0] + q[3]) / 2 + ((q[1] + q[2]) / 2 - (q[0] + q[3]) / 2) * t)[:, 0]
        ends = np.flatnonzero(~free)
        if not len(ends):
            continue
        marks = []
        for c in over[:-1]:
            lo, hi = cols[c][1], cols[c + 1][0]
            at = np.flatnonzero(free & (xs >= lo - 0.3 * h) & (xs <= hi + 0.3 * h) & (np.arange(m) > ends[0]) & (np.arange(m) < ends[-1]))
            runs = [r for r in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1) if len(r)]
            if not runs:
                continue
            run = max(runs, key=len)
            # a space between two words is a gap too: it counts only in a row of cells, or when it is wide
            if len(run) >= 0.8 * ht or len(run) >= 0.3 * ht and row.get(n, 1) >= 2:
                marks.append((int(run[0]), int(run[-1]) + 1))
        def parts_of(ms):
            edges = [int(ends[0])] + [v for a, z in ms for v in (a, z)] + [int(ends[-1]) + 1]
            return [(a, z) for a, z in zip(edges[::2], edges[1::2]) if z - a >= 0.3 * ht]

        # every part must be the text of one column ("Grand | Total" over two columns is one name); else only wide gaps cut
        one = lambda a, z: any(xs[a] >= lo - 0.6 * h and xs[z - 1] <= hi + 0.6 * h for lo, hi in cols)   # noqa: E731
        parts = parts_of(marks)
        if not all(one(a, z) for a, z in parts):
            parts = parts_of([(a, z) for a, z in marks if z - a >= 0.8 * ht])
        if len(parts) > 1:
            out[items[k]["id"]] = [(max(0, a - 2) / m, min(m, z + 2) / m) for a, z in parts]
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
    quads, rules, h, got = _grid([_quad(x["polygon"]) for x in items], [x["text"] for x in items], box, gray)
    if got is None:
        return []
    look = _inks(quads, rules, h)
    return [b for q in got[3] for b in look(q)]


def gaps(lines: list[dict], box, gray: np.ndarray) -> list[np.ndarray]:
    """Text in the open cells of a table without drawn cells, where no text line was found (a lone "1" under
    "Quantity"): four corners on the page for each. Only ink as high and nearly as dark as the table's print."""
    items = [x for x in lines if (x.get("text") or "").strip() and not RULE.match(x["text"])]
    if len(items) < 4:
        return []
    page = [_quad(x["polygon"]) for x in items]
    quads, rules, h, got = _grid(page, [x["text"] for x in items], box, gray)
    if got is not None or rules is None:
        return []
    cs = _gaps(quads, [x["text"] for x in items], rules)[0]
    x0, y0, s = rules[5]
    high = float(np.median([_height(q) for q in quads]))
    ink = _ink(rules, high)
    H, W = ink.shape
    dark = _darkness(gray, rules, high)
    print_ = np.zeros_like(ink)
    for q in quads:
        cv2.fillConvexPoly(print_, np.round(q).astype(np.int32), 255)
    least = 0.6 * _depth(dark, cv2.bitwise_and(print_, ink))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(ink, cv2.bitwise_not(print_)), connectivity=8)
    cols: dict = {}
    for r, c, a, w, its in cs:
        if w == 1:
            cols.setdefault(c, []).extend(its)
    out = []
    for r in sorted({c[0] for c in cs}):
        row = [c for c in cs if c[0] <= r < c[0] + c[2] and c[4]]
        if len(row) < 2 or any(c[2] > 1 for c in row):
            continue
        have = {k for c in row for k in range(c[1], c[1] + c[3])}
        first = [min(c[4], key=lambda i: quads[i][:, 1].mean()) for c in row]     # each cell's first line
        for c, its in cols.items():
            if c in have or len(its) < 1:
                continue
            u, v = min(quads[i][:, 0].min() for i in its) - 0.5 * high, max(quads[i][:, 0].max() for i in its) + 0.5 * high
            near = min(first, key=lambda i: abs(quads[i][:, 0].mean() - (u + v) / 2))
            q = quads[near]
            slope = (q[1, 1] - q[0, 1]) / max(1.0, q[1, 0] - q[0, 0])
            mid = float(q[:, 1].mean() + slope * ((u + v) / 2 - q[:, 0].mean()))
            good = [i for i in range(1, n) if u <= stat[i, 0] and stat[i, 0] + stat[i, 2] <= v and 0.35 * high < stat[i, 3] < 1.3 * high and
                    abs(stat[i, 1] + stat[i, 3] / 2 - mid) < 0.35 * high and _depth(dark, lab == i) > least]
            if good:
                a, b = min(stat[i, 0] for i in good) - 0.25 * high, min(stat[i, 1] for i in good) - 0.2 * high
                c_, d = max(stat[i, 0] + stat[i, 2] for i in good) + 0.25 * high, max(stat[i, 1] + stat[i, 3] for i in good) + 0.2 * high
                out.append((np.float32([[a, b], [c_, b], [c_, d], [a, d]]) / s + np.float32([x0, y0])).astype(np.float32))
    return out


def _darkness(gray, rules, high: float) -> np.ndarray:
    """How much darker than the paper around it each pixel is."""
    x0, y0, s = rules[5]
    H, W = rules[4].shape
    k = (int(high) | 1,) * 2
    page = cv2.resize(gray[y0:y0 + int(np.ceil(H / s)), x0:x0 + int(np.ceil(W / s))], (W, H), interpolation=cv2.INTER_AREA)
    return (cv2.blur(cv2.morphologyEx(page, cv2.MORPH_CLOSE, np.ones(k, np.uint8)), k).astype(np.int16) - page).clip(0)


def _depth(dark: np.ndarray, mask) -> float:
    v = dark[mask > 0]
    return float(np.percentile(v, 75)) if len(v) > 5 else 0.0


def loose(lines: list[dict], box, gray: np.ndarray, sure: float = 0.9) -> dict:
    """Texts alone in a cell of a drawn grid whose box cuts their ink, for unsure ones also a little:
    {line id: four new corners}."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 4:
        return {}
    quads, rules, h, got = _grid([_quad(x["polygon"]) for x in items], [x["text"] for x in items], box, gray)
    if got is None:
        return {}
    look = _inks(quads, rules, h)
    x0, y0, s = rules[5]
    out = {}
    for i, q in got[4].items():
        if len(found := look(q)) == 1:
            b = found[0]
            a, c = _quad(items[i]["polygon"]), _quad(b)
            ht = _height(c)
            over = [a[:, 0].min() - c[:, 0].min(), a[:, 1].min() - c[:, 1].min(), c[:, 0].max() - a[:, 0].max(), c[:, 1].max() - a[:, 1].max()]
            if (0.05 if items[i].get("confidence", 1.0) < sure else 0.15) * ht < max(over) < 1.5 * ht:
                out[items[i]["id"]] = b
    return out


def _inks(quads, rules, h):
    """cell corners -> [four corners on the page around each line of ink]: one line, or a few under each other
    ("Khmer / English"); nothing when the ink is no text."""
    x0, y0, s = rules[5]
    high = float(np.median([_height(q) for q in quads]))
    ink = _ink(rules, high)

    def look(q):
        w, t = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        if w < 0.6 * h or t < 0.8 * h or t > 4 * h:
            return []
        pad = 2
        M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, t], [0, t]]))
        cell = cv2.warpPerspective(ink, M, (int(w), int(t)), flags=cv2.INTER_NEAREST)
        cell[:pad], cell[-pad:], cell[:, :pad], cell[:, -pad:] = 0, 0, 0, 0
        n, _, stat, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
        good = [i for i in range(1, n) if stat[i, 3] >= 0.3 * high and stat[i, 4] >= 0.02 * high * high and stat[i, 3] < 1.4 * high]
        if not good or np.count_nonzero(cell) > 0.35 * cell.size:
            return []
        rows, big = [], sorted(good, key=lambda i: stat[i, 1])
        for i in big:                                      # letters that share some height are one line
            u, v = stat[i, 1], stat[i, 1] + stat[i, 3]
            if rows and u < rows[-1][1] - 0.1 * high:
                rows[-1] = [rows[-1][0], max(v, rows[-1][1]), rows[-1][2] + [i]]
            else:
                rows.append([u, v, [i]])
        if len(rows) > 1 and rows[-1][1] - rows[0][0] <= 1.6 * high:
            rows = [[rows[0][0], rows[-1][1], big]]
        if len(rows) > 3 or any(not 0.35 * high <= v - u <= 1.6 * high for u, v, _ in rows):
            return []
        out = []
        for u, v, its in rows:
            a, c = min(stat[i, 0] for i in its), max(stat[i, 0] + stat[i, 2] for i in its)
            m = 0.12 * (v - u)
            back = cv2.perspectiveTransform(np.float32([[[a - m, u - m], [c + m, u - m], [c + m, v + m], [a - m, v + m]]]), np.linalg.inv(M))[0]
            out.append(back / s + np.float32([x0, y0]))
        return out
    return look


def _ink(rules, high: float) -> np.ndarray:
    """What is printed or written, without the table's lines. A stroke as short as a letter is no line ("1")."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(rules[1], connectivity=8)
    up = np.isin(lab, [i for i in range(1, n) if stat[i, 3] > 2.2 * high]).astype(np.uint8) * 255
    return cv2.bitwise_and(rules[4], cv2.bitwise_not(cv2.dilate(cv2.bitwise_or(rules[0], up), np.ones((3, 3), np.uint8))))


def unread(lines: list[dict], box, gray: np.ndarray) -> list[list[float]]:
    """Boxes of what is written in cells that have no text (handwriting the reader could not read), as dark as
    the table's print at least by half: folds and shadows are left out."""
    items = [x for x in lines if (x.get("text") or "").strip()]
    if len(items) < 4:
        return []
    quads, rules, h, got = _grid([_quad(x["polygon"]) for x in items], [x["text"] for x in items], box, gray)
    if got is None:
        return []
    x0, y0, s = rules[5]
    high = float(np.median([_height(q) for q in quads]))
    ink = _ink(rules, high)
    dark = _darkness(gray, rules, high)
    print_ = np.zeros_like(ink)
    for q in quads:
        cv2.fillConvexPoly(print_, np.round(q).astype(np.int32), 255)
    least = 0.5 * _depth(dark, cv2.bitwise_and(print_, ink))
    out = []
    for q in got[3]:
        cell = np.zeros_like(ink)
        c = q.mean(0)
        cv2.fillConvexPoly(cell, np.round(c + (q - c) * 0.97).astype(np.int32), 255)
        n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(ink, cell), connectivity=8)
        good = [i for i in range(1, n) if stat[i, 3] >= 0.5 * high and stat[i, 4] >= 0.05 * high * high and _depth(dark, lab == i) > least]
        if good:
            a, b = min(stat[i, 0] for i in good), min(stat[i, 1] for i in good)
            c_, d = max(stat[i, 0] + stat[i, 2] for i in good), max(stat[i, 1] + stat[i, 3] for i in good)
            m = 0.15 * high
            out.append([round(float(v), 1) for v in ((a - m) / s + x0, (b - m) / s + y0, (c_ + m) / s + x0, (d + m) / s + y0)])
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
    even = {}
    if not drawn:                                          # no cell sides to compare with: the side most of a column shares
        for c in lo:
            b = [(min(flat[i][0] for i in its), max(flat[i][2] for i in its)) for r, k, _, w, its in cs if k == c and w == 1 and its and r > 0]
            if len(b) > 1:
                x = np.array(b)
                off = [float(np.abs(v - np.median(v)).mean()) for v in (x[:, 0], x[:, 1], x.mean(1))]
                off[c > 0 and c == max(lo)] -= 0.15 * h            # when in doubt: amounts in the last column right, others left
                even[c] = "left" if off[0] <= min(off) else "right" if off[1] <= off[2] else "center"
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
        if w == 1 and not drawn and r > 0 and (c in even or c == 0):
            align = even.get(c, "left")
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

_LAST: list = [None]                                       # the last table looked at: its key and its grid


def _grid(quads, texts, box, gray):
    """`_find_grid`, remembered: each step of a table (missed text, cut text, cells) asks for the same grid."""
    key = (b"".join(np.asarray(q, np.float32).tobytes() for q in quads), tuple(texts), tuple(float(v) for v in box),
           gray.shape, zlib.crc32(np.ascontiguousarray(gray)))
    last = _LAST[0]
    if last is None or last[0] != key:
        last = _LAST[0] = key, _find_grid(quads, texts, box, gray)
    q, rules, h, got = last[1]
    return [x.copy() for x in q], rules, h, deepcopy(got)


def _find_grid(quads, texts, box, gray):
    """The drawn grid: (quads in crop pixels, lines, text height, cells or None). Forms with a thick frame or
    with a smaller box under the grid (an invoice's total) are read a second way."""
    new, rules, h = _rules(quads, box, gray)
    if rules is None:
        return new, None, h, None
    got = _drawn(new, texts, rules, h)
    new2, rules2, h2 = _rules(quads, box, gray, frame=True)
    if _hangs(rules2, h2) or got is None and _walls(rules2, h2) >= 3:
        other = _drawn(new2, texts, rules2, h2, body=True)
        if other is not None and not _odd(other[0]) and (got is None or _odd(got[0])):   # only for a clean grid
            return new2, rules2, h2, other
    return new, rules, h, got


def _rules(quads, box, gray, frame: bool = False):
    """The table's ruling lines: (quads in crop pixels, (horizontal mask, vertical mask), text height).
    frame: lines thicker than usual count too."""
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
        if frame:
            solid = _areas(solid, h)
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


def _areas(solid: np.ndarray, h: float) -> np.ndarray:
    """Without the thin parts: a frame printed thicker than the inner lines is a line all the same."""
    if not solid.any():
        return solid
    n, lab = cv2.connectedComponents(solid, connectivity=8)
    deep = cv2.distanceTransform(cv2.copyMakeBorder(solid, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]
    thick = np.zeros(n)
    np.maximum.at(thick, lab.ravel(), deep.ravel())
    thick[0] = np.inf
    return cv2.bitwise_and(solid, np.where(2 * thick[lab] < 0.8 * h, 0, 255).astype(np.uint8))


def _corners(flat: np.ndarray, width: float) -> np.ndarray | None:
    """The ends of the first and the last line that run over most of the width: the grid's corners when a
    smaller box hangs on it."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(flat, np.ones((3, 9), np.uint8)), connectivity=8)
    wide = [i for i in range(1, n) if stat[i, 2] > 0.8 * width]
    if len(wide) < 3:
        return None
    ends = []
    for i in (min(wide, key=lambda i: stat[i, 1] + stat[i, 3] / 2), max(wide, key=lambda i: stat[i, 1] + stat[i, 3] / 2)):
        x, y, w, t = stat[i, :4]
        part = lab[y:y + t, x:x + w] == i
        m = max(4, w // 40)
        ends.append([(x + a, y + float(np.nonzero(part[:, c])[0].mean())) for a, c in ((0, slice(0, m)), (w - 1, slice(w - m, w)))])
    (a, b), (d, c) = ends
    return np.float32([a, b, c, d])


def _walls(rules, h: float) -> int:
    """How many vertical lines run over most of the table's height."""
    ys = np.flatnonzero(rules[0].any(1))
    if not len(ys):
        return 0
    n, _, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(rules[1], np.ones((max(3, int(0.6 * h)) | 1, 3), np.uint8)), connectivity=8)
    return int((stat[1:, 3] > 0.7 * (ys[-1] - ys[0])).sum())


def _odd(cs: list[tuple]) -> bool:
    """Not a clean grid: merged cells, rows without text above the first text, or gaps (but in the last row)."""
    rows, cols = max(c[0] + c[2] for c in cs), max(c[1] + c[3] for c in cs)
    return any(c[2] > 1 or c[3] > 1 for c in cs) or min((c[0] for c in cs if c[4]), default=0) > 0 or \
        len({c[:2] for c in cs if c[0] < rows - 1}) < (rows - 1) * cols


def _hangs(rules, h: float) -> bool:
    """A box under the last long line, at one side of the grid only: its bottom is much shorter than the grid is wide."""
    flat, up = rules[:2]
    e = max(3, int(0.45 * h)) | 1
    mask = cv2.bitwise_or(cv2.dilate(flat, np.ones((1, e), np.uint8)), cv2.dilate(up, np.ones((e, 1), np.uint8)))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return False
    big = 1 + int(np.argmax(stat[1:, 2] * stat[1:, 3]))
    own = (lab == big).astype(np.uint8) * 255
    c = _corners(cv2.bitwise_and(flat, own), stat[big, 2])
    if c is None:
        return False
    ys, xs = np.nonzero(own)
    low = c[3, 1] + (c[2, 1] - c[3, 1]) * (xs - c[3, 0]) / max(1.0, c[2, 0] - c[3, 0])
    under = ys > low + 1.2 * h
    return bool(under.sum() > 4 * h and np.ptp(xs[under]) < 0.7 * stat[big, 2] and
                (cv2.bitwise_and(flat, own)[ys[under], xs[under]] > 0).sum() > 1.5 * h)


def _drawn(quads, texts, rules, h, body: bool = False):
    """Cells as the closed areas between the drawn lines, or None when the table has no such grid.
    body: straighten with the long lines only, and leave text out that stands beside a box under the grid; a
    label right next to that box is its cell."""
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
    src = _corners(flat, bw) if body else None
    out_ = []                                              # texts that are not in the grid
    if src is not None:
        W_, T_ = float(np.linalg.norm(src[1] - src[0])), float(np.linalg.norm(src[3] - src[0]))
        M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [W_, 0], [W_, T_], [0, T_]]))
        for k in set(owner) - {0}:                         # closed by no line on one side: the hull runs across it
            cont = max(cv2.findContours((area == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            g = cv2.perspectiveTransform(cont.astype(np.float32), M)[:, 0]
            if g[:, 1].min() > T_ - h and cv2.contourArea(g) < 0.8 * np.ptp(g[:, 0]) * np.ptp(g[:, 1]):
                out_ += [i for i, o in enumerate(owner) if o == k]
                area[area == k] = 0
        out_ += [i for i, o in enumerate(owner) if o == 0 and cv2.perspectiveTransform(quads[i].mean(0)[None, None], M)[0, 0, 1] > T_]
        for i in out_:
            owner[i] = 0
        stat2 = stat2.copy()
        mid = cv2.perspectiveTransform((stat2[:, :2] + stat2[:, 2:4] / 2).astype(np.float32)[None], M)[0]
        gone = [k for k in range(1, n) if not (area == k).any() or mid[k, 1] < 0]
        stat2[gone, 2:] = 0
        owner = [0 if o in gone else o for o in owner]
    elif body:
        return None
    lost = set(out_)
    if body and owner.count(0) > len(lost):
        return None
    pairs = [(a, b) for a, b in _beside(quads) if a not in lost and b not in lost]
    if sum(owner[a] != owner[b] and owner[a] and owner[b] for a, b in pairs) < max(1, 0.6 * len(pairs)):
        return None
    if len(set(owner) - {0}) < 3 or owner.count(0) - len(lost) > 0.15 * (len(owner) - len(lost)):
        return None
    # straighten with the grid's corners, then read rows and columns off the areas' edges
    p = np.stack([xs, ys], 1).astype(np.float32)
    s, d = p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]
    if src is None:
        src = np.float32([p[s.argmin()], p[d.argmax()], p[s.argmax()], p[d.argmin()]])
    w = float(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    t = float(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    if w < 2 * h or t < h:
        return None
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [w, 0], [w, t], [0, t]]))
    boxes = {}
    used = set(owner) - {0}
    if src is not None and body:
        used |= {k for k in range(1, n) if stat2[k, 2] > 2 * h and stat2[k, 3] > h and mid[k, 1] > T_}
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
        if not o and i not in lost:
            c = quads[i].mean(0)[None, None]
            x, y = cv2.perspectiveTransform(c.astype(np.float32), M)[0, 0]
            j = min(range(len(out)), key=lambda j: _away(_box_of(boxes[kept[j]]), x, y))
            out[j][4].append(i)
    mids = {i: cv2.perspectiveTransform(quads[i].mean(0)[None, None].astype(np.float32), M)[0, 0] for i in range(len(quads))}
    out = _split_rows(_squeeze(_split_areas(out, xs_, ys_, mids, quads)), quads, texts)
    for i in out_:                                         # "Total" beside its box
        g = cv2.perspectiveTransform(quads[i][None].astype(np.float32), M)[0]
        y = float(g[:, 1].mean())
        for r, c, a, _, its in list(out):
            if c > 0 and ys_[r] < y < ys_[r + a] and g[:, 0].min() > xs_[c - 1] - 0.5 * h and g[:, 0].max() < xs_[c] + 0.5 * h and \
                    not any(i_ in its for i_ in out_):
                same = next((x for x in out if x[:2] == (r, c - 1)), None)
                if same is None:
                    out.append((r, c - 1, a, 1, [i]))
                elif all(j in lost for j in same[4]) and same[4]:
                    same[4].append(i)
                break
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
             for k, (a, b, c, d) in ((k, _box_of(boxes[k])) for k in boxes if not its_of(k))]
    alone = {seen_[0]: cv2.perspectiveTransform(np.float32([[[a, b], [c, b], [c, d], [a, d]]]), np.linalg.inv(M))[0]
             for k in used for seen_ in [its_of(k)] if len(seen_) == 1 and k in boxes for a, b, c, d in [_box_of(boxes[k])]}
    return out, flat, room, empty, alone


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
        bands = _bands_chain(quads, its)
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
    bend = 0.0
    span = float(np.ptp(np.concatenate(quads)[:, 0]))
    if wide.sum() >= 8 and np.ptp(mid[wide, 0]) > 0.4 * span:
        # curled paper: the slope of the texts changes from left to right. The texts' own slopes say so, whatever rows
        # they stand in, so a table of two-line cells cannot be taken for a bent one.
        x = mid[wide, 0] - c0[0]
        rest = slope[wide] - a - b * (mid[wide, 1] - c0[1])
        w = d[wide, 0]
        xm, rm = np.average(x, weights=w), np.average(rest, weights=w)
        var = np.average((x - xm) ** 2, weights=w)
        k = float(np.average((x - xm) * (rest - rm), weights=w) / max(var, 1e-6))
        left = rest - rm - k * (x - xm)
        told = 1 - np.average(left ** 2, weights=w) / max(np.average((rest - rm) ** 2, weights=w), 1e-12)
        if abs(k) * span / 2 >= BEND_FROM and told >= 0.5:
            bend, a = k, a + float(rm - k * xm)

    def flat(p):
        p = np.asarray(p, np.float32).reshape(-1, 2)
        x = p[:, 0] - c0[0]
        y = p[:, 1] - (a + b * (p[:, 1] - c0[1])) * x - bend * x * x / 2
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


def _bands_chain(quads_or_boxes, its=None) -> list[list[int]]:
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


ROW_GAP = 0.45           # text rows are at least this far apart (of a text height), measured between their middles
BRIDGE = 0.5            # a text that lies over half of two texts of another row is no evidence for columns
TALL = 1.35             # a box this much higher than the table's usual text may hold a dotted line or the next row's marks
VALLEY = 0.34           # a gap between columns may be crossed by a third of the rows that fill the columns beside it
BEND_FROM = 0.03        # curled paper: the texts' own slopes change by this much (radians) from the middle to the side


def _boxes(quads_or_boxes) -> list[tuple]:
    return [(float(q[:, 0].min()), float((q[0, 1] + q[1, 1]) / 2), float(q[:, 0].max()), float((q[2, 1] + q[3, 1]) / 2))
            if isinstance(q, np.ndarray) else q for q in quads_or_boxes]


def _split(mids: np.ndarray, h: float) -> list[np.ndarray]:
    """Positions of text middles -> groups (index arrays), top to bottom: a new group where the step is wider than ROW_GAP."""
    order = np.argsort(mids, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(mids[order]) > ROW_GAP * h) + 1)


def _stacked(b: list[tuple], group: list[int]) -> int:
    """In how many places along a row texts stand above each other (not beside): one such place is a cell with two
    lines, two or more are two rows that were taken for one."""
    spans = []
    for n, i in enumerate(group):
        for j in group[n + 1:]:
            over = min(b[i][2], b[j][2]) - max(b[i][0], b[j][0])
            up = min(b[i][3], b[j][3]) - max(b[i][1], b[j][1])
            if over >= 0.5 * min(b[i][2] - b[i][0], b[j][2] - b[j][0]) and up <= 0.1 * min(b[i][3] - b[i][1], b[j][3] - b[j][1]):
                spans.append((max(b[i][0], b[j][0]), min(b[i][2], b[j][2])))
    count, end = 0, None
    for lo, hi in sorted(spans):
        if end is None or lo >= end:
            count, end = count + 1, hi
        else:
            end = max(end, hi)
    return count


def _bands(quads_or_boxes, its=None) -> list[list[int]]:
    """Texts grouped into rows, top to bottom. First as _bands_chain does (texts beside each other that share their
    height). A box drawn too tall can chain two or three rows into one, so a group in which texts stand above each other
    in two or more places, and which only such boxes hold together, is divided again by where the middles of its
    texts gather."""
    b = _boxes(quads_or_boxes)
    its = list(range(len(b))) if its is None else list(its)
    if not its:
        return []
    h = float(np.median([b[i][3] - b[i][1] for i in its]))
    beside = lambda i, j: min(b[i][2], b[j][2]) - max(b[i][0], b[j][0]) < 0.2 * min(b[i][2] - b[i][0], b[j][2] - b[j][0])    # noqa: E731
    share = lambda i, j: min(b[i][3], b[j][3]) - max(b[i][1], b[j][1]) >= 0.5 * min(b[i][3] - b[i][1], b[j][3] - b[j][1])   # noqa: E731
    out = []
    for group in _bands_chain(b, its):
        if len(group) < 4 or _stacked(b, group) < 2:
            out.append(group)
            continue
        # cells of several lines in two columns look the same; there the texts of ordinary height hang together
        # by themselves, here only a box drawn too tall joins the rows
        usual = [i for i in group if b[i][3] - b[i][1] <= TALL * h]
        if len(usual) == len(group) or len(_bands_chain(b, usual)) < 2:
            out.append(group)
            continue
        mids = np.array([(b[i][1] + b[i][3]) / 2 for i in group])
        parts = [[group[j] for j in g] for g in _split(mids, h)]
        k = 0
        while k + 1 < len(parts):                          # a number centred beside two lines, a box drawn too tall
            p, q = parts[k], parts[k + 1]
            if all(beside(i, j) for i in p for j in q) and any(share(i, j) for i in p for j in q):
                parts[k:k + 2] = [p + q]
            else:
                k += 1
        out += parts
    return sorted(out, key=lambda g: np.mean([(b[i][1] + b[i][3]) / 2 for i in g]))


def _columns(boxes, bands) -> list[tuple[float, float]]:
    """Column intervals from the rows with the most texts."""
    most = max(len(b) for b in bands)
    rows = [b for b in bands if len(b) >= max(2, 0.7 * most)] or bands
    width = lambda i: boxes[i][2] - boxes[i][0]                                    # noqa: E731
    under = lambda i, j: min(boxes[i][2], boxes[j][2]) - max(boxes[i][0], boxes[j][0]) >= BRIDGE * width(j)    # noqa: E731
    high = float(np.median([b[3] - b[1] for b in boxes]))
    # side by side with room between them: the pieces of one faded text stand closer than that
    apart = lambda j, k: max(boxes[j][0], boxes[k][0]) - min(boxes[j][2], boxes[k][2]) >= 0.8 * high   # noqa: E731

    def bridges(i, row) -> bool:                           # over two texts that stand side by side in another row
        low = [j for j in row if under(i, j)]
        return any(apart(j, k) for n, j in enumerate(low) for k in low[n + 1:])

    over = {i: sum(bridges(i, c) for c in rows if c is not b) for b in rows for i in b}
    alike = lambda i, j: min(boxes[i][2], boxes[j][2]) - max(boxes[i][0], boxes[j][0]) >= 0.6 * min(width(i), width(j))   # noqa: E731
    # ... in at least as many rows as hold one text there like this one (a faded amount found in two pieces is the odd one then)
    bridge = {i for i, n in over.items() if n and n >= 1 + sum(1 for j, m in over.items() if m and j != i and alike(i, j))}
    if bridge and any(len([i for i in b if i not in bridge]) >= 2 for b in rows):   # "2 3.500" found as one box, a heading over two columns
        rows = [[i for i in b if i not in bridge] for b in rows]
        rows = [b for b in rows if b]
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
    spans, start = [], None
    for x in range(n + 1):
        on = x < n and full[x]
        if on and start is None:
            start = x
        if not on and start is not None:
            spans.append((start, x))
            start = None

    def valleys(a: int, b: int) -> list[tuple[int, int]]:
        # one box drawn a little too wide must not close the gap between two columns: inside a span, a place that far
        # fewer rows cover than the places left and right of it (each held by two rows at least) is a gap all the same
        seg = cover[a:b]
        if b - a < 3:
            return [(a, b)]
        side = np.minimum(np.maximum.accumulate(seg), np.maximum.accumulate(seg[::-1])[::-1])
        ok = (seg <= VALLEY * side) & (side >= 2)
        if not ok.any():
            return [(a, b)]
        low = seg[ok].min()
        at = np.flatnonzero(ok & (seg <= low))
        runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
        run = max(runs, key=len)
        return valleys(a, a + int(run[0])) + valleys(a + int(run[-1]) + 1, b)

    out = [(lo + a / k, lo + b / k) for s in spans for a, b in valleys(*s) if b > a]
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
        full = [k for k, (v, c) in enumerate(zip(over, cols)) if v >= 0.5 * (c[1] - c[0])]
        if len(full) > 1:                                  # a text over two columns starts in the first of them
            return full[0]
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


def drawn(cells: list[dict], lines: list[dict], box, gray: np.ndarray, lean: float = 0.0) -> dict | None:
    """Which lines a table really has on the paper: {"columns": bool, "under": {row: "line" or "dots"}}, row -1 is the line
    above the first row. None when the rows cannot be told. For showing the table as it is; the cells do not change."""
    by = {x["id"]: np.asarray(x["polygon"], float).reshape(-1, 2) for x in lines}
    rows: dict[int, list] = {}
    for c in cells:
        for i in c["lines"]:
            if i in by and c.get("rowspan", 1) == 1:
                q = by[i]
                cx = q[:, 0].mean()
                h = float(np.linalg.norm(q[3] - q[0])) if len(q) == 4 else float(np.ptp(q[:, 1]))
                rows.setdefault(c["row"], []).append((q[:, 1].mean() - lean * (cx - box[0]), h))
    if not rows:
        return None
    n = max(rows) + 1
    mid = {r: float(np.median([y for y, _ in v])) for r, v in rows.items()}
    h = float(np.median([b for v in rows.values() for _, b in v]))
    x0, x1 = max(0, int(box[0])), min(gray.shape[1], int(box[2]) + 1)
    w = x1 - x0
    if w < 40 or h < 6:
        return None
    M = np.float32([[1, 0, -x0], [-lean, 1, lean * x0]])      # the page's slant taken out
    flat = cv2.warpAffine(gray, M, (w, gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    k = max(11, int(h) // 2 * 2 + 1)
    ink = (cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, k, 10) > 0).astype(np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, max(3, int(0.45 * h))), np.uint8))
    parts = np.array_split(np.arange(w), 8)                   # paper bends: each eighth of the line may lie a little higher or lower

    def between(a: float, b: float) -> str | None:
        a, b = max(0, int(a)), min(ink.shape[0], int(b))
        if b - a < 2:
            return None
        full = [cv2.dilate(ink[a:b, p[0]:p[-1] + 1], np.ones((3, 1), np.uint8)).mean(1).max() for p in parts]
        dots = [cv2.dilate(joined[a:b, p[0]:p[-1] + 1], np.ones((3, 1), np.uint8)).mean(1).max() for p in parts]
        if np.median(full) > 0.85:
            return "line"
        return "dots" if np.median(dots) > 0.85 else None
    under = {}
    got = sorted(mid)
    for r, nxt in zip([-1] + got, got + [n]):
        a = mid[r] + 0.3 * h if r >= 0 else mid[got[0]] - 1.4 * h
        b = mid[nxt] - 0.35 * h if nxt < n else mid[got[-1]] + 1.4 * h
        kind = between(a, min(b, a + 2.5 * h))
        if kind:
            under[r] = kind
    top, bottom = max(0, int(mid[got[0]] - h)), int(mid[got[-1]] + h)
    tall = cv2.morphologyEx(ink[top:bottom], cv2.MORPH_OPEN, np.ones((max(8, int(2.2 * h)), 1), np.uint8))
    columns = bool(len(got) > 1 and np.count_nonzero(cv2.dilate(tall, np.ones((1, 5), np.uint8)).mean(0) > 0.6) >= 3)
    return {"columns": columns, "under": under}
