"""Page structure from layout regions (v0.3 beta). numpy only, no torch.

The layout detector (nary.layoutdet) finds regions (title, paragraph, table, form_key, ...); the page
reader finds and reads the text lines. This module puts the two together:

    regions = clean(regions)                 # merge boxes that are the same region found twice
    regions = grow_tables(lines, regions)    # a table box that caught only part of the table
    regions, lines = attach(lines, regions)  # each line to the region it sits in, regions in reading order
    mark_lists(lines, regions)               # a "paragraph" that starts with a list marker is a list item
    markdown(lines, regions)                 # headings, lists, table rows, form fields

Nothing is dropped: a line outside every region keeps its place in the reading order as a plain
paragraph, and a picture or stamp region with text in it is written out as text.

Reading order comes from the lines (nary.detect.order): a region goes where its first line is; a
region without lines (picture, stamp, signature) goes after the nearest line above it in its column.
Table regions become cells with nary.tables: the page reader finds them once, with the page's drawn
lines, and keeps them as the region's `cells`; without those the text positions alone are used. A
table with merged cells is written as HTML, since a Markdown table cannot show them (docs/LAYOUT.md).
"""
from __future__ import annotations

import html
import re

import numpy as np

from .forms import pairs as form_pairs
from .tables import cells as find_cells

MERGE_OVERLAP = 0.7     # same-label boxes overlapping this much of the smaller one are one region
LINE_COVER = 0.5        # a line belongs to the region covering at least this much of its box
NO_TEXT = ("picture", "figure", "stamp", "signature", "ornament")
OUTSIDE_MARGIN = 2.0    # line heights: short lines further than this outside the document are background (photos)
SURE = 0.55             # a region with this score is part of the document wherever it is
BACKGROUND_CHARS = 12   # ... "short": at most this many characters (keyboard keys, labels on a desk); longer lines stay
FILLER = re.compile(r"^[\s.\u2026\u00b7_\-=~*]+$")    # dotted or dashed separator lines read as text
SPECKS = re.compile(r"([0-9\u17e0-\u17e9])\s*(?:\u2026|\.{2,})$")   # a number, then specks read as dots
BULLET = re.compile(r"^[-\u2013\u2022\u25cf\u25aa\u25e6\u00b7*]\s*")  # a list item's own bullet (we write "- ")
# The start of a list item: a bullet, a circled number, or a short number, roman number or letter and
# then . ) - or ៖ ("១.", "(2)", "IV-", "ក."). Not a decimal or a date (១.៥, 12-10-2026), an abbreviation
# (គ.ជ.ប, U.S.) or a word with a hyphen (e-mail, X-ray).
_KH, _NUM, _END = "\u1780-\u17a2", "0-9\u17e0-\u17e9", "[.)\\-\u2013\u17d6]"
LIST_START = re.compile(
    r"^\s*(?:"
    "[\u2022\u25cf\u25cb\u25a0\u25a1\u25aa\u25ab\u25c6\u25c7\u2605\u2713\u27a2\u2460-\u2473]"
    rf"|[-\u2013*]\s*(?![{_NUM}\s.\u2026*-])(?=.)"
    rf"|\(?[{_NUM}]{{1,2}}\s*{_END}(?!\s*[{_NUM}])"
    rf"|\(?[{_KH}]\s*{_END}(?!\s*[{_KH}]\s*\.)"
    rf"|\(?(?:[IVX]{{1,4}}|[A-Za-z])\s*{_END}(?![A-Za-z0-9])"
    r")")
VALUE_START = re.compile(r"^\s*[:\uff1a]\s*")          # "Store  : IFL" read as two lines
LEADERS = re.compile(r"^\s*(?:\u2026|\.{3,})[\s.\u2026]*|[\s.\u2026]*(?:\u2026|\.{3,})\s*$")   # dots left and right of an answer
OVER_TEXT = ("stamp", "signature", "ornament")
IMAGES = ("picture", "figure")                        # regions that can be saved as image files
PLACEHOLDER = {"picture": "*[picture]*", "figure": "*[figure]*", "stamp": "*[stamp]*", "signature": "*[signature]*"}


def line_box(line: dict) -> tuple[float, float, float, float]:
    p = np.asarray(line["polygon"], np.float32).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def clean(regions: list[dict], overlap: float = MERGE_OVERLAP) -> list[dict]:
    """Merge regions of the same label whose boxes overlap by `overlap` or more of the smaller box
    (one region found twice, or a box inside a bigger one): the union box, the higher score."""
    out = [dict(r, box=[float(v) for v in r["box"]]) for r in regions]
    changed = True
    while changed:
        changed = False
        out.sort(key=lambda r: -_area(r["box"]))
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if a["label"] != b["label"]:
                    continue
                small = min(_area(a["box"]), _area(b["box"]))
                if small > 0 and _inter(a["box"], b["box"]) >= overlap * small:
                    a["box"] = [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                                max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]
                    a["score"] = max(a.get("score", 0.0), b.get("score", 0.0))
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def _owner(lb, regions: list[dict], cover: float = LINE_COVER, skip: dict | None = None):
    best, best_key = None, None
    la = _area(lb)
    for r in regions:
        if r is skip or la <= 0:
            continue
        c = _inter(lb, r["box"]) / la
        if c >= cover and (best_key is None or (c, -_area(r["box"])) > best_key):
            best, best_key = r, (c, -_area(r["box"]))
    return best


def grow_tables(lines: list[dict], regions: list[dict], near: float = 1.0) -> list[dict]:
    """Widen each table box to the lines in its rows, then down and up to rows within `near` line
    heights (and rows sticking out of its bottom or top edge), so a table found only around one column (a receipt's prices) holds the whole table.
    Lines taken in are those outside every region or in a one-line paragraph / list item (an
    item's extra lines; a whole paragraph under a table stays out); dotted separator lines stop the growth."""
    if not lines:
        return regions
    regions = [dict(r, box=[float(v) for v in r["box"]]) for r in regions]
    h = float(np.median([line_box(x)[3] - line_box(x)[1] for x in lines]))
    boxes = {x["id"]: line_box(x) for x in lines}
    removed: set[int] = set()
    for t in [r for r in regions if r["label"] == "table"]:
        taken = {x["id"] for x in lines if _inter(boxes[x["id"]], t["box"]) >= LINE_COVER * max(_area(boxes[x["id"]]), 1e-6)}
        changed = True
        while changed:
            changed = False
            for ln in lines:
                if ln["id"] in taken or FILLER.match(ln.get("text") or ""):
                    continue
                lb = boxes[ln["id"]]
                owner = _owner(lb, [r for k, r in enumerate(regions) if k not in removed], skip=t)
                if owner is not None:
                    n = sum(1 for x in lines if _owner(boxes[x["id"]], [owner]) is owner)
                    if owner["label"] not in ("paragraph", "list_item") or n > 1:
                        continue
                x0, y0, x1, y1 = t["box"]
                cy = (lb[1] + lb[3]) / 2
                width = max(x1 - x0, h)
                same_rows = y0 <= cy <= y1 and (lb[0] - x1 <= 0.5 * width and x0 - lb[2] <= 0.5 * width)
                # under or over the box within `near` line heights, or sticking out of its bottom or top edge
                below = lb[3] > y1 and lb[1] - y1 <= near * h and lb[1] >= y0
                # upward only into lines of no region (a title or caption above a table stays out),
                # or lines mostly inside the top edge
                above = lb[1] < y0 and lb[3] <= y1 and ((owner is None and y0 - lb[3] <= near * h) or cy >= y0 - 0.25 * h)
                if same_rows or ((below or above) and min(lb[2], x1) > max(lb[0], x0)):
                    t["box"] = [min(x0, lb[0]), min(y0, lb[1]), max(x1, lb[2]), max(y1, lb[3])]
                    taken.add(ln["id"])
                    if owner is not None:
                        removed.add(next(k for k, r in enumerate(regions) if r is owner))
                    changed = True
    return [r for k, r in enumerate(regions) if k not in removed]


def _place(box, ordered: list[dict]) -> float:
    """Where a region without lines goes in the reading order: after the nearest line above it in its
    own column, else before the nearest one below it there, else before the first line below its top."""
    x0, y0, x1, y1 = box
    mid = (y0 + y1) / 2
    above, under = [], []
    for x in ordered:
        b = line_box(x)
        if min(b[2], x1) - max(b[0], x0) < 0.3 * min(b[2] - b[0], x1 - x0):
            continue
        m = (b[1] + b[3]) / 2
        if m < y0 + 0.25 * (y1 - y0):
            above.append((y0 - m, x["order"]))
        elif m > mid:
            under.append((m - y1, x["order"]))
    if above:
        return min(above)[1] + 0.5
    if under:
        return min(under)[1] - 0.5
    below = [x["order"] for x in ordered if line_box(x)[1] >= y0]
    return (min(below) if below else len(ordered)) - 0.5


def attach(lines: list[dict], regions: list[dict], cover: float = LINE_COVER) -> tuple[list[dict], list[dict]]:
    """Each line gets `region` (a region id or None); each region gets `id`, `order` and `lines`
    (line ids in reading order). Returns (regions in reading order, lines)."""
    regs = [dict(r) for r in regions]
    lines = [dict(ln) for ln in lines]
    boxes = [r["box"] for r in regs]
    members: list[list[dict]] = [[] for _ in regs]
    for ln in lines:
        lb = line_box(ln)
        la = _area(lb)
        best, best_key = None, None
        for k, rb in enumerate(boxes):
            c = _inter(lb, rb) / la if la > 0 else 0.0
            if c >= cover:
                # a stamp or signature lies over text: the text belongs to what is under it; then the region
                # that covers most of the line, then the smaller one
                key = (regs[k]["label"] not in OVER_TEXT, c, -_area(rb))
                if best_key is None or key > best_key:
                    best, best_key = k, key
        ln["region"] = best
        if best is not None:
            members[best].append(ln)
    ordered = sorted(lines, key=lambda x: x["order"])
    keys = []
    for k, r in enumerate(regs):
        if members[k]:
            keys.append(min(x["order"] for x in members[k]))
        else:
            keys.append(_place(r["box"], ordered))
    order = sorted(range(len(regs)), key=lambda k: (keys[k], regs[k]["box"][1], regs[k]["box"][0]))
    new_id = {old: new for new, old in enumerate(order)}
    out = []
    for new, old in enumerate(order):
        r = regs[old]
        out.append({"id": new, "label": r["label"], "score": r.get("score"),
                    "box": [round(float(v), 1) for v in r["box"]], "order": new,
                    "lines": [x["id"] for x in sorted(members[old], key=lambda x: x["order"])]})
    for ln in lines:
        if ln["region"] is not None:
            ln["region"] = new_id[ln["region"]]
    return out, lines


def fit_tables(lines: list[dict], regions: list[dict], grid=lambda r: False) -> None:
    """Receipts: the layout's table often starts at the customer and date above the heading row, and stops among the
    totals. The lines above the heading row go back to the page when they are names and values, and a field name or answer
    that stands in a row of the table, or right under it in the same columns, becomes part of it. Only such tables are touched: not one that starts with its
    heading row, has numbered rows, or a drawn grid (`grid`). Changes both lists."""
    from .extract import _COLS, _KEYS, SEP, find_date, match
    info = {ln["id"]: ln for ln in lines}
    names = {**_KEYS["receipt"], **_KEYS["invoice"]}
    emptied: set[int] = set()
    lean = [(p[1][1] - p[0][1]) / (p[1][0] - p[0][0]) for ln in lines if len(p := ln["polygon"]) == 4 and p[1][0] - p[0][0] > 4 * abs(p[3][1] - p[0][1]) > 0]
    lean = float(np.median(lean)) if len(lean) > 3 else 0.0                     # a page held askew
    for r in regions:
        if r["label"] != "table" or len(r["lines"]) < 4:
            continue
        box = {i: line_box(ln) for i, ln in info.items()}
        mid = {i: (b[1] + b[3]) / 2 - lean * (b[0] + b[2]) / 2 for i, b in box.items()}
        rows: list[list[int]] = []
        for i in sorted(r["lines"], key=mid.get):
            if rows and abs(mid[i] - np.mean([mid[j] for j in rows[-1]])) < 0.5 * (box[i][3] - box[i][1]):
                rows[-1].append(i)
            else:
                rows.append([i])
        heads = [k for k, row in enumerate(rows[:6]) if len({m[0] for i in row for w in [info[i]["text"], *info[i]["text"].split()] if (m := match(w, _COLS, 0.85))}) >= 2]
        above = [i for row in rows[:heads[0]] for i in row] if heads else []
        told = lambda t: bool(re.search(SEP + "|\u17c8\\s", t) or find_date(t) or match(t, names, 0.9))               # noqa: E731
        numbered = heads and any((match(info[i]["text"], _COLS, 0.85) or ("",))[0] == "no" for i in rows[heads[0]])
        if not above or numbered or not all(any(told(info[i]["text"]) for i in row) for row in rows[:heads[0]]) or grid(r):
            continue
        for i in above:
            info[i]["region"] = None
        r["lines"] = [i for i in r["lines"] if i not in above]
        r["box"] = [r["box"][0], round(max(box[i][3] for i in above) * 0.5 + min(box[i][1] for i in rows[heads[0]]) * 0.5, 1), *r["box"][2:]]
        x0, _, x1, _ = r["box"]
        own = set(r["lines"])
        last = max(own, key=mid.get)
        loose = [i for i, ln in info.items() if i not in own and i not in above and ln.get("region") is not None and mid[i] > min(mid[j] for j in own) - 2
                 and regions[ln["region"]]["label"] in ("form_key", "form_value") and x0 <= (box[i][0] + box[i][2]) / 2 <= x1]
        for i in sorted(loose, key=mid.get):
            h = box[i][3] - box[i][1]
            if mid[i] <= mid[last] + 0.5 * h or mid[i] - mid[last] < 2.0 * h:          # in a row, or the next row down
                old = regions[info[i]["region"]]
                old["lines"] = [j for j in old["lines"] if j != i]
                if not old["lines"]:
                    emptied.add(old["id"])
                info[i]["region"] = r["id"]
                own.add(i)
                last = max(last, i, key=mid.get)
        r["lines"] = sorted(own, key=lambda i: info[i]["order"])
        r["box"][3] = round(max(r["box"][3], *(box[i][3] for i in own)), 1)
        r["slip"] = {"head": rows[heads[0]], "lean": lean}                          # its columns follow the heading row: slip_cells
    keep = [r for r in regions if r["lines"] or r["id"] not in emptied]
    new = {r["id"]: k for k, r in enumerate(keep)}
    for k, r in enumerate(keep):
        r["id"] = r["order"] = k
    for ln in lines:
        if ln.get("region") is not None:
            ln["region"] = new[ln["region"]]
    regions[:] = keep


def slip_cells(lines: list[dict], head: list[int], lean: float = 0.0) -> list[dict]:
    """Cells of a receipt's goods and totals: the words of the heading row (ids in `head`) give the columns, and a total is
    its name across them with the amount in the last one."""
    from .extract import _KEYS, MONEY, match
    info = {ln["id"]: ln for ln in lines if (ln.get("text") or "").strip()}
    box = {i: line_box(ln) for i, ln in info.items()}
    mid = {i: (b[1] + b[3]) / 2 - lean * (b[0] + b[2]) / 2 for i, b in box.items()}
    words: list[tuple[float, float, int]] = []                # x0, x1, line id
    for i in sorted((i for i in head if i in info), key=lambda i: box[i][0]):
        t, (a, _, b, _) = info[i]["text"].strip(), box[i]
        at = 0
        for w in t.split():
            at = t.index(w, at)
            words.append((a + (b - a) * at / len(t), a + (b - a) * (at + len(w)) / len(t), i))
            at += len(w)
    cuts = [(p[1] + q[0]) / 2 for p, q in zip(words, words[1:])]
    col = lambda i: sum((box[i][0] + box[i][2]) / 2 > c for c in cuts)               # noqa: E731
    sums = {f: v for t in ("receipt", "invoice") for f, v in _KEYS[t].items() if f in MONEY}
    out: list[dict] = []

    def put(row, c, span, ids):
        out.append({"row": row, "col": c, "rowspan": 1, "colspan": span, "lines": ids})
        if c + span == len(words) or c == 0 and span > 1 or c and re.search(r"[\d០-៩]", info[ids[0]]["text"]):
            out[-1]["align"] = "right"                        # amounts and the names of totals

    for i in dict.fromkeys(w[2] for w in words):
        at = [k for k, w in enumerate(words) if w[2] == i]
        put(0, at[0], len(at), [i])
    rows: list[list[int]] = []
    for i in sorted((i for i in info if i not in head), key=mid.get):
        if rows and abs(mid[i] - np.mean([mid[j] for j in rows[-1]])) < 0.5 * (box[i][3] - box[i][1]):
            rows[-1].append(i)
        else:
            rows.append([i])
    n, totals = len(words), False
    for k, row in enumerate(rows, 1):
        row.sort(key=lambda i: box[i][0])
        totals = totals or any(match(info[i]["text"], sums, 0.9) for i in row)
        if totals and len(row) > 1 and col(row[-1]) == n - 1 and n > 1:
            name = [i for i in row[:-1] if col(i) == 0 and n > 2] if len(row) > 2 else []
            rest = [i for i in row[:-1] if i not in name]
            if name:
                put(k, 0, 1, name)
            if rest:
                put(k, 1 if name else 0, n - 2 if name else n - 1, rest)
            put(k, n - 1, 1, [row[-1]])
            continue
        for c in range(n):
            ids = [i for i in row if col(i) == c]
            if ids:
                put(k, c, 1, ids)
    return out


def part_footer(lines: list[dict], regions: list[dict]) -> list[dict]:
    """A table box that runs into the footer under it: the line both hold goes to the footer."""
    regions = [dict(r, box=list(r["box"])) for r in regions]
    for f in (r for r in regions if r["label"] == "footer"):
        for t in (r for r in regions if r["label"] == "table"):
            if not t["box"][1] < f["box"][1] < t["box"][3] < f["box"][3]:
                continue
            both = [b for b in map(line_box, lines) if min(b[3], f["box"][3]) - max(b[1], f["box"][1]) >= 0.4 * (b[3] - b[1]) and
                    min(b[2], f["box"][2]) - max(b[0], f["box"][0]) >= 0.6 * (b[2] - b[0]) and t["box"][1] < (b[1] + b[3]) / 2 < t["box"][3]]
            row = [b for b in map(line_box, lines) for c in both if min(b[3], c[3]) - max(b[1], c[1]) > 0.5 * (c[3] - c[1])]
            if len(both) == len(row) == 1:               # alone in its row: a row of cells stays in the table
                f["box"][1] = both[0][1]
                rows = [b[3] for b in map(line_box, lines) if t["box"][1] < (b[1] + b[3]) / 2 < (both[0][1] + both[0][3]) / 2 and b != both[0]]
                t["box"][3] = max([f["box"][1], *rows])
    return regions


def mark_lists(lines: list[dict], regions: list[dict]) -> None:
    """A paragraph whose text starts with a list marker (LIST_START) becomes a list item: the layout
    detector takes a long numbered item for a paragraph, the text says what it is. Only paragraphs: a
    numbered heading stays a heading. Changes the regions of attach() in place."""
    by_id = {x["id"]: x for x in lines}
    for r in regions:
        if r["label"] == "paragraph" and r["lines"]:
            first = by_id.get(r["lines"][0])
            if first and LIST_START.match(first.get("text") or ""):
                r["label"] = "list_item"


def link_captions(lines: list[dict], regions: list[dict], near: float = 3.0) -> None:
    """Join each caption to the table, picture or figure just above or below it (at most `near` line
    heights away, over at least half of the narrower box): `caption_of` on the caption, `caption` on
    the other region, both region ids. Changes the regions in place."""
    if not lines:
        return
    h = float(np.median([line_box(x)[3] - line_box(x)[1] for x in lines]))
    pairs = []
    for c in regions:
        if c["label"] != "caption":
            continue
        a = c["box"]
        for r in regions:
            if r["label"] not in ("table", *IMAGES):
                continue
            b = r["box"]
            across = min(a[2], b[2]) - max(a[0], b[0])
            gap = max(b[1] - a[3], a[1] - b[3], 0.0)
            if across >= 0.5 * min(a[2] - a[0], b[2] - b[0]) and gap <= near * h:
                pairs.append((gap, c["id"], r["id"]))
    by_id = {r["id"]: r for r in regions}
    for _, c, r in sorted(pairs):
        if "caption_of" not in by_id[c] and "caption" not in by_id[r]:
            by_id[c]["caption_of"], by_id[r]["caption"] = r, c


def _foreground(lines: list[dict], regions: list[dict], margin: float = OUTSIDE_MARGIN) -> set:
    """Ids of the lines to keep: all but short ones outside the area the document's regions cover,
    widened by `margin` line heights. In a photo of a document on a desk or keyboard, short text
    found around it (keys, labels) is background. Long lines are kept wherever they are, so a
    paragraph the layout detector missed is not lost."""
    if not regions or not lines:
        return {x["id"] for x in lines}
    h = float(np.median([line_box(x)[3] - line_box(x)[1] for x in lines]))
    main = set(main_cluster(regions, margin * h))
    boxes = [r["box"] for r in regions if r["id"] in main]
    x0 = min(b[0] for b in boxes) - margin * h
    y0 = min(b[1] for b in boxes) - margin * h
    x1 = max(b[2] for b in boxes) + margin * h
    y1 = max(b[3] for b in boxes) + margin * h
    keep = set()
    for ln in lines:
        if ln.get("background") is not None:        # the page reader looked at what is around it (page.around_dark)
            keep |= set() if ln["background"] else {ln["id"]}
            continue
        b = line_box(ln)
        inside = b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1
        if ln.get("region") in main or inside or len((ln.get("text") or "").strip()) > BACKGROUND_CHARS:
            keep.add(ln["id"])
    return keep


def main_cluster(regions: list[dict], gap: float) -> list[int]:
    """Ids of the regions that are the document: the biggest group (by area) whose boxes, widened by `gap`,
    touch each other, and every other group that looks like a part of it (a letterhead or a form far above a
    table): two regions or more, or one the layout detector is sure of (SURE). A lone doubtful box out on the
    desk or keyboard is left out."""
    n = len(regions)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [(r["box"][0] - gap, r["box"][1] - gap, r["box"][2] + gap, r["box"][3] + gap) for r in regions]
    for i in range(n):
        for j in range(i + 1, n):
            if _inter(grown[i], grown[j]) > 0:
                parent[find(i)] = find(j)
    area: dict[int, float] = {}
    for i, r in enumerate(regions):
        area[find(i)] = area.get(find(i), 0.0) + _area(r["box"])
    best = max(area, key=area.get)
    groups: dict[int, list[float]] = {}
    for i, r in enumerate(regions):
        groups.setdefault(find(i), []).append(1.0 if r.get("score") is None else float(r["score"]))
    keep = {g for g, s in groups.items() if g == best or max(s) >= SURE or (len(s) > 1 and sum(s) / len(s) >= 0.7 * SURE)}
    return [regions[i]["id"] for i in range(n) if find(i) in keep]


def main_ids(lines: list[dict], regions: list[dict]) -> set:
    """Ids of the regions in the document's main cluster (main_cluster, gap OUTSIDE_MARGIN line heights)."""
    if not regions or not lines:
        return {r["id"] for r in regions}
    h = float(np.median([line_box(x)[3] - line_box(x)[1] for x in lines]))
    return set(main_cluster(regions, OUTSIDE_MARGIN * h))


def fields(lines: list[dict]) -> dict:
    """"Key : value" read as two lines, value starting with ':': {value line id: key line id}. The key
    is the nearest line on the value's left that shares at least half its height."""
    out = {}
    for v in lines:
        if not VALUE_START.match(v.get("text") or "") or len(VALUE_START.sub("", v["text"])) == 0:
            continue
        vx0, vy0, _, vy1 = line_box(v)
        best, gap = None, None
        for k in lines:
            if k is v or not k.get("text") or VALUE_START.match(k["text"]) or k["id"] in out.values():
                continue
            kx0, ky0, kx1, ky1 = line_box(k)
            if kx1 > vx0 + 0.5 * (vy1 - vy0):
                continue
            if min(ky1, vy1) - max(ky0, vy0) < 0.5 * min(ky1 - ky0, vy1 - vy0):
                continue
            g = vx0 - kx1
            if gap is None or g < gap:
                best, gap = k, g
        if best is not None:
            out[v["id"]] = best["id"]
    return out


def rows(lines: list[dict]) -> list[list[dict]]:
    """Lines grouped into rows (vertical overlap of at least half the smaller height), top to bottom,
    each row left to right."""
    out: list[list[dict]] = []
    for ln in sorted(lines, key=lambda x: (line_box(x)[1] + line_box(x)[3]) / 2):
        y0, y1 = line_box(ln)[1], line_box(ln)[3]
        if out:
            r0 = min(line_box(x)[1] for x in out[-1])
            r1 = max(line_box(x)[3] for x in out[-1])
            if min(y1, r1) - max(y0, r0) >= 0.5 * min(y1 - y0, r1 - r0):
                out[-1].append(ln)
                continue
        out.append([ln])
    return [sorted(r, key=lambda x: line_box(x)[0]) for r in out]


def table_grid(lines: list[dict], cells: list[dict] | None = None) -> list[list[dict]]:
    """A table as rows of cells, every row equally long: {text, confidence, lines}, and `align` / `valign`
    when the text is not at the left / in the middle; a "\\n" in the text is a meant new line. A merged cell has
    `rowspan` / `colspan`; the places it covers follow as empty cells with `covered`. `cells` is what
    the page reader found (nary.tables); lines that are not in it, or no longer there, are left out."""
    by_id = {x["id"]: x for x in lines if x.get("text")}
    if cells is None or not any(i in by_id for c in cells for i in c["lines"]):
        cells = find_cells(list(by_id.values()))
    if not cells:
        return []
    n, m = max(c["row"] + c["rowspan"] for c in cells), max(c["col"] + c["colspan"] for c in cells)
    grid = [[{"text": "", "confidence": None, "lines": []} for _ in range(m)] for _ in range(n)]
    for c in cells:
        its = [by_id[i] for i in c["lines"] if i in by_id]
        spot = grid[c["row"]][c["col"]]
        breaks = set(c.get("breaks") or [])
        text = "".join(x["text"].strip() + ("" if x is its[-1] else "\n" if x["id"] in breaks else " ") for x in its)
        text = SPECKS.sub(r"\1", text)
        spot.update(text=text, lines=[x["id"] for x in its],
                    confidence=min((x["confidence"] for x in its if x.get("confidence") is not None), default=None))
        spot.update({k: c[k] for k in ("align", "valign") if c.get(k)})
        if c["rowspan"] > 1:
            spot["rowspan"] = c["rowspan"]
        if c["colspan"] > 1:
            spot["colspan"] = c["colspan"]
        for i in range(c["row"], c["row"] + c["rowspan"]):
            for j in range(c["col"], c["col"] + c["colspan"]):
                if (i, j) != (c["row"], c["col"]):
                    grid[i][j]["covered"] = True
    return grid


def table_cells(lines: list[dict], cells: list[dict] | None = None) -> list[list[str]]:
    """table_grid as text; the lines of one cell are joined with a space."""
    return [[c["text"] for c in r] for r in table_grid(lines, cells)]


def _table(grid: list[list[dict]]) -> str:
    """A Markdown table, or HTML when cells are merged."""
    if not any("rowspan" in c or "colspan" in c for r in grid for c in r):
        return _table_md([[c["text"].replace("\n", "<br>") for c in r] for r in grid], _aligns(grid))
    out = ["<table>"]
    for k, r in enumerate(grid):
        tag = "th" if k == 0 else "td"
        # headings are centred and data is at the left unless said otherwise
        row = "".join(f"<{tag}" + "".join(f' {s}="{c[s]}"' for s in ("rowspan", "colspan") if s in c) +
                      (f' align="{c.get("align", "left")}"' if c["text"] and c.get("align", "left") != ("center" if k == 0 else "left") else "") +
                      (f' valign="{c["valign"]}"' if "valign" in c else "") +
                      f">{html.escape(c['text'], quote=False).replace(chr(10), '<br>')}</{tag}>" for c in r if not c.get("covered"))
        out.append(f"<tr>{row}</tr>")
    return "\n".join(out + ["</table>"])


def _aligns(grid: list[list[dict]]) -> list[str]:
    """How each column's data (not its heading) is aligned, by most of its cells."""
    out = []
    for k in range(len(grid[0]) if grid else 0):
        v = [r[k].get("align", "left") for r in grid[1:] if r[k]["text"]]
        out.append(max(sorted(set(v)), key=v.count) if v else "left")
    return out


def _table_md(grid: list[list[str]], aligns: list[str] | None = None) -> str:
    if len(grid) < 2 or len(grid[0]) < 2:
        return "\n".join(" ".join(c for c in r if c) for r in grid)
    esc = [[c.replace("|", "\\|") for c in r] for r in grid]
    head = "| " + " | ".join(esc[0]) + " |"
    mark = {"center": ":---:", "right": "---:"}
    sep = "|" + "|".join(mark.get(a, "---") for a in aligns or [""] * len(esc[0])) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(r) + " |" for r in esc[1:]])


def _texts(lines: list[dict]) -> list[str]:
    return [x["text"] for x in lines if x.get("text")]


def units(lines: list[dict], regions: list[dict]) -> list[tuple[str, list[dict], int | None]]:
    """(label, lines, region id) in reading order: the regions, plus runs of lines outside every
    region (label "paragraph", region None, split where Page.blocks would split them)."""
    by_id = {x["id"]: x for x in lines}
    items: list[tuple[float | None, str, list[dict], int | None]] = []
    for r in regions:
        members = [by_id[i] for i in r["lines"] if i in by_id]
        key = min((x["order"] for x in members), default=None)
        items.append((key, r["label"], members, r["id"]))
    # regions without lines keep their place between the regions with lines around them
    filled: list[tuple[float, str, list[dict], int | None]] = []
    last = -1.0
    for key, label, members, rid in items:
        if key is None:
            key = last + 1e-3
        filled.append((key, label, members, rid))
        last = key
    loose = sorted((x for x in lines if x.get("region") is None), key=lambda x: x["order"])
    run: list[dict] = []
    for ln in loose:
        if run and _new_block(run[-1], ln):
            filled.append((run[0]["order"], "paragraph", run, None))
            run = []
        run.append(ln)
    if run:
        filled.append((run[0]["order"], "paragraph", run, None))
    filled.sort(key=lambda t: t[0])
    return [(label, members, rid) for _, label, members, rid in filled]


def _new_block(prev: dict, ln: dict) -> bool:
    px0, py0, px1, py1 = line_box(prev)
    x0, y0, x1, y1 = line_box(ln)
    h = max(1.0, min(py1 - py0, y1 - y0))
    return ln["order"] != prev["order"] + 1 or y0 - py1 > 0.8 * h or y0 < py0 - 0.5 * h or x0 > px1 + h or x1 < px0 - h


def _ln(x: dict, text: str | None = None) -> dict:
    return {"id": x["id"], "text": x["text"] if text is None else text, "confidence": x.get("confidence")}


def blocks(lines: list[dict], regions: list[dict]) -> list[dict]:
    """The page as blocks in reading order, the one source for markdown() and the viewer's Document
    view. Each block: kind (title, heading, list_item, table, fields, caption, footnote, placeholder,
    or the region label for plain text), region (id or None), lines [{id, text, confidence}];
    tables add `grid` (table_grid); a picture or figure saved as a file is an `image` block with the
    file's path in `image` and the text inside it in `lines`; fields add `pairs`
    ({key, value, key_confidence, value_confidence, key_line, value_line, colon})."""
    out: list[dict] = []
    lines = [x for x in lines if not FILLER.match(x.get("text") or "")]
    pairs = fields(lines)                           # value line id -> key line id
    keep = _foreground(lines, regions)
    keep |= {v for v, k in pairs.items() if k in keep}
    pairs = {v: k for v, k in pairs.items() if k in keep}
    lines = [x for x in lines if x["id"] in keep]
    value_of = {k: v for v, k in pairs.items()}    # key line id -> value line id
    by_id = {x["id"]: x for x in lines}
    main = main_ids(lines, regions)
    regions = [r for r in regions if (not r["lines"] and r["id"] in main or any(i in keep for i in r["lines"]))
               and not (r.get("background") and r["label"] in IMAGES)]
    lines = [x for x in lines if x.get("region") is None or any(x["region"] == r["id"] for r in regions)]
    info = {r["id"]: r for r in regions}
    us = units(lines, regions)
    us = [(label, [x for x in members if x["id"] not in pairs], rid) for label, members, rid in us]
    us = [(label, members, rid) for label, members, rid in us if members or label in PLACEHOLDER or rid is not None and info[rid].get("latex")]

    def pair(k: dict, v: dict | None, colon: bool) -> dict:
        vt = (VALUE_START.sub("", v["text"]) if colon else v["text"]) if v else ""
        return {"key": k["text"].strip(), "value": vt.strip() if colon else vt, "key_confidence": k.get("confidence"),
                "value_confidence": v.get("confidence") if v else None, "key_line": k["id"],
                "value_line": v["id"] if v else None, "colon": colon}

    # field names and answers found by the layout detector, joined by their place on the page
    text_of = {rid: members for _, members, rid in us if rid is not None}
    answers = {key: [v for v in vals if v in text_of] for key, vals in form_pairs(regions).items() if key in text_of}
    used = {v for vals in answers.values() for v in vals}
    us = [u for u in us if u[2] is None or u[2] not in used]

    k = 0
    while k < len(us):
        label, members, rid = us[k]
        if members and label not in IMAGES and all(x["id"] in value_of for x in members):     # "Key : value" lines
            out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members],
                        "pairs": [pair(x, by_id[value_of[x["id"]]], True) for x in members]})
            k += 1
            continue
        members = [x if x["id"] not in value_of else
                   dict(x, text=f"{x['text'].strip()}: {VALUE_START.sub('', by_id[value_of[x['id']]]['text'])}")
                   for x in members]
        members = [x for x in members if x.get("text")]
        if rid is not None and info[rid].get("image"):
            out.append({"kind": "image", "label": label, "region": rid, "image": info[rid]["image"],
                        "lines": [_ln(x) for x in members if any(c.isalnum() for c in x["text"])]})
            k += 1
            continue
        if label == "formula" and rid is not None and info[rid].get("latex"):      # read by the formula reader
            out.append({"kind": "formula", "region": rid, "lines": [_ln(x) for x in members], "latex": info[rid]["latex"]})
            k += 1
            continue
        if not members:
            if label in PLACEHOLDER:
                out.append({"kind": "placeholder", "label": label, "region": rid, "lines": []})
            k += 1
            continue
        if label == "table":
            grid = table_grid(members, info[rid].get("cells") if rid is not None else None)
            out.append({"kind": "table", "region": rid, "lines": [_ln(x) for x in members], "grid": grid})
        elif label == "form_key":
            v = [x for r in answers.get(rid, []) for x in text_of[r]]
            if v:
                out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members + v],
                            "pairs": [dict(pair({"text": LEADERS.sub("", " ".join(x["text"] for x in members)), "id": members[0]["id"],
                                                 "confidence": min((x.get("confidence") or 1) for x in members)},
                                                {"text": LEADERS.sub("", " ".join(x["text"] for x in v)), "id": v[0]["id"],
                                                 "confidence": min((x.get("confidence") or 1) for x in v)}, False),
                                           value_lines=[x["id"] for x in v], key_lines=[x["id"] for x in members])]})
                k += 1
                continue
            out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members],
                        "pairs": [dict(pair({"text": LEADERS.sub("", " ".join(x["text"] for x in members)), "id": members[0]["id"],
                                             "confidence": members[0].get("confidence")}, None, False),
                                        value_lines=[], key_lines=[x["id"] for x in members])]})
        elif label in ("title", "heading", "list_item", "caption", "footnote"):
            out.append({"kind": label, "region": rid, "lines": [_ln(x) for x in members]})
        else:                                       # paragraph, header, footer, form_value, formula, text in pictures
            out.append({"kind": label if label in ("header", "footer", "formula") else "paragraph",
                        "label": label, "region": rid, "lines": [_ln(x) for x in members]})
        k += 1
    return out


def markdown_of(bs: list[dict]) -> str:
    """Markdown for blocks(): title `#`, heading `##`, list items `-`, tables as Markdown tables,
    formulas `$$ latex $$`, form fields `**key** value` ("Key : value" lines as `**Key:** value`), captions and footnotes
    in italics, pictures as placeholders."""
    out: list[str] = []
    for b in bs:
        one = " ".join(x["text"] for x in b["lines"])
        kind = b["kind"]
        if kind == "placeholder":
            out.append(PLACEHOLDER[b["label"]])
        elif kind == "image":                               # the file, then the text read inside it
            out.append(f"![{b['label']}]({b['image']})" + "".join("\n\n" * (not i) + "\n" * bool(i) + f"> {x['text']}"
                                                                 for i, x in enumerate(b["lines"])))
        elif kind == "title":
            out.append(f"# {one}")
        elif kind == "heading":
            out.append(f"## {one}")
        elif kind == "list_item":
            out.append(f"- {BULLET.sub('', one)}")
        elif kind == "table":
            out.append(_table(b["grid"]))
        elif kind == "fields":
            out.append("\n".join((f"**{p['key']}:** {p['value']}" if p["colon"] else
                                   (f"**{p['key']}** {p['value']}" if p["value"] else f"**{p['key']}**"))
                                  for p in b["pairs"]))
        elif kind in ("caption", "footnote"):
            out.append(f"*{one}*")
        elif kind == "formula" and b.get("latex"):
            out.append(f"$$\n{b['latex']}\n$$")
        else:
            out.append("\n".join(x["text"] for x in b["lines"]))
    return "\n\n".join(out)


def markdown(lines: list[dict], regions: list[dict]) -> str:
    """Markdown in reading order (blocks() then markdown_of())."""
    return markdown_of(blocks(lines, regions))
