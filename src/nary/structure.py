"""Page structure from layout regions (v0.3 beta). numpy only, no torch.

The layout detector (nary.layoutdet) finds regions (title, paragraph, table, form_key, ...); the page
reader finds and reads the text lines. This module puts the two together:

    regions = clean(regions)                 # merge boxes that are the same region found twice
    regions = grow_tables(lines, regions)    # a table box that caught only part of the table
    regions, lines = attach(lines, regions)  # each line to the region it sits in, regions in reading order
    markdown(lines, regions)                 # headings, lists, table rows, form fields

Nothing is dropped: a line outside every region keeps its place in the reading order as a plain
paragraph, and a picture or stamp region with text in it is written out as text.

Reading order comes from the lines (nary.detect.order): a region goes where its first line is; a
region without lines (picture, stamp, signature) goes before the first line below its top edge.
Table regions are split into rows by line position (cells left to right); real cells, columns and
merged headers come with the structure rules after the beta (docs/LAYOUT.md).
"""
from __future__ import annotations

import re

import numpy as np

MERGE_OVERLAP = 0.7     # same-label boxes overlapping this much of the smaller one are one region
LINE_COVER = 0.5        # a line belongs to the region covering at least this much of its box
NO_TEXT = ("picture", "figure", "stamp", "signature", "ornament")
OUTSIDE_MARGIN = 2.0    # line heights: short lines further than this outside the document are background (photos)
BACKGROUND_CHARS = 12   # ... "short": at most this many characters (keyboard keys, labels on a desk); longer lines stay
FILLER = re.compile(r"^[\s.\u2026\u00b7_\-=~*]+$")    # dotted or dashed separator lines read as text
BULLET = re.compile(r"^[-\u2013\u2022\u25cf\u25aa\u25e6\u00b7*]\s*")  # a list item's own bullet (we write "- ")
VALUE_START = re.compile(r"^\s*[:\uff1a]\s*")          # "Store  : IFL" read as two lines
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
                key = (c, -_area(rb))              # most covered, then the smaller region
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
        else:                                       # before the first line below the region's top
            top = r["box"][1]
            below = [x["order"] for x in ordered if line_box(x)[1] >= top]
            keys.append((min(below) if below else len(lines)) - 0.5)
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
        b = line_box(ln)
        inside = b[0] >= x0 and b[2] <= x1 and b[1] >= y0 and b[3] <= y1
        if ln.get("region") in main or inside or len((ln.get("text") or "").strip()) > BACKGROUND_CHARS:
            keep.add(ln["id"])
    return keep


def main_cluster(regions: list[dict], gap: float) -> list[int]:
    """Ids of the biggest group of regions (by area) whose boxes, widened by `gap`, touch each other:
    the document; a lone box out on the desk or keyboard is left out."""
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
    return [regions[i]["id"] for i in range(n) if find(i) == best]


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


def table_grid(lines: list[dict]) -> list[list[list[dict]]]:
    """Table lines as a grid of cells, each cell the lines in it: rows by position, columns from the
    row with the most cells; every other line goes to the column it overlaps most (else the
    nearest), so "Subtotal ... $3.30" puts the amount under Total."""
    rs = [[x for x in r if x.get("text")] for r in rows(lines)]
    rs = [r for r in rs if r]
    if not rs:
        return []
    widest = max(rs, key=len)
    cols = [line_box(x) for x in widest]
    grid = []
    for r in rs:
        cells: list[list[dict]] = [[] for _ in cols]
        for x in r:
            b = line_box(x)
            over = [min(b[2], c[2]) - max(b[0], c[0]) for c in cols]
            k = int(np.argmax(over)) if max(over) > 0 else \
                int(np.argmin([abs((b[0] + b[2]) / 2 - (c[0] + c[2]) / 2) for c in cols]))
            cells[k].append(x)
        grid.append(cells)
    return grid


def table_cells(lines: list[dict]) -> list[list[str]]:
    """table_grid as text: two lines in one cell are joined with a space."""
    return [[" ".join(x["text"] for x in c).strip() for c in r] for r in table_grid(lines)]


def _table_md(grid: list[list[str]]) -> str:
    if len(grid) < 2 or len(grid[0]) < 2:
        return "\n".join(" ".join(c for c in r if c) for r in grid)
    esc = [[c.replace("|", "\\|") for c in r] for r in grid]
    head = "| " + " | ".join(esc[0]) + " |"
    sep = "|" + "|".join("---" for _ in esc[0]) + "|"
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
    tables add `grid` (rows of cells, each {text, confidence, lines}); fields add `pairs`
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
    regions = [r for r in regions if not r["lines"] and r["id"] in main_ids(lines, regions) or
               any(i in keep for i in r["lines"])]
    us = units(lines, regions)
    us = [(label, [x for x in members if x["id"] not in pairs], rid) for label, members, rid in us]
    us = [(label, members, rid) for label, members, rid in us if members or label in PLACEHOLDER]

    def pair(k: dict, v: dict | None, colon: bool) -> dict:
        vt = (VALUE_START.sub("", v["text"]) if colon else v["text"]) if v else ""
        return {"key": k["text"].strip(), "value": vt.strip() if colon else vt, "key_confidence": k.get("confidence"),
                "value_confidence": v.get("confidence") if v else None, "key_line": k["id"],
                "value_line": v["id"] if v else None, "colon": colon}

    k = 0
    while k < len(us):
        label, members, rid = us[k]
        if members and all(x["id"] in value_of for x in members):     # "Key : value" lines
            out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members],
                        "pairs": [pair(x, by_id[value_of[x["id"]]], True) for x in members]})
            k += 1
            continue
        members = [x if x["id"] not in value_of else
                   dict(x, text=f"{x['text'].strip()}: {VALUE_START.sub('', by_id[value_of[x['id']]]['text'])}")
                   for x in members]
        members = [x for x in members if x.get("text")]
        if not members:
            if label in PLACEHOLDER:
                out.append({"kind": "placeholder", "label": label, "region": rid, "lines": []})
            k += 1
            continue
        if label == "table":
            grid = [[{"text": " ".join(x["text"] for x in c).strip(),
                      "confidence": min((x.get("confidence") for x in c if x.get("confidence") is not None), default=None),
                      "lines": [x["id"] for x in c]} for c in r] for r in table_grid(members)]
            out.append({"kind": "table", "region": rid, "lines": [_ln(x) for x in members], "grid": grid})
        elif label == "form_key":
            nxt = us[k + 1] if k + 1 < len(us) else None
            if nxt and nxt[0] == "form_value" and nxt[1]:
                v = nxt[1]
                out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members + v],
                            "pairs": [dict(pair({"text": " ".join(x["text"] for x in members), "id": members[0]["id"],
                                                 "confidence": min((x.get("confidence") or 1) for x in members)},
                                                {"text": " ".join(x["text"] for x in v), "id": v[0]["id"],
                                                 "confidence": min((x.get("confidence") or 1) for x in v)}, False))]})
                k += 2
                continue
            out.append({"kind": "fields", "region": rid, "lines": [_ln(x) for x in members],
                        "pairs": [pair({"text": " ".join(x["text"] for x in members), "id": members[0]["id"],
                                        "confidence": members[0].get("confidence")}, None, False)]})
        elif label in ("title", "heading", "list_item", "caption", "footnote"):
            out.append({"kind": label, "region": rid, "lines": [_ln(x) for x in members]})
        else:                                       # paragraph, header, footer, form_value, formula, text in pictures
            out.append({"kind": label if label in ("header", "footer", "formula") else "paragraph",
                        "label": label, "region": rid, "lines": [_ln(x) for x in members]})
        k += 1
    return out


def markdown_of(bs: list[dict]) -> str:
    """Markdown for blocks(): title `#`, heading `##`, list items `-`, tables as Markdown tables,
    form fields `**key** value` ("Key : value" lines as `**Key:** value`), captions and footnotes
    in italics, pictures as placeholders."""
    out: list[str] = []
    for b in bs:
        one = " ".join(x["text"] for x in b["lines"])
        kind = b["kind"]
        if kind == "placeholder":
            out.append(PLACEHOLDER[b["label"]])
        elif kind == "title":
            out.append(f"# {one}")
        elif kind == "heading":
            out.append(f"## {one}")
        elif kind == "list_item":
            out.append(f"- {BULLET.sub('', one)}")
        elif kind == "table":
            out.append(_table_md([[c["text"] for c in r] for r in b["grid"]]))
        elif kind == "fields":
            out.append("\n".join((f"**{p['key']}:** {p['value']}" if p["colon"] else
                                   (f"**{p['key']}** {p['value']}" if p["value"] else f"**{p['key']}**"))
                                  for p in b["pairs"]))
        elif kind in ("caption", "footnote"):
            out.append(f"*{one}*")
        else:
            out.append("\n".join(x["text"] for x in b["lines"]))
    return "\n\n".join(out)


def markdown(lines: list[dict], regions: list[dict]) -> str:
    """Markdown in reading order (blocks() then markdown_of())."""
    return markdown_of(blocks(lines, regions))
