"""Layout regions (v0.3): one label set for rendered pages, DocLayNet and hand-labelled pages.

A layout page file is JSON lines, one page per line:

    {"key", "image", "width", "height", "set", "source",
     "regions": [{"id", "label", "polygon": [[x, y] x 4], "orig"?, "lines"?, "cells"?}],
     "items"?: [{"id", "label", "polygon"}],          # non-text marks (khmer-renderer labels v2)
     "lines"?: [...]}                                  # text lines, as in nary.pages

khmer-renderer (render_pages.py, labels v2) writes this format directly; scripts/prepare_layout.py
converts DocLayNet to it.
"""
from __future__ import annotations

import json
from pathlib import Path

# Region labels. The first ten come from khmer-renderer labels v2; caption and footnote come from
# DocLayNet; picture is a photo or image (DocLayNet "Picture"); figure is an emblem, logo or diagram;
# stamp, signature and ornament are non-text marks (renderer "items").
LABELS = ("title", "heading", "paragraph", "list_item", "table", "formula", "header", "footer",
          "form_key", "form_value", "caption", "footnote", "picture", "figure", "stamp", "signature",
          "ornament")

# DocLayNet category_id -> Nary label (DocLayNet's own names kept in "orig").
DOCLAYNET = {1: ("Caption", "caption"), 2: ("Footnote", "footnote"), 3: ("Formula", "formula"),
             4: ("List-item", "list_item"), 5: ("Page-footer", "footer"), 6: ("Page-header", "header"),
             7: ("Picture", "picture"), 8: ("Section-header", "heading"), 9: ("Table", "table"),
             10: ("Text", "paragraph"), 11: ("Title", "title")}


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
            [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]]


def load_layout(path: str | Path) -> dict[str, dict]:
    """Layout pages by key; image paths made absolute (relative paths are from the file's folder)."""
    path = Path(path)
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            if not Path(p["image"]).is_absolute():
                p["image"] = str(path.parent / p["image"])
            out[p["key"]] = p
    return out
