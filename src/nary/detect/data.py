"""Detector training pages: every source is a folder with labels.jsonl and its images.

A folder is either a khmer-renderer page folder (render_pages.py output) or one written by
scripts/prepare_detect.py (Darayut, KhmerST, wild_khmer). One row per page:
    {"key", "image" (relative to the folder), "width", "height", "split"?, "partial"?,
     "lines": [{"polygon": [[x, y], ...], "ignore"?}, ...]}
partial: only some of the page's text is boxed (photos): the loss only looks near boxed lines.
ignore: a box whose text was not transcribed ("###"): neither text nor background to the loss.
Extra fields (text, order, role, layout, style) are kept but the detector does not need them.

Box rule (all sources): a line polygon covers the whole line including top vowels and signs and
subscripts, with a margin of about 5% of the box height above and below the ink. Rendered pages
follow it by construction; prepare_detect.py moves the Darayut boxes onto it.

Split: a row's own "split" wins ("train" or "val"). Rows without one (rendered pages) go to val
when the stable hash of their key falls in the first VAL_PER_THOUSAND of 1000, so the same page
is always on the same side.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VAL_PER_THOUSAND = 10


def stable_val(key: str, per_thousand: int = VAL_PER_THOUSAND) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 1000 < per_thousand


@dataclass
class Page:
    key: str
    image: Path
    width: int
    height: int
    polygons: list[np.ndarray]
    source: str
    ignore: list[np.ndarray] = None
    partial: bool = False


def split_of(row: dict) -> str:
    return row.get("split") or ("val" if stable_val(row["key"]) else "train")


def load_folder(folder: str | Path, split: str | None = None, source: str | None = None) -> list[Page]:
    """Pages of one source folder, optionally one split only."""
    folder = Path(folder)
    source = source or folder.name
    pages = []
    with open(folder / "labels.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if split and split_of(r) != split:
                continue
            polys, ignore = [], []
            for x in r["lines"]:
                p = np.asarray(x["polygon"], np.float32).reshape(-1, 2)
                if len(p) >= 4:
                    (ignore if x.get("ignore") else polys).append(p)
            pages.append(Page(f"{source}/{r['key']}", folder / r["image"], int(r["width"]), int(r["height"]),
                              polys, source, ignore, bool(r.get("partial"))))
    return pages
