"""Convert DocLayNet v1.2 into Nary layout pages (nary.layout format) for the v0.3 layout model.

    python scripts/prepare_layout.py --split validation --max-pages 200 --out data/layout/doclaynet --preview 8
    python scripts/prepare_layout.py --split train --every 3 --out data/layout/doclaynet   # about 23k pages, 2.6 GB
    python scripts/prepare_layout.py --split test --out data/layout/doclaynet

DocLayNet (IBM, CDLA-Permissive-1.0): 80,863 pages from financial reports, manuals, scientific
articles, laws and regulations, patents and government tenders, with 11 layout classes drawn by
people. Its classes map onto Nary's labels (nary.layout.DOCLAYNET); the original class is kept
in "orig". It has no Khmer, so it teaches layout in general; Khmer layout comes from
khmer-renderer pages and hand-labelled Khmer pages.

The Hub copy stores each page stretched to 1025 x 1025; the true shape is restored from the
original page size (metadata) before saving, so text keeps its real proportions. Pages are saved
grey (the detector reads grey), long side --long-side, JPEG quality 90. Pages annotated more than
once appear once (page_hash). Only the image, boxes, classes and metadata columns are read, a
row group at a time, so the PDF column (most of the 40 GB) is never downloaded.

Output in OUT/<split>/: images/<key>.jpg, layout.jsonl, report.json, previews/ (--preview N).
Credit: Pfitzmann et al., "DocLayNet: A Large Human-Annotated Dataset for Document-Layout
Analysis", KDD 2022.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.layout import DOCLAYNET, rect  # noqa: E402

REPO = "datasets/docling-project/DocLayNet-v1.2"
COLUMNS = ["image", "bboxes", "category_id", "metadata"]


def shards(fs, split: str) -> list[str]:
    return sorted(p for p in fs.glob(f"{REPO}/data/{split}-*.parquet"))


def convert(row: dict, split: str, long_side: int) -> tuple[str, np.ndarray, dict] | None:
    meta = row["metadata"]
    im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
    S = im.size[0]                                         # 1025: the page stretched to a square
    ow, oh = float(meta["original_width"]), float(meta["original_height"])
    if ow <= 0 or oh <= 0:
        return None
    k = long_side / max(ow, oh)
    W, H = max(1, round(ow * k)), max(1, round(oh * k))
    sx, sy = W / S, H / im.size[1]
    page = np.asarray(im.resize((W, H), Image.LANCZOS))
    regions = []
    for i, ((x, y, w, h), cid) in enumerate(zip(row["bboxes"], row["category_id"])):
        if cid not in DOCLAYNET or w <= 1 or h <= 1:
            continue
        x0, y0 = max(0.0, x * sx), max(0.0, y * sy)
        x1, y1 = min(W, (x + w) * sx), min(H, (y + h) * sy)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        orig, label = DOCLAYNET[cid]
        regions.append({"id": len(regions), "label": label, "orig": orig, "polygon": rect(x0, y0, x1, y1)})
    key = f"doclaynet-{split}-{meta['page_hash'][:16]}"
    return key, page, {"key": key, "width": W, "height": H, "set": f"doclaynet_{split}", "source": "doclaynet",
                       "doc_category": meta.get("doc_category"), "regions": regions}


COLOURS = {"title": (200, 0, 0), "heading": (230, 120, 0), "paragraph": (0, 140, 0), "list_item": (0, 160, 160),
           "table": (160, 0, 160), "formula": (0, 0, 220), "header": (120, 120, 120), "footer": (120, 120, 120),
           "caption": (180, 140, 0), "footnote": (100, 100, 200), "figure": (200, 0, 120)}


def preview(page: np.ndarray, row: dict, path: Path) -> None:
    v = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    for r in row["regions"]:
        c = COLOURS.get(r["label"], (0, 0, 0))
        p = np.int32(np.round(r["polygon"]))
        cv2.polylines(v, [p], True, c[::-1], 2)
        cv2.putText(v, r["label"], (int(p[0][0]), max(10, int(p[0][1]) - 3)), cv2.FONT_HERSHEY_SIMPLEX, .45, c[::-1], 1)
    cv2.imwrite(str(path), v, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "validation", "test"], required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "layout" / "doclaynet"))
    ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1,
                    help="read every Nth row group of 100 pages (3: about a third of the pages and of the download, "
                         "spread over all shards)")
    ap.add_argument("--max-pages", type=int, default=0, help="stop after this many pages (0 = all)")
    ap.add_argument("--preview", type=int, default=0, help="write previews/ for the first N pages")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    out = Path(a.out) / a.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    if a.preview:
        (out / "previews").mkdir(exist_ok=True)
    done = set()
    jsonl = out / "layout.jsonl"
    if jsonl.exists():                                      # resume: keep pages already written
        done = {json.loads(s)["key"] for s in open(jsonl, encoding="utf-8") if s.strip()}
    seen_hash, n_groups, labels, cats = set(), 0, Counter(), Counter()
    t0, kept = time.time(), len(done)
    with open(jsonl, "a", encoding="utf-8") as f:
        for sh in shards(fs, a.split):
            with fs.open(sh, "rb", block_size=8 * 2**20) as fh:
                pf = pq.ParquetFile(fh)
                for g in range(pf.num_row_groups):
                    n_groups += 1
                    if (n_groups - 1) % a.every:
                        continue
                    for row in pf.read_row_group(g, columns=COLUMNS).to_pylist():
                        h = row["metadata"]["page_hash"]
                        if h in seen_hash:
                            continue
                        seen_hash.add(h)
                        key = f"doclaynet-{a.split}-{h[:16]}"
                        if key in done:
                            continue
                        res = convert(row, a.split, a.long_side)
                        if res is None or not res[2]["regions"]:
                            continue
                        key, page, rec = res
                        name = f"images/{key}.jpg"
                        cv2.imwrite(str(out / name), page, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        rec["image"] = name
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done.add(key)
                        kept += 1
                        labels.update(r["label"] for r in rec["regions"])
                        cats[rec["doc_category"]] += 1
                        if kept <= a.preview:
                            preview(page, rec, out / "previews" / f"{key}.jpg")
                        if kept % 500 == 0:
                            print(f"  {kept:,} pages ({time.time() - t0:.0f} s)", flush=True)
                        if a.max_pages and kept >= a.max_pages:
                            break
                    if a.max_pages and kept >= a.max_pages:
                        break
            f.flush()
            if a.max_pages and kept >= a.max_pages:
                break
    report = {"split": a.split, "pages": kept, "every": a.every, "long_side": a.long_side,
              "regions_this_run": dict(labels.most_common()), "doc_category_this_run": dict(cats.most_common()),
              "source": "docling-project/DocLayNet-v1.2", "license": "CDLA-Permissive-1.0"}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"done: {kept:,} pages in {out} ({time.time() - t0:.0f} s)")
    print(json.dumps(report["regions_this_run"]))


if __name__ == "__main__":
    main()
