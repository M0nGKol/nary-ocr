"""Detector training pages (Phase 1, step 3).

    python scripts/prepare_detect.py darayut                      # -> data/detect/darayut/
    python scripts/prepare_detect.py unpack Nary-ocr/nary-pages-train --out /content/data/pages_train
    python scripts/prepare_detect.py check ../khmer-renderer/data/pages/train_v1 data/detect/darayut
    python scripts/prepare_detect.py stats ../khmer-renderer/data/pages/train_v1 data/detect/darayut

Sources (format and box rule in nary.detect.data):
  rendered  khmer-renderer render_pages.py folders (train_v1: 20,000 pages). Used as they are.
  darayut   Darayut/khmer-textline-dataset v1 + v2 (MIT): about 6,000 synthetic official
            documents with axis-aligned line boxes. Written here as a page folder: images as the
            stored JPEG bytes, boxes in pixels as 4-point polygons, their own train/val split.
            Class 1 boxes (v2: stamps, seals, logos) are not text and are left out. Pages whose
            image bytes repeat (within or across v1 and v2) are kept once, in the first split seen,
            and any later copy that would land in the other split is dropped.
            Their boxes have about 9% of the box height between ink and box edge above and below;
            rendered pages have about 5%. Each box is moved in by SHRINK of its height on both
            sides so the detector learns one box size.
Left out for now (see docs/DETECT.md): jonny122 newspaper pages (word boxes on many pages,
axis-aligned boxes on tilted pages) and KhmerST photos (only some text is labelled, so
unlabelled text would be taught as background). KHOB is never used here.

unpack  turns a page dataset stored as Parquet shards on the Hub (khmer-renderer make_page_parquet.py:
        one row per page with the image bytes and labels.jsonl's fields) back into a page folder
        (images/ + labels.jsonl) with the same keys, so splits and results match the local folder.
check   draws the polygons on a few pages of each folder (FOLDER/check/*.jpg) to look at.
stats   pages, lines and line heights per folder and split.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.detect.data import load_folder, split_of  # noqa: E402

DARAYUT = {
    "v1": ("Darayut/khmer-textline-dataset", "5d60ff2f309bf0861427b9f55d18c4a82bb68412"),
    "v2": ("Darayut/khmer-textline-dataset_v2", "3b010e348dbed423b8c754555738e03b8b802b3d"),
}
SHRINK = 0.045


def darayut_rows(row: dict, version: str) -> dict | None:
    """One Darayut record as a page row (image written separately), or None if it has no text."""
    W, H = row["width"], row["height"]
    lines = []
    for (cx, cy, w, h), cls in zip(row["annotations"]["bbox"], row["annotations"]["cls_id"]):
        if cls != 0:
            continue
        x0, x1 = (cx - w / 2) * W, (cx + w / 2) * W
        y0, y1 = (cy - h / 2) * H, (cy + h / 2) * H
        d = SHRINK * (y1 - y0)
        y0, y1 = y0 + d, y1 - d
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        lines.append({"polygon": [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
                                  [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]]})
    if not lines:
        return None
    return {"key": f"{version}_{row['image_id']}", "image": f"images/{version}_{row['image_id']}.jpg",
            "width": W, "height": H, "split": "val" if row["split"] == "val" else "train",
            "source": f"darayut_{version}", "lines": lines}


def darayut(out: Path, limit: int | None = None) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    counts = Counter()
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        # val files first, so a page that is in val anywhere stays in val
        for split in ("val", "train"):
            for version, (repo, rev) in DARAYUT.items():
                files = sorted(s.rfilename for s in HfApi().dataset_info(repo, revision=rev).siblings
                               if s.rfilename.startswith(f"data/{split}-") and s.rfilename.endswith(".parquet"))
                for name in files:
                    pf = pq.ParquetFile(hf_hub_download(repo, name, repo_type="dataset", revision=rev))
                    for b in pf.iter_batches(batch_size=64):
                        for row in b.to_pylist():
                            if limit and counts["kept"] >= limit:
                                break
                            data = row["image"]["bytes"]
                            digest = hashlib.sha1(data).hexdigest()
                            if digest in seen:
                                counts[f"duplicate ({'same' if seen[digest] == split else 'other'} split)"] += 1
                                continue
                            page = darayut_rows(row, version)
                            if page is None:
                                counts["no text lines"] += 1
                                continue
                            if Image.open(io.BytesIO(data)).size != (page["width"], page["height"]):
                                counts["size differs from record"] += 1
                                continue
                            seen[digest] = split
                            (out / page["image"]).write_bytes(data)
                            f.write(json.dumps(page, ensure_ascii=False) + "\n")
                            counts["kept"] += 1
                            counts[f"{page['split']} {version}"] += 1
    (out / "summary.json").write_text(json.dumps({"source": DARAYUT, "shrink": SHRINK, "counts": counts}, indent=1))
    print(dict(counts))


def unpack(repo: str, out: Path, revision: str | None = None) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    local = Path(snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=["data/*.parquet"],
                                   max_workers=16))
    shards = sorted((local / "data").glob("*.parquet"))
    if not shards:
        raise SystemExit(f"no Parquet shards in {repo}/data/")
    (out / "images").mkdir(parents=True, exist_ok=True)
    pages = lines = 0
    keep = ["key", "image", "layout", "style", "seed", "width", "height", "fonts", "lines"]
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for shard in shards:
            pf = pq.ParquetFile(shard)
            cols = [c for c in keep if c in pf.schema_arrow.names]
            for b in pf.iter_batches(batch_size=64, columns=cols):
                for r in b.to_pylist():
                    img = r.pop("image")
                    ext = Path(img.get("path") or "x.jpg").suffix or ".jpg"
                    name = f"images/{r['key']}{ext}"
                    (out / name).write_bytes(img["bytes"])
                    r["image"] = name
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    pages += 1
                    lines += len(r["lines"])
            print(f"  {shard.name}: {pages:,} pages so far", flush=True)
    print(f"unpacked {pages:,} pages, {lines:,} lines -> {out}")


def check(folders: list[Path], n: int, seed: int) -> None:
    for folder in folders:
        pages = load_folder(folder)
        dst = folder / "check"
        dst.mkdir(exist_ok=True)
        for p in random.Random(seed).sample(pages, min(n, len(pages))):
            img = cv2.imread(str(p.image))
            for poly in p.polygons:
                cv2.polylines(img, [poly.round().astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(dst / (p.key.split("/")[-1] + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{folder}: {min(n, len(pages))} pages drawn -> {dst}")


def line_height(poly: np.ndarray) -> float:
    (_, _), (w, h), _ = cv2.minAreaRect(poly)
    return float(min(w, h))


def stats(folders: list[Path]) -> None:
    for folder in folders:
        by = Counter()
        heights = {"train": [], "val": []}
        with open(folder / "labels.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                s = split_of(r)
                by[f"{s} pages"] += 1
                by[f"{s} lines"] += len(r["lines"])
                if len(heights[s]) < 200_000:
                    heights[s] += [line_height(np.float32(x["polygon"])) / max(r["width"], r["height"]) * 1000
                                   for x in r["lines"]]
        h = np.array(heights["train"] or heights["val"])
        print(f"{folder}: {dict(by)}; line height per 1000 px of the long side: "
              f"p10 {np.percentile(h, 10):.1f}, median {np.median(h):.1f}, p90 {np.percentile(h, 90):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("darayut", help="download Darayut v1 + v2 and write a page folder")
    d.add_argument("--out", type=Path, default=ROOT / "data" / "detect" / "darayut")
    d.add_argument("--limit", type=int, default=None, help="stop after this many pages (tests)")
    u = sub.add_parser("unpack", help="Hub Parquet page dataset -> page folder")
    u.add_argument("repo")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--revision", default=None)
    c = sub.add_parser("check", help="draw polygons on sample pages")
    c.add_argument("folders", nargs="+", type=Path)
    c.add_argument("--n", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("stats", help="pages, lines and line heights")
    s.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args()
    if a.cmd == "darayut":
        darayut(a.out, a.limit)
    elif a.cmd == "unpack":
        unpack(a.repo, a.out, a.revision)
    elif a.cmd == "check":
        check(a.folders, a.n, a.seed)
    else:
        stats(a.folders)


if __name__ == "__main__":
    main()
