"""Detector training pages (Phase 1, step 3).

    python scripts/prepare_detect.py darayut                      # -> data/detect/darayut/
    python scripts/prepare_detect.py unpack Nary-ocr/nary-pages-train --out /content/data/pages_train
    python scripts/prepare_detect.py check ../khmer-renderer/data/pages/train_v1 data/detect/darayut
    python scripts/prepare_detect.py stats ../khmer-renderer/data/pages/train_v1 data/detect/darayut
    python scripts/prepare_detect.py khmerst --out /content/data/detect/khmerst          # photos (~15 GB download)
    python scripts/prepare_detect.py wild_khmer --out /content/data/detect/wild_khmer    # photos (~8 GB download)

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
  khmerst   KrorngAI/KhmerST (MIT) photos of the train split only (splits/khmerst_train.txt: the
            dev photos khmerst_dev and the test photos are never written). Only some text in each
            photo is boxed, so rows are "partial": the loss only looks near boxed lines
            (nary.detect.targets). Boxes with text "" or "###" are "ignore". Pictures as stored
            (KhmerST boxes are drawn on the stored pixels, not the EXIF-rotated photo).
  wild_khmer vichetkao/wild_khmer (CC BY-NC 4.0, used with the author's written permission) train
            photos, except the 450 in splits/wild_khmer_val.txt (wild_khmer_dev pages, held out from
            detector training since v0.2.3); its test photos are never written. Boxes are axis-aligned bbox_2d on the
            EXIF-rotated photo; rows are "partial" as for KhmerST.
            Photos are saved as JPEG with the long side at most --long-side (boxes scaled).
Left out (see docs/DETECT.md): jonny122 newspaper pages (word boxes on many pages, axis-aligned
boxes on tilted pages). KHOB is never used here.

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


KHMERST = ("KrorngAI/KhmerST", "d0fde0cec36936ef1989379fe625bb8f4d31651e")
WILD_KHMER = ("vichetkao/wild_khmer", "ebc43cd1c4d56fb2d91432e9e4a5ce8507334020")
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))


def _quad(points) -> list[list[float]]:
    """4 points clockwise from top-left (a minimum-area rectangle when there are more)."""
    pts = np.float32(points).reshape(-1, 2)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    pts = np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def _save_photo(im: Image.Image, path: Path, long_side: int) -> float:
    """JPEG with the long side at most long_side; returns the scale applied to the boxes."""
    im = im.convert("RGB") if im.mode != "RGB" else im
    s = min(1.0, long_side / max(im.size))
    if s < 1.0:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    im.save(path, quality=90)
    return s


def khmerst(out: Path, long_side: int, limit: int | None = None) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    repo, rev = KHMERST
    want = set((ROOT / "splits" / "khmerst_train.txt").read_text(encoding="utf-8").split())
    never = set((ROOT / "splits" / "khmerst_val.txt").read_text(encoding="utf-8").split()) | \
        set((ROOT / "splits" / "khmerst_test.txt").read_text(encoding="utf-8").split())
    assert not want & never, "khmerst train split overlaps dev/test"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                   if f.startswith("data/train-") and f.endswith(".parquet"))
    (out / "images").mkdir(parents=True, exist_ok=True)
    counts, base = Counter(), 0
    tmp = out / "_download"
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for fname in files:
            local = hf_hub_download(repo, fname, repo_type="dataset", revision=rev, local_dir=tmp)
            table = pq.read_table(local, columns=["image", "annotations"])
            for i, row in enumerate(table.to_pylist()):
                pid = f"{base + i:05d}"
                if pid not in want:
                    counts["not train split"] += 1
                    continue
                im = Image.open(io.BytesIO(row["image"]["bytes"]))
                key = f"khmerst-{pid}"
                sc = _save_photo(im, out / "images" / f"{key}.jpg", long_side)
                lines = []
                for poly, text in zip(row["annotations"]["polygons"], row["annotations"]["texts"]):
                    text = " ".join((text or "").translate(_INVISIBLE).split())
                    q = (np.float32(_quad(poly)) * sc).round(1).tolist()
                    lines.append({"polygon": q, "text": text, "ignore": text in ("", "###")})
                if not any(not x["ignore"] for x in lines):
                    counts["no transcribed line"] += 1
                    (out / "images" / f"{key}.jpg").unlink(missing_ok=True)
                    continue
                w, h = Image.open(out / "images" / f"{key}.jpg").size
                f.write(json.dumps({"key": key, "image": f"images/{key}.jpg", "width": w, "height": h,
                                    "partial": True, "source": "khmerst", "lines": lines}, ensure_ascii=False) + "\n")
                counts["kept"] += 1
                counts["lines"] += sum(not x["ignore"] for x in lines)
                if limit and counts["kept"] >= limit:
                    break
            base += table.num_rows
            del table
            Path(local).unlink(missing_ok=True)
            print(f"  khmerst {fname}: {counts['kept']} photos so far", flush=True)
            if limit and counts["kept"] >= limit:
                break
    (out / "summary.json").write_text(json.dumps({"source": KHMERST, "long_side": long_side, "counts": counts}, indent=1))
    print(dict(counts))


def wild_khmer(out: Path, long_side: int, limit: int | None = None) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import ImageOps
    repo, rev = WILD_KHMER
    local = hf_hub_download(repo, "data/wild_khmer_train.parquet", repo_type="dataset", revision=rev,
                            local_dir=out / "_download")
    (out / "images").mkdir(parents=True, exist_ok=True)
    counts, n = Counter(), 0
    pf = pq.ParquetFile(local)
    held_out = set((ROOT / "splits" / "wild_khmer_val.txt").read_text(encoding="utf-8").split())
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for g in range(pf.num_row_groups):
            for row in pf.read_row_group(g, columns=["image", "text"]).to_pylist():
                pid = f"train-{n:05d}"
                n += 1
                if pid in held_out:                         # wild_khmer_dev photos (prepare_pages.py)
                    counts["dev photo, held out"] += 1
                    continue
                raw = Image.open(io.BytesIO(row["image"]["bytes"]))
                stored = raw.size                               # boxes: 0-1000 of the stored size,
                photo = ImageOps.exif_transpose(raw)            # placed on the EXIF-rotated photo
                try:
                    regions = json.loads(row["text"])["regions"]
                except (TypeError, ValueError, KeyError):
                    counts["no regions"] += 1
                    continue
                key = f"wild_khmer-{pid}"
                sc = _save_photo(photo, out / "images" / f"{key}.jpg", long_side)
                lines = []
                for r in regions:
                    top, left, bottom, right = r["bbox_2d"]
                    x0, y0 = left * stored[0] / 1000 * sc, top * stored[1] / 1000 * sc
                    x1, y1 = right * stored[0] / 1000 * sc, bottom * stored[1] / 1000 * sc
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        continue
                    text = " ".join((r.get("label") or "").split())
                    lines.append({"polygon": [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
                                              [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]],
                                  "text": text, "ignore": text in ("", "###")})
                if not any(not x["ignore"] for x in lines):
                    counts["no transcribed line"] += 1
                    (out / "images" / f"{key}.jpg").unlink(missing_ok=True)
                    continue
                w, h = Image.open(out / "images" / f"{key}.jpg").size
                f.write(json.dumps({"key": key, "image": f"images/{key}.jpg", "width": w, "height": h,
                                    "partial": True, "source": "wild_khmer", "lines": lines}, ensure_ascii=False) + "\n")
                counts["kept"] += 1
                counts["lines"] += len(lines)
                if limit and counts["kept"] >= limit:
                    break
            print(f"  wild_khmer row group {g + 1}/{pf.num_row_groups}: {counts['kept']} photos so far", flush=True)
            if limit and counts["kept"] >= limit:
                break
    Path(local).unlink(missing_ok=True)
    (out / "summary.json").write_text(json.dumps({"source": WILD_KHMER, "long_side": long_side, "counts": counts}, indent=1))
    print(dict(counts))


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
    for name in ("khmerst", "wild_khmer"):
        k = sub.add_parser(name, help=f"{name} train photos -> a partial page folder")
        k.add_argument("--out", type=Path, default=ROOT / "data" / "detect" / name)
        k.add_argument("--long-side", type=int, default=1600)
        k.add_argument("--limit", type=int, default=None, help="stop after this many photos (tests)")
    c = sub.add_parser("check", help="draw polygons on sample pages")
    c.add_argument("folders", nargs="+", type=Path)
    c.add_argument("--n", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("stats", help="pages, lines and line heights")
    s.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args()
    if a.cmd == "darayut":
        darayut(a.out, a.limit)
    elif a.cmd == "khmerst":
        khmerst(a.out, a.long_side, a.limit)
    elif a.cmd == "wild_khmer":
        wild_khmer(a.out, a.long_side, a.limit)
    elif a.cmd == "unpack":
        unpack(a.repo, a.out, a.revision)
    elif a.cmd == "check":
        check(a.folders, a.n, a.seed)
    else:
        stats(a.folders)


if __name__ == "__main__":
    main()
