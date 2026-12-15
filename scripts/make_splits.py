"""Lock the validation and test splits and their leak indexes (list: docs/DATA_RULES.md).

    python scripts/make_splits.py [--force]    # --force overwrites locked splits
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import leak_filter  # noqa: E402
import prepare_datasets as pd  # noqa: E402

SPLITS = ROOT / "splits"
TESTSETS = ROOT / "data/testsets"


def split_ids(ids: list[str], shares: tuple[float, ...], seed: int = 0) -> list[list[str]]:
    """Shuffle once (seeded) and cut into consecutive parts of the given shares."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    cuts = [round(sum(shares[:i + 1]) * len(ids)) for i in range(len(shares))]
    return [ids[a:b] for a, b in zip([0] + cuts[:-1], cuts)]


def write(name: str, ids, force: bool) -> None:
    path = SPLITS / f"{name}.txt"
    if path.exists() and not force:
        print(f"{path.name}: exists, kept ({len(path.read_text().split())} ids)")
        return
    path.write_text("".join(f"{i}\n" for i in sorted(ids)), encoding="utf-8")
    print(f"{path.name}: {len(ids)} ids")


def rows(repo: str, pattern: str) -> dict[str, int]:
    """Rows per parquet file, from the footers only."""
    n: Counter = Counter()
    for ch in pd.parquet_chunks(repo, pd.hub_files(repo, pattern)):
        n[ch.meta["file"]] += ch.n
    return dict(n)


def khmerst() -> dict[str, list[str]]:
    total = sum(rows("KrorngAI/KhmerST", r"data/train-.*\.parquet").values())
    return dict(zip(("train", "val", "test"), split_ids([f"{i:05d}" for i in range(total)], (0.8, 0.1, 0.1))))


def thareah() -> dict[str, list[str]]:
    from huggingface_hub import hf_hub_download
    out = {}
    for part, split in (("train", "train"), ("validation", "val"), ("test", "test")):
        meta = hf_hub_download("Thareah/khmer-handwriting", f"{part}/metadata.jsonl", repo_type="dataset",
                               revision=pd.REV["Thareah/khmer-handwriting"])
        out[split] = [f"{part}/{json.loads(l)['file_name']}" for l in open(meta, encoding="utf-8") if l.strip()]
    return out


def soyvitou_hw() -> dict[str, list[str]]:
    ids = [f"{Path(f).stem}-{i:05d}" for f, n in rows("SoyVitou/khmer-handwritten-dataset-4.2k", r"\w+set\.parquet").items()
           for i in range(n)]
    return dict(zip(("train", "val", "test"), split_ids(ids, (0.85, 0.05, 0.10))))


def wild_khmer() -> dict[str, list[str]]:
    n = rows("vichetkao/wild_khmer", r"data/wild_khmer_(train|test)\.parquet")
    test = [f"test-{i:05d}" for i in range(n["data/wild_khmer_test.parquet"])]
    val, _ = split_ids([f"train-{i:05d}" for i in range(n["data/wild_khmer_train.parquet"])], (0.05, 0.95))
    return {"test": test, "val": val}


def textbook_val() -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    lines: Counter = Counter()
    seen = set()
    for repo, col in (("krotreaksmey/khmer-math-textbook", "image.path"), ("krotreaksmey/khmer-text-book", "image_id")):
        for f in pd.hub_files(repo, r"([a-z0-9_]+)/(train|test)-.*\.parquet"):
            with HfFileSystem().open(pd._hf(repo, f), "rb") as h:
                for r in pq.ParquetFile(h).read(columns=[col]).to_pylist():
                    lid = r["image"]["path"] if col == "image.path" else r[col]
                    if (repo, lid) not in seen:
                        seen.add((repo, lid)); lines[pd.textbook_page(lid)] += 1
    pages = sorted(lines)
    random.Random(0).shuffle(pages)
    target, val, n = 0.02 * sum(lines.values()), [], 0
    for p in pages:
        if n >= target:
            break
        val.append(p); n += lines[p]
    print(f"textbook_val: {len(val)} of {len(pages)} pages, {n} of {sum(lines.values())} lines")
    return val


def build_test_index(name: str, source: str, force: bool) -> None:
    """Crop every line of a test split (full resolution) and index it for the leak filter."""
    out = SPLITS / f"{name}_hashes.tsv"
    if out.exists() and not force:
        print(f"{out.name}: exists, kept"); return
    src = pd.SOURCES[source]
    chunks = {"wild_khmer": lambda: pd.parquet_chunks("vichetkao/wild_khmer", ["data/wild_khmer_test.parquet"], part="test"),
              "thareah": lambda: pd._thareah_chunks(("test",))}.get(source, src.chunks)()
    pd.init_worker([], {})
    folder = TESTSETS / name
    shutil.rmtree(folder, ignore_errors=True); (folder / "images").mkdir(parents=True)
    rows_out = []
    for ch in chunks:
        for i, row in enumerate(src.read(ch, src.columns)):
            meta = {**ch.meta, "row": ch.meta.get("start", 0) + i}
            for ln in test_lines(source, row, meta):
                key = ln.id.replace("/", "_").replace(":", "_")
                ln.image.save(folder / "images" / f"{key}.png")
                rows_out.append({"key": key, "image": f"images/{key}.png", "text": ln.text, "text_clean": pd.normalize(ln.text)})
    with open(folder / "labels.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out)
    leak_filter.build_index(folder / "labels.jsonl", out)
    print(f"{name}: {len(rows_out)} test lines indexed")


def test_lines(source: str, row: dict, meta: dict):
    """The source's lines whose split is test, cropped (adapters skip cropping test lines)."""
    W = pd.W["ctx"]
    if source == "khmerst":
        pid = f"{meta['base'] + meta['row']:05d}"
        if W["splits"]["khmerst"].get(pid) != "test":
            return []
        photo = pd.open_image(row["image"]["bytes"])
        crops = []
        for i, (p, t) in enumerate(zip(row["annotations"]["polygons"], row["annotations"]["texts"])):
            pts = np.float32(p).reshape(-1, 2)
            crops.append((f"{pid}:{i}", t, pd.crop_quad(photo, pts)[0] or _bbox(photo, *pts.min(0), *pts.max(0))))
    elif source == "wild_khmer":
        pid = f"test-{meta['row']:05d}"
        photo = pd.open_image(row["image"]["bytes"], exif=True)
        stored = Image.open(io.BytesIO(row["image"]["bytes"])).size
        crops = []
        for i, r in enumerate(json.loads(row["text"])["regions"]):
            box = pd.wild_box(r["bbox_2d"], *stored)
            crops.append((f"{pid}:{i}", r.get("label", ""), pd.crop_box(photo, *box)[0] or _bbox(photo, *box)))
    else:
        crops = [(ln.id, ln.text, ln.image) for ln in pd.SOURCES[source].lines(row, meta, W) if ln.split == "test"]
    return [pd.Line(i, t, "test", im) for i, t, im in crops if im is not None]


def _bbox(photo, x0, y0, x1, y1):
    """Plain bounding box for regions the training crop rules skip (vertical text); None if
    too small to hash (a near-blank hash would flag every blank training crop)."""
    box = (max(0, int(x0)), max(0, int(y0)), min(photo.width, int(x1) + 1), min(photo.height, int(y1) + 1))
    return photo.crop(box) if box[2] - box[0] >= 8 and box[3] - box[1] >= 8 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    ap.add_argument("--no-index", action="store_true", help="only the split files")
    a = ap.parse_args()
    for name, parts in (("khmerst", khmerst), ("thareah", thareah), ("soyvitou_hw", soyvitou_hw), ("wild_khmer", wild_khmer)):
        if not a.force and all((SPLITS / f"{name}_{s}.txt").exists() for s in ("val", "test")):
            print(f"{name}: split files exist, kept"); continue
        for split, ids in parts().items():
            write(f"{name}_{split}", ids, a.force)
    if a.force or not (SPLITS / "textbook_val.txt").exists():
        write("textbook_val", textbook_val(), a.force)
    if a.no_index:
        return
    khob = ROOT / "data/khob/khob_hashes.tsv"
    if khob.exists() and (a.force or not (SPLITS / "khob_hashes.tsv").exists()):
        shutil.copy(khob, SPLITS / "khob_hashes.tsv"); print("khob_hashes.tsv: copied from data/khob/")
    for name, source in (("thareah_test", "thareah"), ("soyvitou_hw_test", "soyvitou_hw"),
                         ("wild_khmer_test", "wild_khmer"), ("khmerst_test", "khmerst")):
        build_test_index(name, source, a.force)


if __name__ == "__main__":
    main()
