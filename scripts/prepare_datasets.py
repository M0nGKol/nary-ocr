"""Write Hub datasets as normalized, leak-filtered WebDataset line shards (rules: docs/DATA_RULES.md).

    python scripts/prepare_datasets.py --source khmerst --out data/shards [--limit 1000] [--push]
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import io
import json
import os
import random
import re
import sys
import tarfile
import time
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from leak_filter import LeakIndex  # noqa: E402
from nary.text import clusters, normalize  # noqa: E402
from nary.vocab import allowed_chars, default_fallback  # noqa: E402,F401

HEIGHT, MAX_WIDTH, SHARD_LINES, VAL_CAP, PAD = 48, 1600, 10_000, 20_000, 0.1
PUSH_REPO = "Nary-ocr/nary-train-shards"
PUSH_EVERY = 10
SPLITS_DIR = ROOT / "splits"
REV = {
    "KrorngAI/KhmerST": "d0fde0cec36936ef1989379fe625bb8f4d31651e",
    "vichetkao/wild_khmer": "ebc43cd1c4d56fb2d91432e9e4a5ce8507334020",
    "SoyVitou/khmer-handwritten-dataset-4.2k": "69e8330835a95c1e8dcdd2454f276b3e184a2c8a",
    "Thareah/khmer-handwriting": "a49c65ba898e2864f4dd3c85ce00e21519ceccaf",
    "krotreaksmey/khmer-math-textbook": "d0cbdbac5f239694b09011bd461178a39a75c28c",
    "krotreaksmey/khmer-text-book": "5b5e8444f327bf188fba5fabfd73c453930fa09f",
    "krotreaksmey/khmer-math-textbook_v2": "6c1126b1a9fd37efbb4e064e9829fd15b0827744",
}


@dataclass
class Line:
    id: str
    text: str
    split: str = "train"
    image: Image.Image | None = None
    raw: bytes | None = None
    drop: str | None = None


@dataclass
class Chunk:
    """A unit of input read in the main process: a parquet row group, a tar file, a folder."""
    path: str
    n: int
    rg: int = 0
    meta: dict = field(default_factory=dict)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """4 points as top-left, top-right, bottom-right, bottom-left (text tilted < 45 degrees)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    q = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(q, -int(q.sum(1).argmin()), axis=0)


def crop_quad(img: Image.Image, pts) -> tuple[Image.Image | None, str | None]:
    """Straighten a 4-point polygon (other polygons: their bounding box), with padding."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    if len(pts) != 4:
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        return crop_box(img, x0, y0, x1, y1)
    q = order_quad(pts)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 4 or h < 4:
        return None, "tiny crop"
    if h > 1.5 * w:
        return None, "vertical text"
    m = int(round(PAD * h))
    dst = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
    M = cv2.getPerspectiveTransform(q, dst)
    out = cv2.warpPerspective(np.asarray(img.convert("RGB")), M, (w + 2 * m, h + 2 * m),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out), None


def crop_box(img: Image.Image, x0, y0, x1, y1) -> tuple[Image.Image | None, str | None]:
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return None, "tiny crop"
    if h > 1.5 * w:
        return None, "vertical text"
    m = PAD * h
    box = (max(0, int(x0 - m)), max(0, int(y0 - m)), min(img.width, int(np.ceil(x1 + m))), min(img.height, int(np.ceil(y1 + m))))
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return None, "tiny crop"
    return img.crop(box), None


def wild_box(bbox, width: int, height: int):
    """wild_khmer bbox_2d [top, left, bottom, right] on a 0-1000 scale -> pixel x0, y0, x1, y1.
    The boxes sit on the EXIF-rotated photo, but the scale uses the stored (pre-rotation) size:
    pass that size and crop the rotated photo."""
    top, left, bottom, right = bbox
    return left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000


def open_image(b: bytes, exif: bool = False) -> Image.Image:
    im = Image.open(io.BytesIO(b))
    if exif:
        im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); im = bg
    return im.convert("RGB")


LATEX_HARD = re.compile(r"[\\^_{}]")


def textbook_label(text: str) -> tuple[str | None, str | None]:
    """(label, None) or (None, drop reason): complex LaTeX dropped, simple $...$ unwrapped."""
    if text.count("$") % 2:
        return None, "LaTeX: unbalanced $"
    if any(LATEX_HARD.search(m) for m in re.findall(r"\$([^$]*)\$", text)):
        return None, "LaTeX: complex formula"
    text = text.replace("$", "")
    if "\\" in text:
        return None, "LaTeX: command outside $...$"
    return text, None


def textbook_page(image_id: str) -> str:
    """Page group of a textbook line id: its page number when it has one, else its book and a
    block of 25 consecutive line numbers (lines are numbered in reading order)."""
    stem = re.sub(r"\.\w+$", "", image_id)
    if m := re.match(r"(.*page_\d+)", stem):
        return m.group(1)
    if m := re.match(r"(.*?)[-_]?(\d+)$", stem):
        return f"{m.group(1)}#{int(m.group(2)) // 25}"
    return stem


def _hf(repo: str, path: str) -> str:
    rev = REV.get(repo)
    return f"datasets/{repo}@{rev}/{path}" if rev else f"datasets/{repo}/{path}"


def hub_files(repo: str, pattern: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=REV.get(repo))
    return sorted(f for f in files if re.fullmatch(pattern, f))


def parquet_chunks(repo: str, files: list[str], **meta) -> list[Chunk]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs, out = HfFileSystem(), []
    for f in files:
        size = fs.info(_hf(repo, f))["size"]
        with fs.open(_hf(repo, f), "rb") as h:
            md = pq.ParquetFile(h).metadata
        start = 0
        for rg in range(md.num_row_groups):
            n = md.row_group(rg).num_rows
            out.append(Chunk(_hf(repo, f), n, rg, {"repo": repo, "file": f, "size": size, "start": start, **meta}))
            start += n
    return out


DOWNLOAD_MAX = 4 << 30
_open_file: dict = {}


def read_chunk(ch: Chunk, columns: list[str] | None) -> list[dict]:
    """Rows of a parquet row group. The file is downloaded once (many small range requests are
    slow), kept open for the next row group, and deleted when the next file starts."""
    import tempfile
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    if ch.path not in _open_file:
        for h, _, local in _open_file.values():
            h.close()
            if local:
                Path(local).unlink(missing_ok=True)
        _open_file.clear()
        local = None
        if ch.meta.get("size", DOWNLOAD_MAX + 1) <= DOWNLOAD_MAX:
            local = hf_hub_download(ch.meta["repo"], ch.meta["file"], repo_type="dataset", revision=REV.get(ch.meta["repo"]),
                                    local_dir=Path(tempfile.gettempdir()) / "nary-prepare")
            h = open(local, "rb")
        else:
            h = HfFileSystem().open(ch.path, "rb", block_size=32 << 20)
        _open_file[ch.path] = (h, pq.ParquetFile(h), local)
    return _open_file[ch.path][1].read_row_group(ch.rg, columns=columns).to_pylist()


def read_tar(ch: Chunk) -> list[dict]:
    from huggingface_hub import HfFileSystem
    rows: dict[str, dict] = {}
    with HfFileSystem().open(ch.path, "rb", block_size=8 << 20) as h, tarfile.open(fileobj=h, mode="r|") as tf:
        for m in tf:
            key, _, ext = m.name.rpartition(".")
            rows.setdefault(key, {"key": key})[ext] = tf.extractfile(m).read()
    return list(rows.values())


def _split(split_fn, meta, row) -> str:
    if split_fn is None:
        return "train"
    return split_fn(meta, row) if split_fn.__code__.co_argcount == 2 else split_fn(meta)


def line_rows(text_col: str, id_fn=None, split_fn=None):
    """Adapter for sources that are already one line per row: image + text column."""
    def lines(row, meta, ctx):
        im = row["image"]
        return [Line(id_fn(row, meta) if id_fn else (im.get("path") or f"{meta['file']}:{meta['row']}"),
                     row[text_col], _split(split_fn, meta, row),
                     open_image(im["bytes"]), im["bytes"])]
    return lines


def _chanrith_chunks():
    files = hub_files("Chanrith123333/khmer_english_ocr_image_line", r"data/(train|val)-\d+\.parquet")
    train = [f for f in files if "/train-" in f]
    pick = sorted(random.Random(0).sample(train, 100))
    return (parquet_chunks("Chanrith123333/khmer_english_ocr_image_line", pick)
            + parquet_chunks("Chanrith123333/khmer_english_ocr_image_line", [f for f in files if "/val-" in f], split="val"))


def _newspaper_chunks():
    ch = parquet_chunks("jonny122/khmer-newspaper-layout-dataset", ["data.parquet"])
    random.Random(0).shuffle(ch)
    return ch


FADED = re.compile(r"_dark_.*_extreme_")


def newspaper_lines(row, meta, ctx):
    page = open_image(row["image"]["bytes"])
    lm = json.loads(row["labelme_annotations"])
    sx, sy = page.width / lm.get("imageWidth", page.width), page.height / lm.get("imageHeight", page.height)
    out = []
    for i, s in enumerate(lm["shapes"]):
        text = (s.get("attributes") or {}).get("text_content") or s.get("description") or ""
        lid = f"{row['config_id']}:{meta['row']}:{i}"
        split = "val" if stable_val(f"{row['config_id']}:{meta['row']}", 5) else "train"
        if FADED.search(row["config_id"]):
            out.append(Line(lid, text, split, drop="faded page (dark + extreme)")); continue
        if not text.strip():
            out.append(Line(lid, "", drop="no text in shape")); continue
        img, why = crop_quad(page, np.float32(s["points"]) * [sx, sy])
        out.append(Line(lid, text, split, image=img, drop=why))
    return out


def khmerst_lines(row, meta, ctx):
    pid = f"{meta['base'] + meta['row']:05d}"
    split = ctx["splits"]["khmerst"].get(pid)
    photo = open_image(row["image"]["bytes"])
    ann = row["annotations"]
    out = []
    for i, (poly, text) in enumerate(zip(ann["polygons"], ann["texts"])):
        img, why = crop_quad(photo, np.float32(poly).reshape(-1, 2)) if split != "test" else (None, None)
        out.append(Line(f"{pid}:{i}", text, split or "missing", img, drop=why))
    return out


def wild_khmer_lines(row, meta, ctx):
    pid = f"{meta['part']}-{meta['row']:05d}"
    split = "test" if meta["part"] == "test" else ctx["splits"]["wild_khmer"].get(pid, "train")
    photo = open_image(row["image"]["bytes"], exif=True)
    stored = Image.open(io.BytesIO(row["image"]["bytes"])).size
    out = []
    for i, r in enumerate(json.loads(row["text"])["regions"]):
        img, why = crop_box(photo, *wild_box(r["bbox_2d"], *stored)) if split != "test" else (None, None)
        out.append(Line(f"{pid}:{i}", r.get("label", ""), split, img, drop=why))
    return out


def _thareah_chunks(parts=("train", "validation")):
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download("Thareah/khmer-handwriting", repo_type="dataset", revision=REV["Thareah/khmer-handwriting"],
                                    allow_patterns=[f"{p}/*" for p in parts]))
    return [Chunk(str(folder / p / "metadata.jsonl"), sum(1 for _ in open(folder / p / "metadata.jsonl", encoding="utf-8")),
                  meta={"part": p}) for p in parts]


def thareah_read(ch: Chunk, columns=None) -> list[dict]:
    folder = Path(ch.path).parent
    rows = [json.loads(line) for line in open(ch.path, encoding="utf-8") if line.strip()]
    for r in rows:
        r["bytes"] = (folder / r["file_name"]).read_bytes()
    return rows


def thareah_lines(row, meta, ctx):
    lid = f"{meta['part']}/{row['file_name']}"
    split = ctx["splits"]["thareah"].get(lid, "missing")
    return [Line(lid, row["text"], split, open_image(row["bytes"]), row["bytes"])]


def soyvitou_hw_lines(row, meta, ctx):
    lid = f"{Path(meta['file']).stem}-{meta['row']:05d}"
    return [Line(lid, row["text"], ctx["splits"]["soyvitou_hw"].get(lid, "missing"),
                 open_image(row["image"]["bytes"]), row["image"]["bytes"])]


def pixel_hash(img: Image.Image) -> str:
    """Same picture, whatever the file encoding."""
    g = img.convert("L")
    return hashlib.sha1(f"{g.width}x{g.height}".encode() + g.tobytes()).hexdigest()


def stable_val(key: str, per_thousand: int) -> bool:
    """A fixed, seed-free choice of validation items: the same key always gets the same answer."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 1000 < per_thousand


def textbook_lines(id_col: str, text_col: str):
    def lines(row, meta, ctx):
        lid = row["image"]["path"] if id_col == "image.path" else row[id_col]
        split = "val" if textbook_page(lid) in ctx["textbook_val"] else "train"
        text, why = textbook_label(row[text_col])
        img = open_image(row["image"]["bytes"])
        if (lid, pixel_hash(img)) in ctx.get("text_book_lines", ()):
            why = "corrected copy in khmer-text-book"
        return [Line(lid, text or row[text_col], split, img, row["image"]["bytes"], drop=why)]
    return lines


def math_v2_lines(row, meta, ctx):
    """krotreaksmey/khmer-math-textbook_v2: image + label, one line per row. Most image names are the
    khmer-text-book ids (vinheasamathG12-000004.png): their page decides the split, as for
    khmer-text-book, so splits/textbook_val.txt pages stay validation in both. The newer crop_NNNNNN
    names restart in every file and have no page: 2% of them (by file + name) are validation. The id
    is file stem + name. LaTeX follows the khmer-text-book rules, and a line whose text is already
    in khmer-text-book is dropped (same MoEYS books; the text-book copy is the checked one)."""
    im = row["image"]
    name = im.get("path") or str(meta["row"])
    lid = f"{Path(meta['file']).stem}/{name}"
    text, why = textbook_label(row["label"])
    if why is None and normalize(text) in ctx.get("text_book_texts", ()):
        why = "same text in khmer-text-book"
    if re.match(r"crop_\d+\.\w+$", name):
        split = "val" if stable_val(lid, 20) else "train"
    else:
        split = "val" if textbook_page(name) in ctx["textbook_val"] else "train"
    return [Line(lid, text if text is not None else row["label"], split, open_image(im["bytes"]), im["bytes"], drop=why)]


def text_book_texts() -> dict:
    """Normalized text of every khmer-text-book line (train and val), from its collected labels:
    data/labels/text_book.jsonl.gz, or labels/ in the private shards repo."""
    p = ROOT / "data/labels/text_book.jsonl.gz"
    if not p.exists():
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(PUSH_REPO, "labels/text_book.jsonl.gz", repo_type="dataset"))
    with gzip.open(p, "rt", encoding="utf-8") as f:
        texts = {normalize(json.loads(line)["text"]) for line in f}
    print(f"khmer-text-book: {len(texts):,} distinct texts to skip")
    return {"text_book_texts": texts}


def nary_synth_lines(row, meta, ctx):
    js = json.loads(row["json"])
    return [Line(row["key"], js["text"], meta["split"], open_image(row["webp"]), row["webp"])]


def _rendered_chunks(repo: str):
    """A khmer-renderer line set packed by make_shards.py (tar shards + manifest.json) on the Hub."""
    def chunks():
        from huggingface_hub import hf_hub_download
        man = json.load(open(hf_hub_download(repo, "manifest.json", repo_type="dataset"), encoding="utf-8"))
        return [Chunk(_hf(repo, s["file"]), s["lines"], meta={"split": "val" if s["split"] == "val" else "train"})
                for s in sorted(man["shards"], key=lambda s: s["file"])]
    return chunks


_nary_synth_chunks = _rendered_chunks("Nary-ocr/nary-synth")


@dataclass
class Source:
    repo: str
    modality: str
    chunks: object
    lines: object
    read: object = read_chunk
    columns: list | None = None
    max_lines: int | None = None
    cap_copies: int | None = None
    ctx: object = None
    text_leak: bool = True
    no_push: str | None = None   # why this source must never be uploaded (its terms), if so


EDUDOC_PSEUDO = Path(os.environ.get("NARY_EDUDOC_PSEUDO", ROOT / "data" / "pseudo" / "edudoc"))


def _local_parquet_chunks(folder: Path, **meta):
    def chunks():
        import pyarrow.parquet as pq
        files = sorted(Path(folder).glob("part-*.parquet"))
        if not files:
            raise SystemExit(f"no part-*.parquet in {folder}: run scripts/pseudo_edudoc.py first")
        out = []
        for f in files:
            md, start = pq.ParquetFile(f).metadata, 0
            for rg in range(md.num_row_groups):
                n = md.row_group(rg).num_rows
                out.append(Chunk(str(f), n, rg, {"repo": "local", "file": f.name, "start": start, **meta}))
                start += n
        return out
    return chunks


def read_local_chunk(ch: Chunk, columns: list[str] | None) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.ParquetFile(ch.path).read_row_group(ch.rg, columns=columns).to_pylist()


HARD_PAGES = Path(os.environ.get("NARY_HARD_PAGES", Path.home() / "Downloads" / "nary-datasets"))


def _page_chunks(folder: str, size: int = 40):
    """A rendered page set (labels.jsonl + images/) in SET/val and SET/train; one row = one page, its lines are cut
    out as the page reader does. val comes first, so a cap on the training lines cannot cut it off."""
    def chunks():
        out = []
        for split in ("val", "train"):
            p = HARD_PAGES / folder / split / "labels.jsonl"
            if not p.exists():
                raise SystemExit(f"{p} not found: set NARY_HARD_PAGES to the folder that holds {folder}")
            n = sum(1 for _ in open(p, encoding="utf-8"))
            out += [Chunk(str(p), min(size, n - i), meta={"split": split, "start": i}) for i in range(0, n, size)]
        return out
    return chunks


def read_pages(ch: Chunk, columns=None) -> list[dict]:
    from itertools import islice
    root = str(Path(ch.path).parent)
    with open(ch.path, encoding="utf-8") as f:
        return [{"row": s, "root": root} for s in islice(f, ch.meta["start"], ch.meta["start"] + ch.n)]


def page_lines(hand: bool):
    """Lines of a rendered page; hand: only the handwritten ones. `ignore` lines (unreadable, struck out) are dropped."""
    def lines(row, meta, ctx):
        page = json.loads(row["row"])
        img, out = Image.open(Path(row["root"]) / page["image"]).convert("L"), []
        for ln in page["lines"]:
            if hand and not ln.get("hand"):
                continue
            lid = f"{meta['split']}/{page['key']}:{ln['id']}"
            if ln.get("ignore"):
                out.append(Line(lid, ln.get("text") or "", meta["split"], drop="not readable (ignore)")); continue
            crop, why = crop_quad(img, ln["polygon"])
            out.append(Line(lid, ln["text"], meta["split"], image=crop, drop=why))
        return out
    return lines


def _pq(repo, pattern, **meta):
    return lambda: parquet_chunks(repo, hub_files(repo, pattern), **meta)


SOURCES = {
    "chanrith": Source("Chanrith123333/khmer_english_ocr_image_line", "print", _chanrith_chunks,
                       line_rows("text", split_fn=lambda m: m.get("split", "train"))),
    "nary_synth": Source("Nary-ocr/nary-synth", "print", _nary_synth_chunks, nary_synth_lines,
                         read=lambda ch, cols: read_tar(ch), cap_copies=100),
    # fill-in lines with dot leaders (khmer-renderer render.py --mix leader=1); labels keep every dot,
    # train with data.leaders: collapse
    "nary_leaders": Source("Nary-ocr/nary-leaders", "print", _rendered_chunks("Nary-ocr/nary-leaders"), nary_synth_lines,
                           read=lambda ch, cols: read_tar(ch), cap_copies=20),
    # Retrain D (v0.3): fill-in lines rendered again after the OdorMeanChey fix (its "." and ":" drew
    # nothing, so dots were in the label and not in the picture), and maths / sign lines with the 175
    # new units (render.py --mix worksheet=6,symbols=4); both need vocab/vocab_d.json
    "nary_leaders2": Source("Nary-ocr/nary-leaders2", "print", _rendered_chunks("Nary-ocr/nary-leaders2"), nary_synth_lines,
                            read=lambda ch, cols: read_tar(ch), cap_copies=20),
    "nary_math": Source("Nary-ocr/nary-math", "print", _rendered_chunks("Nary-ocr/nary-math"), nary_synth_lines,
                        read=lambda ch, cols: read_tar(ch), cap_copies=20),
    # Retrain E (v0.4): lines of damaged pages and handwritten fill-ins, cut from page sets 1 and 2 of khmer-renderer
    "nary_damage": Source("khmer-renderer damage.py (local pages)", "print", _page_chunks("1-damaged-pages"), page_lines(False),
                          read=read_pages, max_lines=110_000, cap_copies=20),
    "nary_hand": Source("khmer-renderer handfill.py (local pages)", "handwriting", _page_chunks("2-handwritten-fill-ins"),
                        page_lines(True), read=read_pages, cap_copies=30),
    "khmersynthetic1m": Source("SoyVitou/KhmerSynthetic1M", "print", _pq("SoyVitou/KhmerSynthetic1M", r"data/train-.*\.parquet"),
                               line_rows("label", id_fn=lambda r, m: str(r["id"]),
                                         split_fn=lambda m, r: "val" if stable_val(str(r["id"]), 2) else "train")),
    "newspaper": Source("jonny122/khmer-newspaper-layout-dataset", "print", _newspaper_chunks, newspaper_lines,
                        columns=["config_id", "image", "labelme_annotations"], max_lines=300_000),
    "kimkosal": Source("KimkosalYon/khmer-ocr-200k-siemreap-arial", "print",
                       _pq("KimkosalYon/khmer-ocr-200k-siemreap-arial", r"data/train-.*\.parquet"), line_rows("text"),
                       columns=["image", "text"]),
    "lazygreed": Source("LazyGreed/khmer_img2txt_200K", "print", _pq("LazyGreed/khmer_img2txt_200K", r"(train|val)\.parquet"),
                        line_rows("text")),
    "sokheng": Source("Sokheng/khmer-synthetic-ocr-v1-100k", "print",
                      _pq("Sokheng/khmer-synthetic-ocr-v1-100k", r"data/.*\.parquet"), line_rows("text")),
    "soyvitou_printed": Source("SoyVitou/62k-images-khmer-printed-dataset", "print",
                               _pq("SoyVitou/62k-images-khmer-printed-dataset", r"\w+set\.parquet"),
                               line_rows("text", id_fn=lambda r, m: f"{Path(m['file']).stem}-{m['row']:05d}")),
    "text_book": Source("krotreaksmey/khmer-text-book", "print",
                        _pq("krotreaksmey/khmer-text-book", r"[a-z0-9_]+/(train|test)-.*\.parquet"),
                        textbook_lines("image_id", "text"), columns=["image", "text", "image_id"], cap_copies=20),
    "math_textbook_v2": Source("krotreaksmey/khmer-math-textbook_v2", "print",
                               _pq("krotreaksmey/khmer-math-textbook_v2", r"data/train-.*\.parquet"), math_v2_lines,
                               columns=["image", "label"], cap_copies=20, ctx=text_book_texts),
    "khmerst": Source("KrorngAI/KhmerST", "scene", lambda: _with_base(_pq("KrorngAI/KhmerST", r"data/train-.*\.parquet")()),
                      khmerst_lines),
    "wild_khmer": Source("vichetkao/wild_khmer", "scene",
                         _pq("vichetkao/wild_khmer", r"data/wild_khmer_train\.parquet", part="train"), wild_khmer_lines),
    "thareah": Source("Thareah/khmer-handwriting", "handwriting", _thareah_chunks, thareah_lines, read=thareah_read),
    "edudoc_pseudo": Source("CADT-IDRI/KhmerEduDoc (pseudo-labelled lines, local)", "print",
                            _local_parquet_chunks(EDUDOC_PSEUDO),
                            line_rows("text", id_fn=lambda r, m: r["id"], split_fn=lambda m, r: r["split"]),
                            read=read_local_chunk, columns=["id", "split", "image", "text"],
                            no_push="KhmerEduDoc's terms forbid re-uploading its pages or transcripts: keep these "
                                    "shards on your own disks"),
    "soyvitou_hw": Source("SoyVitou/khmer-handwritten-dataset-4.2k", "handwriting",
                          _pq("SoyVitou/khmer-handwritten-dataset-4.2k", r"\w+set\.parquet"), soyvitou_hw_lines),
}


EXCLUDED = {
    "math_textbook": "krotreaksmey/khmer-math-textbook is not used: about 30% of checked labels were wrong, and "
                     "its lines shared with khmer-text-book have corrected labels there (decided 2026-12-12). "
                     "Its re-labelled successor is the math_textbook_v2 source.",
}


SYNTHETIC = ("chanrith", "nary_synth", "nary_leaders", "nary_leaders2", "nary_math", "nary_damage", "nary_hand", "khmersynthetic1m", "newspaper", "kimkosal", "lazygreed", "sokheng",
             "soyvitou_printed")
for _k in SYNTHETIC:
    SOURCES[_k].text_leak = False


def _with_base(chunks: list[Chunk]) -> list[Chunk]:
    """Global row number of each file's first row (KhmerST photo ids count across files)."""
    base, seen = 0, {}
    for ch in chunks:
        f = ch.meta["file"]
        if f not in seen:
            seen[f] = base
            base += sum(c.n for c in chunks if c.meta["file"] == f)
        ch.meta["base"] = seen[f]
    return chunks


def load_splits() -> dict:
    out = {"khmerst": {}, "thareah": {}, "soyvitou_hw": {}, "wild_khmer": {}}
    for name in out:
        for split in ("train", "val", "test"):
            p = SPLITS_DIR / f"{name}_{split}.txt"
            if p.exists():
                out[name].update(dict.fromkeys(p.read_text(encoding="utf-8").split(), split))
    return out


def leak_paths() -> list[Path]:
    from nary.hashes import hash_files
    paths = hash_files(SPLITS_DIR)
    if not any(p.name == "khob_hashes.tsv" for p in paths):
        paths += [p for p in [ROOT / "data/khob/khob_hashes.tsv"] if p.exists()]
    if not any("khob" in p.name for p in paths):
        raise SystemExit("no KHOB leak index: expected splits/khob_hashes.tsv")
    return paths


W: dict = {}


def init_worker(leak: list[str], ctx: dict) -> None:
    W["drop_samples"] = ctx.pop("drop_samples", False)
    W["leak"] = LeakIndex(leak)
    W["allowed"] = allowed_chars()           # fallback set + Retrain D units (vocab/vocab_d.json)
    W["ctx"] = {"splits": load_splits(), "textbook_val": set(_read_ids("textbook_val")), **ctx}


def _read_ids(name: str) -> list[str]:
    p = SPLITS_DIR / f"{name}.txt"
    return p.read_text(encoding="utf-8").split() if p.exists() else []


def finish(ln: Line, text_leak: bool = True) -> dict:
    """Apply the shared rules to one line: a drop reason, or the encoded sample. A test run
    (W["drop_samples"]) also returns a small picture of each dropped line, for review."""
    r = _finish(ln, text_leak)
    if "drop" in r and W.get("drop_samples"):
        r["label"] = ln.text[:300]
        if ln.image is not None and min(ln.image.size) >= 4:
            r["thumb"] = _webp(ln.image)
    return r


def _webp(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    w = max(1, round(img.width * HEIGHT / img.height))
    img.convert("L").resize((w, HEIGHT), Image.LANCZOS).save(buf, "WEBP", quality=90, method=4)
    return buf.getvalue()


def _finish(ln: Line, text_leak: bool) -> dict:
    r = {"id": ln.id, "split": ln.split}
    if ln.drop:
        return {**r, "drop": ln.drop}
    if ln.split == "test":
        return {**r, "drop": "locked test split"}
    if ln.split == "missing":
        return {**r, "drop": "not in any split file"}
    if "\n" in ln.text.strip():
        return {**r, "drop": "multi-line label"}
    text = normalize(ln.text)
    if not text:
        return {**r, "drop": "empty label"}
    if bad := set(text) - W["allowed"]:
        return {**r, "drop": "characters outside vocab", "chars": "".join(sorted(bad))}
    if ln.image is None or min(ln.image.size) < 4:
        return {**r, "drop": "tiny crop"}
    if hit := W["leak"].check(ln.image, ln.raw, text if text_leak else None):
        return {**r, "drop": f"leak ({hit[0].split('<')[0]})", "leak": f"{hit[0]} {hit[1]}", "text": text}
    w = max(1, round(ln.image.width * HEIGHT / ln.image.height))
    if w > MAX_WIDTH:
        return {**r, "drop": f"wider than {MAX_WIDTH} px at {HEIGHT} px high"}
    return {**r, "text": text, "webp": _webp(ln.image), "width": w}


def process_row(task) -> list[dict]:
    name, row, meta = task
    try:
        lines = SOURCES[name].lines(row, meta, W["ctx"])
    except Exception as e:
        return [{"id": f"row {meta['row']}", "split": "?", "drop": f"unreadable record ({type(e).__name__})",
                 "text": str(e)[:200]}]
    return [finish(ln, SOURCES[name].text_leak) for ln in lines]


def write_shard(path: Path, samples: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tf:
        for s in samples:
            for ext, data in (("webp", s["webp"]), ("json", json.dumps(s["json"], ensure_ascii=False).encode())):
                ti = tarfile.TarInfo(f"{s['json']['key']}.{ext}"); ti.size = len(data); ti.mtime = 0
                tf.addfile(ti, io.BytesIO(data))
    os.replace(tmp, path)


def ensure_private(api, repo: str = PUSH_REPO) -> None:
    """Create the dataset repo as private if missing; refuse any repo that is not private."""
    from huggingface_hub.utils import RepositoryNotFoundError
    try:
        info = api.repo_info(repo, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type="dataset", private=True)
        info = api.repo_info(repo, repo_type="dataset")
    if not getattr(info, "private", False):
        raise SystemExit(f"{repo} is not private: refusing to push")


def push(api, name: str, files: list[Path]) -> None:
    from huggingface_hub import CommitOperationAdd
    ensure_private(api)
    api.create_commit(PUSH_REPO, repo_type="dataset", commit_message=f"{name}: {len(files)} files",
                      operations=[CommitOperationAdd(f"{name}/{f.name}", str(f)) for f in files])


def contact_sheet(odir: Path, name: str, n: int = 60) -> None:
    rnd, pick, seen, webp = random.Random(0), [], 0, {}
    for shard in sorted(odir.glob("*.tar")):
        with tarfile.open(shard, "r|") as tf:
            for m in tf:
                data = tf.extractfile(m).read()
                if m.name.endswith(".webp"):
                    webp = {m.name[:-5]: data}
                    continue
                j = json.loads(data)
                seen += 1
                slot = len(pick) if len(pick) < n else rnd.randrange(seen)
                if slot < n:
                    item = (shard.name, j, webp.get(j["key"], b""))
                    pick.append(item) if slot == len(pick) else pick.__setitem__(slot, item)
    samples = range(seen)
    rows = "".join(
        f'<tr><td>{html.escape(j["key"])}<br><small>{j["split"]} · {html.escape(str(j["id"]))}</small></td>'
        f'<td><img src="data:image/webp;base64,{base64.b64encode(b).decode()}"><div class="t">{html.escape(j["text"])}</div></td></tr>'
        for _, j, b in pick)
    (odir / "contact_sheet.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{name}</title><style>body{{font-family:sans-serif;margin:12px}}"
        f"td{{border-bottom:1px solid #ddd;padding:4px;vertical-align:top;font-size:12px}}img{{max-width:900px;border:1px solid #ccc}}"
        f".t{{font-size:20px;font-family:'Khmer OS','Noto Sans Khmer','Khmer Sangam MN',sans-serif}}</style>"
        f"<h2>{name}: {len(pick)} random lines of {len(samples)}</h2><table>{rows}</table>", encoding="utf-8")


def dropped_sheet(odir: Path, name: str, samples: dict) -> None:
    """Up to 10 dropped lines per reason, with their pictures (test runs only)."""
    parts = []
    for reason, rows in samples.items():
        parts.append(f"<h3>{html.escape(reason)} ({len(rows)} shown)</h3><table>")
        parts += [f'<tr><td>{html.escape(i)}<br><small>{html.escape(x)}</small></td><td>'
                  + (f'<img src="data:image/webp;base64,{b}">' if b else "<i>no picture</i>")
                  + f'<div class="t">{html.escape(t)}</div></td></tr>' for i, t, x, b in rows]
        parts.append("</table>")
    (odir / "dropped.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{name} dropped</title><style>body{{font-family:sans-serif;margin:12px}}"
        f"td{{border-bottom:1px solid #ddd;padding:4px;vertical-align:top;font-size:12px}}img{{max-width:900px;border:1px solid #ccc}}"
        f".t{{font-size:18px;white-space:pre-wrap;font-family:'Khmer OS','Noto Sans Khmer','Khmer Sangam MN',sans-serif}}</style>"
        f"<h2>{name}: dropped lines</h2>{''.join(parts)}", encoding="utf-8")


def write_report(odir: Path, name: str, st: dict, seconds: float) -> None:
    src = SOURCES[name]
    rep = {"source": name, "repo": src.repo, "modality": src.modality, "lines_in": st["lines_in"],
           "lines_out": st["lines_out"], "dropped": dict(Counter(st["dropped"]).most_common()),
           "examples": st["examples"], "shards": st["shards"], "next_row": st["row"], "seconds": round(seconds),
           "leak_index_lines": st.get("leak_index", {})}
    (odir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# {name} ({src.repo})", "", f"lines in: {st['lines_in']:,}  ",
          "lines out: " + ", ".join(f"{k} {v:,}" for k, v in st["lines_out"].items()) + "  ",
          "leak indexes: " + ", ".join(f"{k} {v:,}" for k, v in st.get("leak_index", {}).items()), "",
          "| drop reason | lines | example |", "| --- | --- | --- |"]
    md += [f"| {k} | {v:,} | {html.escape(st['examples'].get(k, ''))[:120]} |" for k, v in rep["dropped"].items()]
    (odir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run(name: str, out: Path, limit: int | None = None, do_push: bool = False, workers: int | None = None,
        restart: bool = False) -> dict:
    src = SOURCES[name]
    odir = out / name
    odir.mkdir(parents=True, exist_ok=True)
    state_path = odir / "state.json"
    if restart:
        state_path.unlink(missing_ok=True)
    api = None
    if do_push and src.no_push:
        raise SystemExit(f"--push refused for {name}: {src.no_push}")
    if do_push:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(); ensure_private(api)
        if not state_path.exists() and not restart:
            try:
                state_path.write_bytes(Path(hf_hub_download(PUSH_REPO, f"{name}/state.json", repo_type="dataset")).read_bytes())
                print("resuming from the state on the Hub")
            except Exception:
                pass
    st = json.loads(state_path.read_text()) if state_path.exists() else {
        "row": 0, "lines_in": 0, "lines_out": {"train": 0, "val": 0}, "dropped": {}, "examples": {},
        "shards": {"train": 0, "val": 0}, "seen": {}, "done": False, "unpushed": []}
    if st["done"] and not sum(st["lines_out"].values()):
        print(f"{name}: the saved state is a finished run with no lines (the source was empty then): starting again")
        st = {"row": 0, "lines_in": 0, "lines_out": {"train": 0, "val": 0}, "dropped": {}, "examples": {},
              "shards": {"train": 0, "val": 0}, "seen": {}, "done": False, "unpushed": []}
    if st["done"]:
        print(f"{name}: already done ({st['lines_out']}); --restart to prepare it again"); return st
    global DOWNLOAD_MAX
    if limit:
        DOWNLOAD_MAX = 0
    ctx = {**(src.ctx() if src.ctx else {}), "drop_samples": bool(limit)}
    leak = [str(p) for p in leak_paths()]
    chunks = src.chunks()
    total = sum(c.n for c in chunks)
    st["leak_index"] = {Path(p).name: len(LeakIndex([p])) for p in leak}
    print(f"{name}: {len(chunks)} chunks, {total:,} rows; starting at row {st['row']:,}; "
          f"{sum(st['leak_index'].values()):,} test lines in the leak indexes")

    def batches():
        """Tasks one chunk at a time, from the resume row on."""
        r = 0
        for ch in chunks:
            if r + ch.n <= st["row"]:
                r += ch.n; continue
            yield [(name, row, {**ch.meta, "row": ch.meta.get("start", 0) + i, "global": r + i})
                   for i, row in enumerate(src.read(ch, src.columns)) if r + i >= st["row"]]
            r += ch.n

    def results():
        """(global row, line results) in order; the next chunk is read while workers run this one
        (Pool.imap would read the whole dataset ahead into memory)."""
        if pool is None:
            for b in batches():
                yield from ((t[2]["global"], process_row(t)) for t in b)
            return
        pending = None
        for b in batches():
            job = pool.map_async(process_row, b, chunksize=max(1, len(b) // (4 * (workers or os.cpu_count()))))
            if pending:
                yield from zip((t[2]["global"] for t in pending[0]), pending[1].get())
            pending = (b, job)
        if pending:
            yield from zip((t[2]["global"] for t in pending[0]), pending[1].get())

    buffers = {"train": [], "val": []}
    t0, last = time.time(), time.time()

    def checkpoint(next_row: int, final: bool = False) -> None:
        for split, buf in buffers.items():
            if buf:
                path = odir / f"{split}-{st['shards'][split]:06d}.tar"
                write_shard(path, buf); st["shards"][split] += 1; st["unpushed"].append(path.name)
                buffers[split] = []
        st["row"], st["done"] = next_row, final
        state_path.write_text(json.dumps(st, ensure_ascii=False))
        if api and (final or len(st["unpushed"]) >= PUSH_EVERY):
            write_report(odir, name, st, time.time() - t0)
            if final:
                contact_sheet(odir, name)
            files, st["unpushed"] = st["unpushed"], []
            state_path.write_text(json.dumps(st, ensure_ascii=False))
            try:
                push(api, name, [odir / f for f in files] + [state_path, odir / "report.json", odir / "report.md"]
                     + ([odir / "contact_sheet.html"] if final else []))
            except BaseException:
                st["unpushed"] = files + st["unpushed"]
                state_path.write_text(json.dumps(st, ensure_ascii=False))
                raise

    pool = None
    if workers == 0:
        init_worker(leak, ctx)
    else:
        pool = Pool(workers or os.cpu_count(), init_worker, (leak, ctx))
    row = st["row"] - 1
    stop = False
    try:
        for row, res in results():
            for sub, r in enumerate(res):
                st["lines_in"] += 1
                if "drop" not in r and r["split"] == "val" and st["lines_out"]["val"] >= VAL_CAP:
                    r["drop"] = f"val beyond {VAL_CAP:,} lines"
                if "drop" not in r and src.cap_copies:
                    h = hashlib.sha1(r["text"].encode()).hexdigest()[:16]
                    if st["seen"].get(h, 0) >= src.cap_copies:
                        r["drop"] = f"text seen {src.cap_copies} times already"
                    else:
                        st["seen"][h] = st["seen"].get(h, 0) + 1
                if "drop" in r:
                    st["dropped"][r["drop"]] = st["dropped"].get(r["drop"], 0) + 1
                    st["examples"].setdefault(r["drop"], f"{r['id']} {r.get('leak', '')} {r.get('chars', '')} {r.get('text', '')}".strip())
                    kept = st.setdefault("drop_samples", {}).setdefault(r["drop"], [])
                    if "label" in r and len(kept) < 10:
                        kept.append([r["id"], r["label"], r.get("leak", "") + " " + r.get("chars", ""),
                                     base64.b64encode(r.get("thumb", b"")).decode()])
                else:
                    key = f"{name}_{row:09d}_{sub:04d}"
                    buffers[r["split"]].append({"webp": r["webp"], "json": {
                        "key": key, "text": r["text"], "source": src.repo, "id": r["id"], "modality": src.modality,
                        "split": r["split"], "width": r["width"], "clusters": len(clusters(r["text"]))}})
                    st["lines_out"][r["split"]] += 1
                if limit and st["lines_in"] >= limit:
                    stop = True; break
                if src.max_lines and st["lines_out"]["train"] >= src.max_lines:
                    stop = True; break
            if stop:
                break
            if len(buffers["train"]) >= SHARD_LINES:
                checkpoint(row + 1)
            if time.time() - last > 30:
                last = time.time(); el = last - t0
                print(f"  row {row + 1:,}/{total:,}  in {st['lines_in']:,}  out {st['lines_out']}  "
                      f"{(st['lines_in']) / el:,.0f} lines/s", flush=True)
    finally:
        if pool:
            pool.terminate()
        for h, _, local in _open_file.values():
            h.close()
            if local:
                Path(local).unlink(missing_ok=True)
        _open_file.clear()
    checkpoint(row + 1, final=not limit and (not stop or bool(src.max_lines)))
    write_report(odir, name, st, time.time() - t0)
    contact_sheet(odir, name)
    if st.get("drop_samples"):
        dropped_sheet(odir, name, st["drop_samples"])
    print(f"{name}: in {st['lines_in']:,}, out {st['lines_out']}, dropped {sum(st['dropped'].values()):,} -> {odir}")
    return st


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(SOURCES) + list(EXCLUDED), help="short name (see --list)")
    ap.add_argument("--out", type=Path, default=Path("data/shards"))
    ap.add_argument("--limit", type=int, default=None, help="stop after N input lines (a test run)")
    ap.add_argument("--push", action="store_true", help=f"upload to the private dataset {PUSH_REPO}")
    ap.add_argument("--workers", type=int, default=None, help="processes (0: none, for debugging)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--restart", action="store_true", help="ignore the saved state (local and on the Hub) and start again")
    a = ap.parse_args()
    if a.list or not a.source:
        for k, s in SOURCES.items():
            print(f"{k:18s} {s.modality:12s} {s.repo}")
        return
    if a.source in EXCLUDED:
        raise SystemExit(EXCLUDED[a.source])
    run(a.source, a.out, a.limit, a.push, a.workers, a.restart)


if __name__ == "__main__":
    main()
