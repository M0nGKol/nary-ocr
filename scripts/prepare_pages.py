"""Write page files (ground truth) for nary.pages: rendered dev pages and KHOB pages.

    python scripts/prepare_pages.py --rendered ~/Downloads/khmer-renderer/data/pages/dev_v1
    python scripts/prepare_pages.py --khob ~/Downloads/khob-dataset          # test set: release only
    python scripts/prepare_pages.py --khmeredudoc                             # needs access to the gated repo
    python scripts/prepare_pages.py --newspaper --khmerst                     # real-layout dev pages

Output: data/pages/<name>.jsonl, one page per line (format in nary.pages), image paths relative to this repo
(so the files work on any machine where the datasets sit next to nary-ocr, e.g. ../khob-dataset).
  dev_rendered  khmer-renderer render_pages.py pages: exact boxes and reading order; layout and
                style kept for breakdowns (--by layout style). Dev set: use it for decisions.
  khob_l1       KHOB Level 1, 15 government letters x 4 versions. Tasks 2-4 keep their boxes in
                task-1 coordinates, so each picture is registered to its task-1 page with
                prepare_khob.py's registration and the boxes are mapped onto it; pages that fail
                (or show a different letter) are left out, as for the line crops. Box order is the
                reading order. Lines with no visible text in the picture are marked "ignore".
  khob_l2       KHOB Level 2 scene photos (EXIF-rotated). Only some text is annotated: "partial",
                and the box order is not a reading order: "ordered": false.
  khmeredudoc_dev     CADT-IDRI/KhmerEduDoc (gated, CC BY-NC 4.0, non-commercial only, no redistribution):
                      real scanned Khmer textbook and book pages with one transcript per page, no
                      boxes ("text_only"). DEV_PAGES pages from the first validation shard, at most
                      one per book, chosen by a stable hash; pages with LaTeX maths or under 20
                      characters are left out. Transcripts are by Gemini (not checked by people).
  khmeredudoc_test_a  test_setA, 60 human-checked educational pages (10 with LaTeX: "math").
  khmeredudoc_test_b  test_setB, 100 human-checked older documents (1952-2003).
                      Both test sets are locked like KHOB: release only.
                      Dev pages listed in splits/khmeredudoc_dev_mismatch.txt (transcript of
                      another page) get "mismatch": true; report with --by mismatch.
                      Transcripts are cleaned for scoring: HTML tables become rows of cells,
                      Markdown emphasis and heading marks are removed; the page CER of text-only
                      pages ignores all whitespace (nary.pages), because the transcripts join a
                      paragraph's lines into one.
  newspaper_dev  jonny122/khmer-newspaper-layout-dataset (CC BY 4.0): newspaper layouts rendered with
                 many fonts and paper effects (tilt, deformation, photo backgrounds), not scans. The
                 pages prepare_datasets.py keeps for validation (0.5%, never trained on; the detector
                 never used this dataset; no article repeats on another page), faded pages left out.
                 Many pages box each word: words on one row are joined into lines (rotated box around
                 them, text from the article). Two-column pages are labelled row by row across both
                 columns, so their label order is not a reading order: "ordered": false, as for photos.
                 Breakdowns: --by columns effect style word_boxes.
  khmerst_dev    KrorngAI/KhmerST validation photos (MIT, splits/khmerst_val.txt): shop signs and
                 street photos, partly labelled ("partial"), no reading order.
  wild_khmer_dev vichetkao/wild_khmer validation photos (CC BY-NC 4.0, used with the author's
                 permission; splits/wild_khmer_val.txt, 450 of its train photos, never trained on
                 by the reader, and by the detector from v0.2.3 on): EXIF-rotated, long side at most
                 2048, axis-aligned boxes, partly labelled, no reading order. Second photo dev set.
Images stay on this machine (data/pages_src/<set>/). KhmerEduDoc's terms require it; the others are
just large.

KHOB is the locked test set: build its files any time, but score models on it only at release
(scripts/predict_pages.py refuses KHOB without --release).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import html
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pages"


def _khob_module():
    spec = importlib.util.spec_from_file_location("prepare_khob", ROOT / "scripts" / "prepare_khob.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel(path) -> str:
    """Image path relative to the repo root, so page files move between machines."""
    return os.path.relpath(Path(path).resolve(), ROOT)


def write(name: str, pages: list[dict]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pages)
    lines = sum(len(p["lines"]) for p in pages)
    ign = sum(bool(x.get("ignore")) for p in pages for x in p["lines"])
    print(f"{name}: {len(pages)} pages, {lines} lines ({ign} ignored) -> {path}")
    return path


def rendered(folder: Path) -> list[dict]:
    pages = []
    with open(folder / "labels.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        pages.append({"key": f"rendered-{r['key']}", "image": rel(folder / r["image"]), "set": "dev_rendered",
                      "width": r["width"], "height": r["height"], "partial": False, "ordered": True, "modality": "print",
                      "layout": r["layout"], "style": r["style"],
                      "lines": [{"polygon": x["polygon"], "text": x["text"], "order": x["order"], "role": x["role"]}
                                for x in r["lines"]]})
    return pages


def _blank(gray: np.ndarray, poly: np.ndarray, pad: int) -> bool:
    """No visible text inside the box (the KHOB blank-crop rule: grey range under 10)."""
    x0, y0 = np.maximum(poly.min(0).astype(int) - pad, 0)
    x1, y1 = poly.max(0).astype(int) + pad + 1
    crop = gray[y0:y1, x0:x1]
    return crop.size == 0 or int(crop.max()) - int(crop.min()) < 10


def khob(folder: Path) -> tuple[list[dict], list[dict], list[str]]:
    pk = _khob_module()
    l1, l2, excluded = [], [], []
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        for (sub, task), (level, kind) in pk.TASKS.items():
            for jf in sorted(glob.glob(f"{sub}/{task}/*.json")):
                stem = os.path.splitext(jf)[0]
                imgs = [p for p in glob.glob(stem + ".*") if not p.lower().endswith(".json")]
                if not imgs:
                    continue
                with open(jf, encoding="utf-8") as f:
                    d = json.load(f)
                im = pk.load(imgs[0])
                sx, sy = im.width / d["imageWidth"], im.height / d["imageHeight"]
                polys = [np.float32(s["points"]) * [sx, sy] for s in d["shapes"]]
                if level == "L1" and task != "task-1":
                    ref_json = f"{sub}/task-1/{os.path.basename(jf)}"
                    ref = pk.load(next(p for p in glob.glob(ref_json[:-5] + ".*") if not p.lower().endswith(".json")))
                    ref_polys = [np.float32(s["points"]) * [ref.width / d["imageWidth"], ref.height / d["imageHeight"]]
                                 for s in d["shapes"]]
                    H, why = pk.register(ref, im)
                    if H is not None and pk.line_match(ref, im, H, ref_polys) < pk.MIN_NCC:
                        H, why = None, why + " (the picture shows a different page)"
                    if H is None:
                        excluded.append(f"{level}-{kind}-{os.path.basename(stem)}: {why}")
                        continue
                    polys = [cv2.perspectiveTransform(p[None], H)[0] for p in ref_polys]
                gray = np.asarray(im.convert("L"))
                lines = [{"polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in p], "text": pk.clean(s["label"]),
                          "order": i, "ignore": _blank(gray, p, pk.PAD)}
                         for i, (s, p) in enumerate(zip(d["shapes"], polys))]
                page = {"key": f"khob-{level}-{kind}-{os.path.basename(stem)}", "image": rel(imgs[0]),
                        "set": f"khob_{level.lower()}", "task": kind, "width": im.width, "height": im.height,
                        "partial": level == "L2", "ordered": level == "L1",
                        "modality": "print" if level == "L1" else "scene", "lines": lines}
                (l1 if level == "L1" else l2).append(page)
            print(f"{level}-{kind}: done", flush=True)
    finally:
        os.chdir(cwd)
    return l1, l2, excluded


EDUDOC = "CADT-IDRI/KhmerEduDoc"
EDUDOC_REV = "3ef3a8ef7b31f97a06cafc6c0cb133904385c3c3"
DEV_PAGES = 300
_MD = re.compile(r"(\*\*|^#{1,6}\s+)", re.MULTILINE)
_TAG = re.compile(r"<[^>]+>")


def clean_transcript(text: str) -> str:
    """Page transcript -> plain text for scoring (tables as rows of cells, no Markdown marks)."""
    t = re.sub(r"</t[dh]>\s*", " ", text, flags=re.IGNORECASE)
    t = re.sub(r"</tr>|<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = html.unescape(_TAG.sub("", t))
    t = _MD.sub("", t)
    lines = [re.sub(r"[ \t]+", " ", x).strip() for x in t.split("\n")]
    return "\n".join(x for x in lines if x)


def has_math(text: str) -> bool:
    return bool(re.search(r"\\[(\[]|\$", text))


def _image_ext(data: bytes) -> str:
    return ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"


def _stable(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def mismatch_keys() -> set[str]:
    """Dev pages whose transcript belongs to another page (splits/khmeredudoc_dev_mismatch.txt)."""
    path = ROOT / "splits" / "khmeredudoc_dev_mismatch.txt"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.split()[0] for line in f if line.strip() and not line.startswith("#")}


def khmeredudoc(dev_pages: int = DEV_PAGES, out_root: Path | None = None) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out_root = out_root or ROOT / "data" / "pages_src" / "khmeredudoc"
    plan = {"khmeredudoc_dev": "data/validation-00000-of-00004.parquet",
            "khmeredudoc_test_a": "data/test_setA-00000-of-00001.parquet",
            "khmeredudoc_test_b": "data/test_setB-00000-of-00001.parquet"}
    sets = {}
    wrong = mismatch_keys()
    for name, fname in plan.items():
        table = pq.read_table(hf_hub_download(EDUDOC, fname, repo_type="dataset", revision=EDUDOC_REV))
        rows = table.to_pylist()
        if name == "khmeredudoc_dev":
            seen, pick = set(), []
            for i, r in sorted(enumerate(rows), key=lambda ir: _stable(f"{ir[1].get('book_id')}:{ir[1].get('page')}:{ir[0]}")):
                book = r.get("book_id") or f"row{i}"
                text = clean_transcript(r["text"] or "")
                if book in seen or has_math(r["text"] or "") or len(text) < 20:
                    continue
                seen.add(book)
                pick.append((i, r))
                if len(pick) >= dev_pages:
                    break
        else:
            pick = list(enumerate(rows))
        folder = out_root / name.split("_", 1)[1] / "images"
        folder.mkdir(parents=True, exist_ok=True)
        pages = []
        for i, r in pick:
            data = r["image"]["bytes"]
            key = f"edudoc-{name.split('_', 1)[1]}-{i:05d}"
            path = folder / (key + _image_ext(data))
            path.write_bytes(data)
            w, h = Image.open(io.BytesIO(data)).size
            page = {"key": key, "image": rel(path), "set": name, "width": w, "height": h, "modality": "print",
                    "text_only": True, "text": clean_transcript(r["text"] or ""), "lines": [],
                    "book_id": r.get("book_id") or "", "book_page": r.get("page"),
                    "math": has_math(r["text"] or ""), "table": "<table" in (r["text"] or "").lower()}
            if r.get("content_type"):
                page["content_type"] = r["content_type"]
            if name == "khmeredudoc_dev":
                page["mismatch"] = key in wrong
            pages.append(page)
        sets[name] = pages
    return sets


# --- real-layout dev pages: jonny122 newspaper pages and KhmerST photos ---------------------------
NEWSPAPER = "jonny122/khmer-newspaper-layout-dataset"
NEWSPAPER_VAL = 5            # per thousand: the same pages prepare_datasets.py keeps out of training (val)
NEWSPAPER_FADED = re.compile(r"_dark_.*_extreme_")
NEWSPAPER_EFFECTS = ("flat", "slight_tilt", "medium_tilt", "heavy_tilt", "extreme_deform")
KHMERST = "KrorngAI/KhmerST"
KHMERST_REV = "d0fde0cec36936ef1989379fe625bb8f4d31651e"
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))


def stable_val(key: str, per_thousand: int) -> bool:
    """prepare_datasets.stable_val: the same key always lands in the same split."""
    return _stable(key) % 1000 < per_thousand


def _quad(points) -> list[list[float]]:
    """Clockwise from top-left, rounded."""
    pts = np.float32(points).reshape(-1, 2)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                        # clockwise in image coordinates, starting at -pi
    start = int(np.argmin(pts.sum(1)))                # top-left
    pts = np.roll(pts, -start, axis=0)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def _body_text(words: list[str], body: str, start: int) -> tuple[str | None, int]:
    """The words of one line as written in the article (with its own spaces), found from `start`."""
    want = "".join(w.translate(_INVISIBLE).replace(" ", "") for w in words)
    if not want:
        return None, start
    chars = [(i, c) for i, c in enumerate(body) if not c.isspace()]
    flat = "".join(c for _, c in chars)
    k = flat.find(want, start)
    if k < 0:
        k = flat.find(want)
    if k < 0:
        return None, start
    a, b = chars[k][0], chars[k + len(want) - 1][0]
    return re.sub(r"\s+", " ", body[a:b + 1]).strip(), k + len(want)


def word_boxes(shapes: list[dict]) -> bool:
    """The page boxes words, not lines: most boxes are short (line boxes are long and thin)."""
    asp = [(np.ptp(np.float32(s["points"])[:, 0]) / max(np.ptp(np.float32(s["points"])[:, 1]), 1)) for s in shapes]
    return bool(asp) and float(np.median(asp)) < 4.0


def _gutters(shapes: list[dict], width: float, columns: int) -> list[float]:
    """x of the gap between text columns: the least-covered x in the middle of each column border."""
    if columns < 2:
        return []
    cover = np.zeros(int(width) + 1)
    for s in shapes:
        x0, x1 = np.float32(s["points"])[:, 0].min(), np.float32(s["points"])[:, 0].max()
        cover[max(int(x0), 0):int(x1) + 1] += 1
    out = []
    for k in range(1, columns):
        c = width * k / columns
        a, b = int(c - 0.1 * width), int(c + 0.1 * width)
        out.append(float(a + np.argmin(cover[a:b + 1])))
    return out


def merge_words(shapes: list[dict], body: str = "", width: float = 0, columns: int = 1) -> tuple[list[dict], int]:
    """Lines from labelled shapes in reading order. Many newspaper pages box each word (word_boxes), so
    on those pages words that follow each other on the same row, close together and not across a
    column gap, are joined into one line: box = smallest rotated rectangle around them, text = the
    same words in the article text (with the article's spaces), or the words joined without spaces
    when the article does not have them. Pages that box lines are kept as they are.
    Returns (lines, merged words)."""
    body = (body or "").translate(_INVISIBLE)
    words = word_boxes(shapes)
    gutters = _gutters(shapes, width, columns) if words else []
    groups: list[list[dict]] = []
    for s in shapes:
        pts = np.float32(s["points"])
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        w = {"pts": pts, "box": (x0, y0, x1, y1), "text": s["text"]}
        if groups:
            _, py0, px1, py1 = groups[-1][-1]["box"]
            h = min(y1 - y0, py1 - py0)
            overlap = min(y1, py1) - max(y0, py0)
            gap = x0 - px1
            crosses = any(px1 <= g <= x0 for g in gutters)
            if words and h > 0 and overlap >= 0.5 * h and -0.5 * h <= gap <= 1.5 * h and not crosses:
                groups[-1].append(w)
                continue
        groups.append([w])
    lines, merged, pos = [], 0, 0
    for g in groups:
        if len(g) == 1:
            poly, text = _quad(g[0]["pts"]), g[0]["text"].translate(_INVISIBLE)
        else:
            merged += len(g)
            poly = _quad(cv2.boxPoints(cv2.minAreaRect(np.concatenate([w["pts"] for w in g]))))
            found, pos = _body_text([w["text"] for w in g], body, pos)
            text = found if found is not None else "".join(w["text"].translate(_INVISIBLE).strip() for w in g)
        text = re.sub(r"\s+", " ", text).strip()
        lines.append({"polygon": poly, "text": text, "order": len(lines), "ignore": not text})
    return lines, merged


def newspaper_page(row: dict, index: int, folder: Path) -> dict:
    """One jonny122 page (rendered newspaper layouts with paper effects, CC BY 4.0)."""
    data = row["image"]["bytes"]
    im = Image.open(io.BytesIO(data))
    lm = json.loads(row["labelme_annotations"])
    sx, sy = im.width / lm.get("imageWidth", im.width), im.height / lm.get("imageHeight", im.height)
    shapes = []
    for i, s in enumerate(lm["shapes"]):
        att = s.get("attributes") or {}
        shapes.append({"points": np.float32(s["points"]) * [sx, sy], "text": att.get("text_content") or s.get("description") or "",
                       "order": att.get("reading_order", i)})
    shapes.sort(key=lambda s: s["order"])
    body = "\n".join(x for x in (row.get("article_title"), row.get("article_subtitle"), row.get("article_body")) if x)
    cols = int(row.get("column_count") or 1)
    lines, merged = merge_words(shapes, body, im.width, cols)
    cfg = row["config_id"]
    key = f"newspaper-{index:04d}"
    path = folder / (key + _image_ext(data))
    path.write_bytes(data)
    return {"key": key, "image": rel(path), "set": "newspaper_dev", "width": im.width, "height": im.height,
            "partial": False, "ordered": cols == 1, "modality": "print", "config_id": cfg,
            "style": row.get("style") or "", "columns": cols,
            "effect": next((e for e in NEWSPAPER_EFFECTS if f"_{e}_" in cfg + "_"), "other"),
            "word_boxes": merged > 0,
            # word boxes stay axis-aligned and drift off the text on tilted or bent pages, so lines
            # built from them only roughly fit there: read detection scores on these pages with care
            "approx_boxes": merged > 0 and not cfg.endswith("_flat_col1") and "_flat_" not in cfg,
            "lines": lines}


def newspaper(out_root: Path | None = None, workers: int = 16) -> list[dict]:
    """The validation pages of jonny122/khmer-newspaper-layout-dataset (one 40 GB file: only the row
    groups that hold them are read, about 95 MB each)."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfFileSystem
    path = f"datasets/{NEWSPAPER}/data.parquet"
    fs = HfFileSystem()                    # one instance: the file's size is looked up once, not per read
    md = pq.ParquetFile(fs.open(path, "rb", block_size=1 << 16)).metadata
    sizes = [md.row_group(g).num_rows for g in range(md.num_row_groups)]

    def read(g, columns):
        with fs.open(path, "rb", block_size=32 << 20 if "image" in columns else 1 << 16) as h:
            return pq.ParquetFile(h, metadata=md).read_row_group(g, columns=columns).to_pylist()

    with ThreadPoolExecutor(workers) as ex:
        ids = [r["config_id"] for rows in ex.map(lambda g: read(g, ["config_id"]), range(len(sizes))) for r in rows]
    val = [i for i, c in enumerate(ids) if stable_val(f"{c}:{i}", NEWSPAPER_VAL) and not NEWSPAPER_FADED.search(c)]
    folder = (out_root or ROOT / "data" / "pages_src" / "newspaper") / "images"
    folder.mkdir(parents=True, exist_ok=True)
    starts = np.cumsum([0] + sizes)
    cols = ["config_id", "image", "labelme_annotations", "column_count", "style",
            "article_title", "article_subtitle", "article_body"]

    def page(i):
        g = int(np.searchsorted(starts, i, side="right") - 1)
        return newspaper_page(read(g, cols)[i - starts[g]], i, folder)

    pages = []
    with ThreadPoolExecutor(min(workers, 8)) as ex:             # each read is one ~95 MB row group
        for n, p in enumerate(ex.map(page, val), 1):
            pages.append(p)
            print(f"  newspaper: {n}/{len(val)} pages", flush=True)
    return pages


def khmerst_page(row: dict, pid: str, folder: Path) -> dict:
    """One KhmerST photo (MIT): only some text is labelled and the label order is not a reading order.
    The picture is saved without EXIF, as the boxes were drawn on the stored pixels."""
    im = Image.open(io.BytesIO(row["image"]["bytes"]))
    im = im.convert("RGB") if im.mode != "RGB" else im
    key = f"khmerst-{pid}"
    path = folder / f"{key}.jpg"
    im.save(path, quality=95)
    ann = row["annotations"]
    lines = []
    for i, (poly, text) in enumerate(zip(ann["polygons"], ann["texts"])):
        text = re.sub(r"\s+", " ", (text or "").translate(_INVISIBLE)).strip()
        lines.append({"polygon": _quad(poly), "text": text, "order": i, "ignore": text in ("", "###")})
    return {"key": key, "image": rel(path), "set": "khmerst_dev", "width": im.width, "height": im.height,
            "partial": True, "ordered": False, "modality": "scene", "lines": lines}


def khmerst(out_root: Path | None = None) -> list[dict]:
    """The KhmerST validation photos (splits/khmerst_val.txt: row numbers across its train files).
    Each file is one 50-photo row group, so the files are downloaded one at a time and deleted."""
    import tempfile
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    want = set((ROOT / "splits" / "khmerst_val.txt").read_text(encoding="utf-8").split())
    files = sorted(f for f in HfApi().list_repo_files(KHMERST, repo_type="dataset", revision=KHMERST_REV)
                   if re.fullmatch(r"data/train-.*\.parquet", f))
    folder = (out_root or ROOT / "data" / "pages_src" / "khmerst") / "images"
    folder.mkdir(parents=True, exist_ok=True)
    pages, base = [], 0
    tmp = Path(tempfile.gettempdir()) / "nary-pages-khmerst"
    for f in files:
        local = hf_hub_download(KHMERST, f, repo_type="dataset", revision=KHMERST_REV, local_dir=tmp)
        table = pq.read_table(local, columns=["image", "annotations"])
        for i, row in enumerate(table.to_pylist()):
            pid = f"{base + i:05d}"
            if pid in want:
                pages.append(khmerst_page(row, pid, folder))
        base += table.num_rows
        del table
        Path(local).unlink(missing_ok=True)
        print(f"  khmerst: {f} done, {len(pages)} photos", flush=True)
    return pages


WILD_KHMER = "vichetkao/wild_khmer"
WILD_KHMER_REV = "ebc43cd1c4d56fb2d91432e9e4a5ce8507334020"


def wild_khmer_page(row: dict, pid: str, folder: Path, long_side: int = 2048) -> dict | None:
    from PIL import ImageOps
    raw = Image.open(io.BytesIO(row["image"]["bytes"]))
    stored = raw.size                               # boxes: 0-1000 of the stored size,
    photo = ImageOps.exif_transpose(raw)            # placed on the EXIF-rotated photo
    photo = photo.convert("RGB") if photo.mode != "RGB" else photo
    try:
        regions = json.loads(row["text"])["regions"]
    except (TypeError, ValueError, KeyError):
        return None
    s = min(1.0, long_side / max(photo.size))
    if s < 1.0:
        photo = photo.resize((max(1, round(photo.width * s)), max(1, round(photo.height * s))), Image.LANCZOS)
    lines = []
    for i, r in enumerate(regions):
        top, left, bottom, right = r["bbox_2d"]
        x0, y0 = left * stored[0] / 1000 * s, top * stored[1] / 1000 * s
        x1, y1 = right * stored[0] / 1000 * s, bottom * stored[1] / 1000 * s
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        text = re.sub(r"\s+", " ", (r.get("label") or "").translate(_INVISIBLE)).strip()
        lines.append({"polygon": [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
                                  [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]],
                      "text": text, "order": i, "ignore": text in ("", "###")})
    if not any(not x["ignore"] for x in lines):
        return None
    key = f"wild_khmer-{pid}"
    path = folder / f"{key}.jpg"
    photo.save(path, quality=95)
    return {"key": key, "image": rel(path), "set": "wild_khmer_dev", "width": photo.width, "height": photo.height,
            "partial": True, "ordered": False, "modality": "scene", "lines": lines}


def wild_khmer(parquet: Path | None = None, out_root: Path | None = None) -> list[dict]:
    """wild_khmer validation photos from its train file (8.3 GB; give --wild-parquet if it is already
    downloaded, e.g. by scripts/prepare_detect.py wild_khmer)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    want = set((ROOT / "splits" / "wild_khmer_val.txt").read_text(encoding="utf-8").split())
    if parquet is None:
        parquet = Path(hf_hub_download(WILD_KHMER, "data/wild_khmer_train.parquet", repo_type="dataset",
                                       revision=WILD_KHMER_REV))
    folder = (out_root or ROOT / "data" / "pages_src" / "wild_khmer") / "images"
    folder.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(parquet)
    pages, n = [], 0
    for g in range(pf.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        ids = [f"train-{n + i:05d}" for i in range(size)]
        if want.intersection(ids):
            for pid, row in zip(ids, pf.read_row_group(g, columns=["image", "text"]).to_pylist()):
                if pid in want:
                    page = wild_khmer_page(row, pid, folder)
                    if page:
                        pages.append(page)
        n += size
        print(f"  wild_khmer: row group {g + 1}/{pf.num_row_groups}, {len(pages)} photos", flush=True)
    return pages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rendered", type=Path, help="a render_pages.py output folder (labels.jsonl + images/)")
    ap.add_argument("--rendered-name", default="dev_rendered")
    ap.add_argument("--khob", type=Path, help="the unzipped KHOB folder (khob-level-1-edit/, level-2/)")
    ap.add_argument("--khmeredudoc", action="store_true", help="CADT-IDRI/KhmerEduDoc dev + test pages (gated)")
    ap.add_argument("--dev-pages", type=int, default=DEV_PAGES)
    ap.add_argument("--newspaper", action="store_true", help="jonny122 newspaper validation pages (about 4 GB read)")
    ap.add_argument("--khmerst", action="store_true", help="KhmerST validation photos (about 17 GB downloaded, one file at a time)")
    ap.add_argument("--wild-khmer", action="store_true", help="wild_khmer validation photos (8.3 GB file)")
    ap.add_argument("--wild-parquet", type=Path, help="an already downloaded data/wild_khmer_train.parquet")
    a = ap.parse_args()
    if not (a.rendered or a.khob or a.khmeredudoc or a.newspaper or a.khmerst or a.wild_khmer):
        ap.error("give --rendered, --khob, --khmeredudoc, --newspaper, --khmerst and/or --wild-khmer")
    if a.wild_khmer:
        write("wild_khmer_dev", wild_khmer(a.wild_parquet))
    if a.newspaper:
        write("newspaper_dev", newspaper())
    if a.khmerst:
        write("khmerst_dev", khmerst())
    if a.khmeredudoc:
        for name, pages in khmeredudoc(a.dev_pages).items():
            write(name, pages)
    if a.rendered:
        write(a.rendered_name, rendered(a.rendered.expanduser()))
    if a.khob:
        l1, l2, excluded = khob(a.khob.expanduser())
        write("khob_l1", l1)
        write("khob_l2", l2)
        for e in excluded:
            print("excluded", e)


if __name__ == "__main__":
    sys.exit(main())
