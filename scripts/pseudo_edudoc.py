"""Real training lines from KhmerEduDoc pages (pseudo-labels; Phase 1, retrain C).

    python scripts/pseudo_edudoc.py --shards 0-9 --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \\
        --model outputs/onnx/phase2_aug_small --out data/pseudo/edudoc --workers 3

KhmerEduDoc (CADT-IDRI, gated, CC BY-NC 4.0) has real scanned Khmer pages with one transcript per
page (written by Gemini, joined by paragraph) and no line boxes. For each page:
  1. the page reader finds and reads its lines: detector -> reading order -> line reader;
  2. the predicted lines, joined, are aligned with the transcript character by character
     (Levenshtein opcodes, whitespace kept, the transcript's line breaks removed), and each
     predicted line gets the stretch of transcript text aligned with it;
  3. a line is kept when that stretch says the same as what the reader read, spaces aside
     (CER without whitespace <= --max-cer, default 0), on a page that aligned well (page CER <=
     --max-page-cer). The label is the transcript text, with its spacing.
Why only exact agreement: in a checked pilot (100 pages, 16 Dec 2026), where the two disagreed by
a few characters the reader was often the one that matched the image: Gemini changed place names
(ពោន -> ពោធ, ខ្សាយ -> ខ្សោយ), a decree number (១៩២ -> ២១៥) and spellings (អាគូស្ទីក -> អាកូស្ទីក).
Its text is not a safe label where the reader disagrees. Agreeing lines (about 3 in 4 of the
aligned ones) still give real scans, fonts and print quality the reader has not trained on.
Pages with LaTeX maths or HTML tables, and every page of a book that is in the KhmerEduDoc dev or
test sets (data/pages/khmeredudoc_*.jsonl), are skipped.

Output: --out/part-*.parquet, one row per kept line: id, book_id, page, split (1% of books go to
val), image (straightened grey crop with 10% padding, JPEG), text (transcript), pred, cer; plus
summary.json. prepare_datasets.py --source edudoc_pseudo turns them into training shards.

The dataset's terms forbid redistribution: keep these files on your own disks (Mac, Colab, your
Drive). Never push them to the Hub; prepare_datasets.py refuses --push for this source.
Models trained on them are non-commercial (CC BY-NC 4.0), like the dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_pages import EDUDOC, EDUDOC_REV, clean_transcript, has_math  # noqa: E402

TRAIN_FILES = 160
MIN_HEIGHT = 12
W: dict = {}


def _stable(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def held_out_books() -> set[str]:
    books = set()
    for p in (ROOT / "data" / "pages").glob("khmeredudoc_*.jsonl"):
        with open(p, encoding="utf-8") as f:
            books.update(b for line in f if line.strip() and (b := json.loads(line).get("book_id")))
    return books


def align_lines(preds: list[str], transcript: str) -> list[str]:
    """For each predicted line, the transcript text aligned with it (see module docstring)."""
    import Levenshtein
    P = "".join(preds)
    T = re.sub(r"\s*\n\s*", "", transcript)
    # t_at[i]: transcript position aligned with the start of P[i]; t_at[len(P)]: the end
    t_at = np.zeros(len(P) + 1, np.int64)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(P, T):
        if tag in ("equal", "replace"):
            n = i2 - i1
            t_at[i1:i2] = j1 + np.minimum(np.arange(n) * (j2 - j1) // max(n, 1), max(j2 - j1 - 1, 0))
        elif tag == "delete":
            t_at[i1:i2] = j1
        # insert: transcript text with nothing read against it; it joins the line before it
    t_at[len(P)] = len(T)
    out, a = [], 0
    for k, s in enumerate(preds):
        b = a + len(s)
        start = 0 if k == 0 else int(t_at[a])
        end = len(T) if k == len(preds) - 1 else int(t_at[b])
        out.append(T[start:end].strip())
        a = b
    return out


def page_lines(gray: np.ndarray, transcript: str, max_cer: float, max_page_cer: float):
    from nary.detect.postprocess import reading_order
    from nary.evaluate import distance
    from nary.infer import to_height
    from predict_pages import straighten
    found = W["detector"](gray)
    order = reading_order([q for q, _ in found])
    crops, polys = [], []
    for i in order:
        c = straighten(gray, found[i][0])
        if c is None or c.shape[0] < MIN_HEIGHT * (1 + 2 * 0.1):
            continue
        crops.append(c)
        polys.append(found[i][0])
    if not crops:
        return [], None
    preds = W["reader"].read([to_height(c) for c in crops], "print")
    nospace = re.compile(r"\s+")
    page_cer = distance(nospace.sub("", "".join(preds)), nospace.sub("", transcript)) / max(1, len(nospace.sub("", transcript)))
    if page_cer > max_page_cer:
        return [], page_cer
    labels = align_lines(preds, transcript)
    keep = []
    for c, poly, pred, lab in zip(crops, polys, preds, labels):
        if len(lab) < 2:
            continue
        cer = distance(nospace.sub("", pred), nospace.sub("", lab)) / max(1, len(nospace.sub("", lab)))
        if cer <= max_cer:
            keep.append((c, poly, pred, lab, cer))
    return keep, page_cer


def init(detector: str, model: str, threads: int) -> None:
    from nary.detect.infer import Detector
    from nary.infer import Reader
    W["detector"] = Detector(detector, threads=threads)
    W["reader"] = Reader(model, threads=threads)


def work(task) -> dict:
    row_id, data, text, book, page, max_cer, max_page_cer = task
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    out = {"row": row_id, "lines": [], "page_cer": None}
    if gray is None:
        out["skip"] = "unreadable image"
        return out
    keep, page_cer = page_lines(gray, clean_transcript(text), max_cer, max_page_cer)
    out["page_cer"] = page_cer
    split = "val" if _stable(book or row_id) % 100 == 0 else "train"
    for k, (c, _, pred, lab, cer) in enumerate(keep):
        _, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out["lines"].append({"id": f"edudoc:{row_id}:{k:03d}", "book_id": book, "page": page, "split": split,
                             "image": {"bytes": buf.tobytes(), "path": f"{row_id}_{k:03d}.jpg"},
                             "text": lab, "pred": pred, "cer": round(cer, 4)})
    return out


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="0-9", help="train parquet files, e.g. 0-9 or 0,5,7 (of 160)")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--model", required=True, help="line reader ONNX folder")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "pseudo" / "edudoc")
    ap.add_argument("--max-cer", type=float, default=0.0, help="line CER without whitespace (0: exact agreement)")
    ap.add_argument("--max-page-cer", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=3, help="each worker holds a detector and a reader; 3 fit in 16 GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="pages per shard (a test run)")
    ap.add_argument("--keep-downloads", action="store_true",
                    help="keep the downloaded shards in the Hugging Face cache (default: delete each when done)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    held = held_out_books()
    if not held:
        print("warning: no data/pages/khmeredudoc_*.jsonl found; run prepare_pages.py --khmeredudoc first so "
              "the dev and test books are kept out of training")
    stats = {"pages": 0, "skipped": {}, "pages_kept": 0, "lines": 0, "val_lines": 0, "page_cer": []}
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.detector, a.model, a.threads)) as pool:
        for i in parse_range(a.shards):
            part = a.out / f"part-{i:05d}.parquet"
            if part.exists():
                print(f"{part.name} exists, skipped")
                continue
            name = f"data/train-{i:05d}-of-{TRAIN_FILES:05d}.parquet"
            if a.keep_downloads:
                local = hf_hub_download(EDUDOC, name, repo_type="dataset", revision=EDUDOC_REV)
            else:   # into the output folder, deleted once the shard is done (each is about 570 MB)
                local = hf_hub_download(EDUDOC, name, repo_type="dataset", revision=EDUDOC_REV,
                                        local_dir=a.out / "_download")
            pf = pq.ParquetFile(local)
            sent = [0]

            def shard_tasks(pf=pf, i=i, sent=sent):
                # a generator: pages go to the workers as they are read, so the main process never holds the
                # whole shard (about 570 MB of images) at once
                n = 0
                for b in pf.iter_batches(batch_size=16, columns=["image", "text", "book_id", "page"]):
                    for r in b.to_pylist():
                        rid = f"t{i:03d}r{n:05d}"
                        n += 1
                        text = r["text"] or ""
                        why = ("held-out book" if r.get("book_id") in held else "maths" if has_math(text)
                               else "table" if "<table" in text.lower() else "short transcript" if len(text) < 20
                               else None)
                        if why:
                            stats["skipped"][why] = stats["skipped"].get(why, 0) + 1
                            continue
                        sent[0] += 1
                        yield (rid, r["image"]["bytes"], text, r.get("book_id") or "", r.get("page"), a.max_cer,
                               a.max_page_cer)
                        if a.limit and sent[0] >= a.limit:
                            return

            rows = []
            for res in pool.imap_unordered(work, shard_tasks(), chunksize=1):
                stats["pages"] += 1
                if res.get("page_cer") is not None:
                    stats["page_cer"].append(res["page_cer"])
                if res["lines"]:
                    stats["pages_kept"] += 1
                rows += res["lines"]
            stats["lines"] += len(rows)
            stats["val_lines"] += sum(r["split"] == "val" for r in rows)
            if rows:
                pq.write_table(pa.Table.from_pylist(rows), part)
            if not a.keep_downloads:
                Path(local).unlink(missing_ok=True)
            print(f"shard {i}: {sent[0]} pages read, {len(rows)} lines kept "
                  f"({stats['lines']:,} total, {time.time() - t0:.0f} s)", flush=True)
    pc = np.array(stats.pop("page_cer") or [np.nan])
    stats["page_cer_median"] = round(float(np.nanmedian(pc)), 4)
    stats["settings"] = {k: v for k, v in vars(a).items() if k not in ("out",)}
    (a.out / "summary.json").write_text(json.dumps(stats, indent=1, default=str))
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
