"""Read whole pages and score them with nary.pages.

    # best case: ground-truth boxes in ground-truth order, read by the line reader
    python scripts/predict_pages.py --oracle --model outputs/onnx/phase2_aug_small --pages data/pages/dev_rendered.jsonl
    # the same boxes cropped as a detector might (box jitter, fixed per line and seed)
    python scripts/predict_pages.py --oracle --jitter 0 --model outputs/onnx/phase2_aug_small --pages data/pages/dev_rendered.jsonl

Writes outputs/pages/<run>/<name>.jsonl (predicted pages) and <name>.summary.json / .md, where run is
oracle_<model>[_jitterN]. Each line is straightened from its 4-point polygon (other polygons: their
bounding box) with Nary's 10% margin, as scripts/prepare_datasets.py crops training lines, and read
with the page's modality (print, or scene for photos).

    # the page reader: detected lines in a first reading order (nary.detect)
    python scripts/predict_pages.py --detector outputs/onnx/detect_small/detect.onnx --model outputs/onnx/phase2_aug_small \
        --pages data/pages/dev_rendered.jsonl --by layout style

With --detector the run is det_<detector>_<model>; each predicted line carries the reader's confidence
(docs/CONFIDENCE.md) and its detector score ("box_score"). KHOB pages and the KhmerEduDoc test sets
are locked test pages: they are refused unless --release is given. Text-only pages (KhmerEduDoc) can only be read with --detector (there are no boxes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nary.page import PAD, order_quad, straighten  # noqa: E402,F401  (shared with nary.read_page)


def load_gray(path: str) -> np.ndarray:
    """EXIF-rotated, alpha flattened onto white, grey. Relative paths are from the repo root."""
    path = Path(path) if Path(path).is_absolute() else ROOT / path
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg
    return np.asarray(im.convert("L"))


def jitter(line48: np.ndarray, key: str, seed: int) -> np.ndarray:
    from nary.data.augment import _box_jitter
    s = int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:8], 16)
    return _box_jitter(line48, np.random.default_rng(s))


def oracle(reader, page: dict, seed: int | None) -> dict:
    from nary.infer import to_height
    t0 = time.perf_counter()
    gray = load_gray(page["image"])
    crops, keep = [], []
    for i, ln in enumerate(page["lines"]):
        c = straighten(gray, ln["polygon"])
        if c is None:
            continue
        c = to_height(c)
        if seed is not None:
            c = jitter(c, f"{page['key']}:{i}", seed)
        crops.append(c)
        keep.append(i)
    texts = reader.read(crops, page.get("modality", "print")) if crops else []
    lines = [{"polygon": page["lines"][i]["polygon"], "text": t, "order": page["lines"][i].get("order", i)}
             for i, t in zip(keep, texts)]
    return {"key": page["key"], "lines": lines, "seconds": round(time.perf_counter() - t0, 4)}


LOCKED = ("khob", "khmeredudoc_test")


def detected(detector, reader, page: dict, markers: bool = True, junk: bool = True, red: str | None = None,
             modality: str | None = None) -> dict:
    from nary.page import read_lines, red_for, to_gray
    t0 = time.perf_counter()
    red = red_for(modality or page.get("modality", "print"), red)
    if red != "keep":
        path = Path(page["image"]) if Path(page["image"]).is_absolute() else ROOT / page["image"]
        gray = to_gray(path, red=red)
    else:
        gray = load_gray(page["image"])
    found = read_lines(detector, reader, gray, modality or page.get("modality", "print"), markers=markers, junk=junk)
    lines = [{"polygon": np.round(ln["polygon"], 1).tolist(), "text": ln["text"], "order": rank,
              "confidence": ln["confidence"], "box_score": ln["box_score"]} for rank, ln in enumerate(found)]
    return {"key": page["key"], "lines": lines, "seconds": round(time.perf_counter() - t0, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", nargs="+", required=True, help="page files from scripts/prepare_pages.py")
    ap.add_argument("--model", required=True, help="an exported ONNX reader folder (nary.export)")
    ap.add_argument("--oracle", action="store_true", help="read the ground-truth boxes (the best case)")
    ap.add_argument("--detector", help="find the lines with this detector (.onnx or .ckpt, nary.detect)")
    ap.add_argument("--long-side", type=int, default=1024, help="detector input size (long side, px)")
    ap.add_argument("--jitter", type=int, default=None, metavar="SEED", help="re-crop each box as a detector might")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--release", action="store_true", help="allow the locked KHOB test pages")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "pages"))
    ap.add_argument("--by", nargs="*", default=["set"], help="breakdowns in the summary (e.g. layout style task)")
    ap.add_argument("--rescore", action="store_true", help="only score existing predictions again")
    ap.add_argument("--no-markers", action="store_true", help="do not join list markers to their line")
    ap.add_argument("--keep-junk", action="store_true", help="keep near-zero-confidence specks")
    ap.add_argument("--red", choices=["keep", "drop", "auto"], default=None,
                    help="drop: remove all red ink first; auto: only red stamp-like shapes "
                         "(default: per modality, nary.page.RED_DEFAULT)")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. nomarkers")
    ap.add_argument("--modality", default=None, help="read every page with this modality (e.g. auto) instead of its own")
    ap.add_argument("--dense", type=float, default=None,
                    help="one re-read threshold for every modality (default: nary.infer.DENSE per modality)")
    a = ap.parse_args()
    if a.oracle == bool(a.detector):
        raise SystemExit("give exactly one of --oracle or --detector")
    from nary.infer import Reader
    from nary.pages import load_pages

    reader = None if a.rescore else Reader(a.model, int8=not a.fp32, threads=a.threads, dense=a.dense)
    detector = None
    if a.detector:
        det_name = Path(a.detector).parent.name if a.detector.endswith(".onnx") else Path(a.detector).stem
        run = f"det_{det_name}_{Path(a.model).name}" + ("" if a.long_side == 1024 else f"_ls{a.long_side}")
        if not a.rescore:
            from nary.detect.infer import Detector
            detector = Detector(a.detector, a.long_side, threads=a.threads or None)
    else:
        run = f"oracle_{Path(a.model).name}" + (f"_jitter{a.jitter}" if a.jitter is not None else "")
    run += "_fp32" if a.fp32 else ""
    run += f"_{a.tag}" if a.tag else ""
    out_dir = Path(a.out_dir) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    for pages_path in a.pages:
        pages = load_pages(pages_path)
        if any(str(p.get("set", "")).startswith(LOCKED) for p in pages.values()) and not a.release:
            raise SystemExit(f"{pages_path} holds locked test pages (KHOB or KhmerEduDoc test sets): "
                             "score them only at release (--release)")
        if a.oracle and any(p.get("text_only") for p in pages.values()):
            print(f"skipping {pages_path}: text-only pages have no boxes to read (use --detector)")
            continue
        name = Path(pages_path).stem
        pred_path = out_dir / f"{name}.jsonl"
        if a.rescore:
            report(pages_path, pred_path, out_dir / name, a.by)
            continue
        t0 = time.time()
        with open(pred_path, "w", encoding="utf-8") as f:
            for n, page in enumerate(pages.values(), 1):
                pred = (detected(detector, reader, page, not a.no_markers, not a.keep_junk, a.red, a.modality) if detector
                        else oracle(reader, page, a.jitter))
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                if n % 25 == 0:
                    print(f"  {name}: {n}/{len(pages)} pages", flush=True)
        print(f"== {run} / {name} ({time.time() - t0:.0f} s)")
        report(pages_path, pred_path, out_dir / name, a.by)


def report(pages_path, pred_path, stem: Path, by: list[str]) -> None:
    """Summaries with leaders kept (the labels as written) and collapsed (fill-in dots as one)."""
    from nary.pages import evaluate, table
    md = []
    for leaders in ("keep", "collapse"):
        summary = evaluate(pages_path, pred_path, by[0] if by else None, leaders)
        for extra in by[1:]:
            summary.update({k: v for k, v in evaluate(pages_path, pred_path, extra, leaders).items() if k.startswith("by_")})
        Path(f"{stem}.summary.{leaders}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        md.append(f"leaders: {leaders}\n\n{table(summary)}\n")
    Path(f"{stem}.summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
