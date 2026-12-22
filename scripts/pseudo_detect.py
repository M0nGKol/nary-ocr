"""Self-label the unlabelled text in partly labelled photo folders (detector data, v0.2.3).

KhmerST and wild_khmer box only some of the text in a photo. The partial-label loss then only
learns near the boxed lines. This adds the detector's own confident boxes that lie away from every
labelled box (transcribed or not), so more of each photo teaches "text here":

    python scripts/pseudo_detect.py data/detect/khmerst data/detect/wild_khmer \
        --detector outputs/onnx_hub/detect_small/onnx/detect.onnx

Use the document detector (detect_small): detect_photo learned from the partial labels that
unlabelled English next to Khmer is background, so it rarely boxes it (checked on 30 wild_khmer
photos, 18 Dec 2026).

Each folder's labels.jsonl is rewritten in place (the original is kept as labels.orig.jsonl, and a
rerun starts again from it). Added lines: {"polygon", "text": "", "pseudo": true, "ignore": false}.
Only for training folders: never run it on dev or test pages.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MIN_SCORE = 0.8       # mean probability inside the box
MAX_OVERLAP = 0.05    # share of the new box covered by any labelled box (dilated by NEAR heights)
NEAR = 0.1            # labelled boxes are grown by this many line heights before the overlap test
MIN_HEIGHT = 8        # px on the stored photo

_det = None


def _init(detector: str, long_side: int) -> None:
    global _det
    from nary.detect.infer import Detector
    _det = Detector(detector, long_side, threads=1)


def _mask(shape, polys, grow: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        p = np.asarray(p, np.float32).reshape(-1, 2)
        h = max(1.0, float(np.ptp(p[:, 1])))
        rect = cv2.minAreaRect(p)
        (cx, cy), (rw, rh), ang = rect
        g = grow * min(h, max(1.0, min(rw, rh)))
        box = cv2.boxPoints(((cx, cy), (rw + 2 * g, rh + 2 * g), ang))
        cv2.fillPoly(m, [np.round(box).astype(np.int32)], 1)
    return m


def new_lines(gray: np.ndarray, labelled: list, found: list, min_score: float = MIN_SCORE,
              max_overlap: float = MAX_OVERLAP) -> list[dict]:
    """Detected boxes that are confident, big enough and away from every labelled box."""
    H, W = gray.shape[:2]
    taken = _mask((H, W), labelled, NEAR)
    out = []
    for q, score in found:
        q = np.asarray(q, np.float32).reshape(-1, 2)
        if score < min_score or float(np.ptp(q[:, 1])) < MIN_HEIGHT and float(np.ptp(q[:, 0])) < MIN_HEIGHT:
            continue
        own = _mask((H, W), [q], 0.0)
        area = int(own.sum())
        if not area or int((own & taken).sum()) / area > max_overlap:
            continue
        out.append({"polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in q],
                    "text": "", "pseudo": True, "ignore": False})
        taken |= own                       # no two pseudo boxes on the same spot
    return out


def _page(args) -> tuple[dict, int]:
    folder, row = args
    gray = cv2.imread(str(Path(folder) / row["image"]), cv2.IMREAD_GRAYSCALE)
    if gray is None or not row.get("partial"):
        return row, 0
    labelled = [x["polygon"] for x in row["lines"] if not x.get("pseudo")]
    add = new_lines(gray, labelled, _det(gray))
    row = dict(row, lines=[x for x in row["lines"] if not x.get("pseudo")] + add)
    return row, len(add)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--long-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=None, help="first N photos per folder (smoke tests)")
    a = ap.parse_args(argv)
    for folder in a.folders:
        src, orig = folder / "labels.jsonl", folder / "labels.orig.jsonl"
        if not orig.exists():
            shutil.copy(src, orig)
        rows = [json.loads(x) for x in open(orig, encoding="utf-8") if x.strip()]
        if a.limit:
            rows = rows[: a.limit]
        added = pages = 0
        with Pool(a.workers, _init, (a.detector, a.long_side)) as pool, open(src, "w", encoding="utf-8") as f:
            for i, (row, n) in enumerate(pool.imap(_page, [(str(folder), r) for r in rows], chunksize=4)):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                added += n
                pages += n > 0
                if (i + 1) % 500 == 0:
                    print(f"  {folder.name}: {i + 1}/{len(rows)} photos, {added} boxes added", flush=True)
        print(f"{folder.name}: {len(rows)} photos, {added} boxes added on {pages} of them", flush=True)


if __name__ == "__main__":
    main()
