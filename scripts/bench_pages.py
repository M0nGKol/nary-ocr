"""Seconds per page for the page reader on this machine, split into detect / order / read.

    python scripts/bench_pages.py --model outputs/onnx/phase2_edudoc_small \
        --detector outputs/onnx_hub/detect_small/onnx/detect.int8.onnx \
        --pages data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl \
        --threads 1 0

Reports p50 / p95 seconds per page per page set and thread count (0 = all cores), with the share
of time in each step, and writes outputs/bench_pages.json. The first page of each run is a warm-up
and is not counted. Dev pages only.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def run(model: str, detector: str, files: list[str], threads: int, limit: int | None) -> dict:
    from nary.detect.postprocess import reading_order
    from nary.infer import to_height
    from nary.page import PageReader, straighten, to_gray
    from nary.pages import load_pages
    pr = PageReader(model, detector, threads=threads)
    out = {}
    for f in files:
        pages = list(load_pages(f).values())[: (limit or 10**9) + 1]
        rows = []
        for k, p in enumerate(pages):
            gray = to_gray(ROOT / p["image"])
            t0 = time.perf_counter()
            found = pr.detector(gray)
            t1 = time.perf_counter()
            order = reading_order([q for q, _ in found])
            t2 = time.perf_counter()
            crops = [c for c in (straighten(gray, found[i][0]) for i in order) if c is not None]
            pr.reader.read_scored([to_height(c) for c in crops], p.get("modality", "print")) if crops else None
            t3 = time.perf_counter()
            if k:                                       # page 0 warms up the sessions
                rows.append((t3 - t0, t1 - t0, t2 - t1, t3 - t2, len(crops), gray.shape))
        tot = np.array([r[0] for r in rows])
        parts = np.array([r[1:4] for r in rows]).sum(0)
        out[Path(f).stem] = {"pages": len(rows), "s_p50": round(float(np.median(tot)), 3),
                             "s_p95": round(float(np.percentile(tot, 95)), 3), "lines_per_page": round(float(np.mean([r[4] for r in rows])), 1),
                             "share": {"detect": round(float(parts[0] / parts.sum()), 3), "order": round(float(parts[1] / parts.sum()), 3),
                                       "read": round(float(parts[2] / parts.sum()), 3)},
                             "median_size": [int(np.median([r[5][1] for r in rows])), int(np.median([r[5][0] for r in rows]))]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--pages", nargs="+", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0])
    ap.add_argument("--limit", type=int, default=None, help="pages per file")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "bench_pages.json"))
    a = ap.parse_args()
    if any(Path(f).stem.startswith(("khob", "khmeredudoc_test")) for f in a.pages):
        raise SystemExit("test pages are not used for benchmarks")
    res = {"machine": f"{platform.system()} {platform.machine()} {platform.processor()}", "detector": a.detector,
           "model": a.model, "runs": {}}
    for th in a.threads:
        r = run(a.model, a.detector, a.pages, th, a.limit)
        res["runs"][f"threads={th or 'all'}"] = r
        for name, v in r.items():
            s = v["share"]
            print(f"threads={th or 'all':>3} {name:16s} {v['s_p50']:.2f} s/page (p95 {v['s_p95']:.2f}), "
                  f"{v['lines_per_page']:.0f} lines, {v['median_size'][0]}x{v['median_size'][1]} px; "
                  f"detect {s['detect']:.0%} order {s['order']:.0%} read {s['read']:.0%}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
