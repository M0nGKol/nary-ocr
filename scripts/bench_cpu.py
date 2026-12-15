"""CPU cost and accuracy of an exported ONNX model (python -m nary.export makes the folder).

    python scripts/bench_cpu.py --model outputs/onnx/bootstrap_tiny \
        --shards data/shards --sources newspaper wild_khmer --lines 1000

1. Latency: median milliseconds for one line (batch 1) at each width, for model.onnx and
   model.int8.onnx, with 1 thread and with all cores. Random pixels: speed does not depend on them.
2. Real lines (with --shards): the first --lines lines of each source, prepared like inference
   (nary.infer), read one at a time; lines per second, CER against the labels for float32 and
   int8, and how often int8 gives a different text from float32.
Results go to <model>/bench.json and print as a table.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def latency(reader, width: int, repeats: int) -> float:
    rng = np.random.default_rng(width)
    img = rng.integers(0, 256, (1, 48, width), dtype=np.uint8)
    w = np.array([width])
    reader.run(img, w)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        reader.run(img, w)
        times.append(time.perf_counter() - t)
    return 1000 * statistics.median(times)


def real_lines(shards: str, sources: list[str], n: int):
    from nary.data.shards import decode, list_shards, read_shard
    from nary.text import normalize
    out = []
    for src in sources:
        got = 0
        for path in list_shards(shards, src, "train"):
            for key, data, meta in read_shard(path):
                text = normalize(meta.get("text") or "")
                if not text:
                    continue
                out.append((src, decode(data), text))
                got += 1
                if got >= n:
                    break
            if got >= n:
                break
    return out


def main() -> None:
    from nary.evaluate import standard_cer
    from nary.infer import Reader
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[256, 512, 768, 1024, 1280])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0], help="0 = all cores")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--shards", default=None)
    ap.add_argument("--sources", nargs="+", default=["newspaper"])
    ap.add_argument("--lines", type=int, default=500, help="per source")
    ap.add_argument("--modality", default=None, help="default: scene for wild_khmer, print otherwise")
    a = ap.parse_args()
    d = Path(a.model)
    variants = [v for v in (False, True) if v is False or (d / "model.int8.onnx").exists()]
    res = {"model": str(d), "cores": os.cpu_count(), "latency_ms": {}, "real": {}}
    print(f"model {d}  ({os.cpu_count()} cores)\n")
    print("| model | threads | " + " | ".join(f"{w} px" for w in a.widths) + " |")
    print("|---|---|" + "---|" * len(a.widths))
    for int8 in variants:
        name = "int8" if int8 else "fp32"
        for th in a.threads:
            r = Reader(d, int8=int8, threads=th)
            ms = {w: latency(r, w, a.repeats) for w in a.widths}
            res["latency_ms"][f"{name}/threads={th or 'all'}"] = ms
            print(f"| {name} | {th or 'all'} | " + " | ".join(f"{v:.1f} ms" for v in ms.values()) + " |")
    if a.shards:
        lines = real_lines(a.shards, a.sources, a.lines)
        print(f"\n{len(lines)} real lines from {', '.join(a.sources)}, one at a time, all cores")
        texts = {}
        for int8 in variants:
            name = "int8" if int8 else "fp32"
            r = Reader(d, int8=int8, threads=0)
            preds, t0 = [], time.perf_counter()
            for src, img, _ in lines:
                mod = a.modality or ("scene" if src.startswith("wild") else "print")
                preds += r.read([img], mod if mod in r.modalities else "print")
            secs = time.perf_counter() - t0
            texts[name] = preds
            per = {s: standard_cer([p for p, l in zip(preds, lines) if l[0] == s],
                                   [l[2] for l in lines if l[0] == s]) for s in a.sources}
            res["real"][name] = {"lines_per_s": len(lines) / secs, "ms_per_line": 1000 * secs / len(lines),
                                 "cer": per}
            print(f"{name}: {len(lines) / secs:.0f} lines/s ({1000 * secs / len(lines):.1f} ms/line); CER "
                  + ", ".join(f"{s} {100 * c:.2f}%" for s, c in per.items()))
        if "int8" in texts:
            diff = sum(x != y for x, y in zip(texts["fp32"], texts["int8"])) / len(lines)
            res["real"]["int8_text_differs"] = diff
            print(f"int8 reads a different text than fp32 on {100 * diff:.1f}% of lines")
    (d / "bench.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {d / 'bench.json'}")


if __name__ == "__main__":
    main()
