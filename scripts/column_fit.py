"""How well training labels fit the CTC frames of their line images, per source and width bucket.

    python scripts/column_fit.py --shard-root /content/data/shards [--stride 8] [--sources chanrith newspaper]

CTC needs at least (label ids + adjacent repeats) frames; a line gives ceil(width / stride) frames
after it is fitted to its bucket (squeezed at most 1.25x). The loader drops training lines that do
not fit, so this report shows how many lines each choice of stride loses, and how tight the rest
are: share of lines over 70% and 90% of their frames. Only the JSON labels are read (no images).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def labels(path: str):
    from nary.data.shards import open_shard
    with open_shard(path) as f, tarfile.open(fileobj=f, mode="r|") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".json"):
                j = json.loads(tf.extractfile(m).read())
                yield j.get("text") or "", int(j.get("width") or 0)


def fit(text: str, width: int, vocab, stride: int, buckets):
    from nary.data.shards import SQUEEZE, bucket_width, ctc_columns_needed
    ids = vocab.encode(text)
    if not ids or width <= 0:
        return None
    b = bucket_width(width, buckets, SQUEEZE)
    if b is None:
        return "too_wide", 0.0, buckets[-1]
    frames = math.ceil(min(width, b) / stride)
    need = ctc_columns_needed(ids)
    return ("no_fit" if need > frames else "fits"), need / frames, b


def main() -> None:
    from nary.data.shards import BUCKETS, list_shards
    from nary.vocab import Vocab
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-root", default="data/shards")
    ap.add_argument("--sources", nargs="*", default=None, help="default: every source folder")
    ap.add_argument("--stride", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--max-shards", type=int, default=0, help="per source, 0 = all")
    ap.add_argument("--vocab", default=str(ROOT / "vocab" / "vocab.json"))
    ap.add_argument("--out", default="outputs/column_fit.json")
    a = ap.parse_args()
    vocab = Vocab.load(a.vocab)
    root = a.shard_root
    sources = a.sources or sorted(p.name for p in Path(root).iterdir() if p.is_dir() and any(p.glob("train-*.tar")))
    report = {}
    for stride in a.stride:
        print(f"\n== output stride W/{stride}")
        print(f"{'source':18s} {'bucket':>6s} {'lines':>9s} {'no fit':>8s} {'>90%':>7s} {'>70%':>7s}")
        for src in sources:
            shards = list_shards(root, src, "train")
            if a.max_shards:
                shards = shards[: a.max_shards]
            rows = defaultdict(lambda: defaultdict(int))
            for path in shards:
                for text, width in labels(path):
                    r = fit(text, width, vocab, stride, BUCKETS)
                    if r is None:
                        continue
                    kind, ratio, b = r
                    for key in (b, "all"):
                        rows[key]["lines"] += 1
                        rows[key][kind] += 1
                        rows[key]["over90"] += kind == "fits" and ratio > 0.9
                        rows[key]["over70"] += kind == "fits" and ratio > 0.7
            report.setdefault(f"W/{stride}", {})[src] = {str(k): dict(v) for k, v in rows.items()}
            for key in sorted(rows, key=lambda k: (k == "all", k if k != "all" else 0)):
                v = rows[key]
                n = max(v["lines"], 1)
                lost = v["no_fit"] + v["too_wide"]
                print(f"{src:18s} {key!s:>6s} {v['lines']:9,d} {lost / n:8.2%} {v['over90'] / n:7.2%} {v['over70'] / n:7.2%}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nreport -> {a.out}")


if __name__ == "__main__":
    main()
