"""Score every training line of some sources with a trained model (the bootstrap step).

    python scripts/score_lines.py --ckpt Nary-ocr/nary-ocr-ckpt:bootstrap_tiny/last.ckpt \
        --sources chanrith newspaper wild_khmer --shard-root /content/data/shards --out /content/scores

For each line: greedy CTC reading, character error rate against the label, and confidence (mean
top probability over the frames that emit a character). Output: <out>/<source>.tsv.gz with
key, cer, confidence, label, prediction; scripts/make_keep_lists.py turns these into keep lists.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ")


def line_scores(logits: torch.Tensor, lengths: torch.Tensor, vocab, labels: list[str]):
    """-> list of (cer, confidence, prediction)"""
    from nary.evaluate import distance
    probs = logits.float().softmax(-1)
    top, ids = probs.max(-1)
    out = []
    for i, (k, label) in enumerate(zip(lengths.tolist(), labels)):
        row, conf = ids[i, :k], top[i, :k]
        emit = row != 0
        pred = vocab.ctc_decode(row.tolist())
        c = float(conf[emit].mean()) if emit.any() else 0.0
        out.append((distance(pred, label) / max(len(label), 1), c, pred))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="local .ckpt, or repo_id:path/in/repo.ckpt")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--shard-root", default="data/shards")
    ap.add_argument("--out", default="data/scores")
    ap.add_argument("--workers", default=None)
    ap.add_argument("--budget", type=int, default=12_582_912, help="pixels per batch")
    ap.add_argument("--raw", action="store_true", help="use the raw weights instead of the EMA")
    a = ap.parse_args()
    from nary.checkpoint import model_from_checkpoint
    from nary.data.shards import make_scan_loader
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg, vocab = model_from_checkpoint(a.ckpt, ema=not a.raw, map_location=dev)
    data = cfg.data
    data.batch_pixel_budget = a.budget
    loader = make_scan_loader(data, vocab, a.sources, "train", a.workers, root=a.shard_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: gzip.open(out / f"{s}.tsv.gz", "wt", encoding="utf-8") for s in a.sources}
    for f in files.values():
        f.write("key\tcer\tconfidence\tlabel\tprediction\n")
    n, stats, t0 = 0, defaultdict(lambda: [0, 0.0]), time.time()
    amp = torch.autocast(dev, dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.no_grad(), amp:
        for b in loader:
            x = (b["images"].to(dev).float() / 255.0) * 2 - 1
            o = model(x, b["modality"].to(dev), b["widths"].to(dev))
            for key, src, label, (cer, conf, pred) in zip(
                    b["keys"], b["sources"], b["texts"],
                    line_scores(o["ctc_logits"], o["ctc_lengths"], vocab, b["texts"])):
                label, pred = clean(label), clean(pred)
                files[src].write(f"{key}\t{cer:.4f}\t{conf:.4f}\t{label}\t{pred}\n")
                stats[src][0] += 1
                stats[src][1] += cer
            n += len(b["keys"])
            if n % 100_000 < len(b["keys"]):
                print(f"  {n:,} lines, {n / (time.time() - t0):.0f}/s", flush=True)
    for f in files.values():
        f.close()
    for s, (k, total) in sorted(stats.items()):
        print(f"{s}: {k:,} lines, mean CER {total / max(k, 1):.3f}")


if __name__ == "__main__":
    main()
