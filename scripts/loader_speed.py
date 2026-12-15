"""Data-loader throughput alone (no model). Phase 1 needs at least 3,000 lines/s or the A100 waits.

    python scripts/loader_speed.py data=phase1 data_root=/content/data --seconds 120 [--workers 11]
    python scripts/loader_speed.py data=phase1 data.shard_root=hf://datasets/Nary-ocr/nary-train-shards

Hydra-style overrides (key=value) select the data config; prints lines/s, batches/s, the
bucket mix and the mean padding, every 10 s and at the end.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--workers", default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    from hydra import compose, initialize_config_dir
    from nary.data.shards import make_loader
    from nary.vocab import Vocab
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=a.overrides)
    vocab = Vocab.load(ROOT / cfg.vocab_path)
    loader = make_loader(cfg.data, vocab, "train", num_workers=a.workers)
    print(f"workers: {loader.num_workers}, shard_root: {cfg.data.shard_root}", flush=True)
    t0 = time.time()
    first = None
    lines = batches = pad = pixels = 0
    buckets: Counter = Counter()
    last = t0
    for batch in loader:
        now = time.time()
        if first is None:
            first, t0 = now - t0, now
            print(f"first batch after {first:.1f} s (worker start-up, shard opening)", flush=True)
        n = len(batch["keys"])
        W = batch["images"].shape[-1]
        lines, batches = lines + n, batches + 1
        buckets[W] += n
        pixels += n * W
        pad += int((W - batch["widths"]).sum())
        if now - last >= 10:
            print(f"{now - t0:6.0f} s  {lines / (now - t0):8.0f} lines/s  {batches / (now - t0):6.1f} batches/s",
                  flush=True)
            last = now
        if now - t0 >= a.seconds:
            break
    dt = max(time.time() - t0, 1e-9)
    print(f"\nlines/s: {lines / dt:.0f} ({lines:,} lines in {dt:.0f} s, after a {first or 0:.1f} s start-up)")
    print(f"mean lines per batch: {lines / max(batches, 1):.0f}; padding: {pad / max(pixels, 1):.1%} of pixels")
    print("bucket mix:", {k: f"{v / lines:.1%}" for k, v in sorted(buckets.items())})
    print("PASS" if lines / dt >= 3000 else "BELOW 3,000 lines/s: the A100 would wait for data")


if __name__ == "__main__":
    main()
