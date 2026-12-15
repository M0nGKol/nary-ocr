"""Final validation scores of each run, side by side, from the CSV logs.

    python scripts/ablation_table.py [--logs outputs/logs] [--runs ablation_base ablation_a2_stride4 ...]
        [--hub Nary-ocr/nary-ocr-ckpt]

With --hub, a run with no local log uses the metrics.csv that training uploaded next to its checkpoint.

For each run: the last validation row of its newest log version (EMA weights), with the
difference to the first run listed, which should be the baseline.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def rows_with_val(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("val/cer")]


def from_hub(repo: str, run: str) -> dict | None:
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo, f"{run}/metrics.csv")
    except Exception:  # noqa: BLE001
        return None
    rows = rows_with_val(Path(path))
    return rows[-1] if rows else None


def last_val(run_dir: Path) -> dict | None:
    versions = sorted(run_dir.glob("version_*"), key=lambda p: int(p.name.split("_")[1]))
    for v in reversed(versions):
        path = v / "metrics.csv"
        if not path.exists():
            continue
        rows = rows_with_val(path)
        if rows:
            return rows[-1]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="outputs/logs")
    ap.add_argument("--runs", nargs="*", default=["ablation_base", "ablation_a2_stride4",
                                                  "ablation_a4_decoder", "ablation_a5_plain", "ablation_a6_decoder_lm"])
    ap.add_argument("--hub", default=None, help="checkpoint repo to read metrics.csv from when a run has no local log")
    a = ap.parse_args()
    results = {r: last_val(Path(a.logs) / r) or (from_hub(a.hub, r) if a.hub else None) for r in a.runs}
    sources = sorted({k[8:] for v in results.values() if v for k, x in v.items() if k.startswith("val/cer_") and x})
    cols = ["step", "val/cer", "val/cluster_er", "val/line_acc"] + [f"val/cer_{s}" for s in sources]
    print("| run | " + " | ".join(c.replace("val/", "") for c in cols) + " | CER vs first |")
    print("|---" * (len(cols) + 2) + "|")
    base = None
    for run, r in results.items():
        if not r:
            print(f"| {run} | " + " | ".join("-" for _ in cols) + " | not run |")
            continue
        cer = float(r["val/cer"])
        base = cer if base is None else base
        cells = [r.get("step", "")] + [f"{100 * float(r[c]):.2f}%" if r.get(c) else "-" for c in cols[1:]]
        print(f"| {run} | " + " | ".join(cells) + f" | {100 * (cer - base):+.2f} pts |")


if __name__ == "__main__":
    main()
