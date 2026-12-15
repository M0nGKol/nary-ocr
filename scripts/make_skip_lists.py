"""Keys over the identical-text cap, per source, for the data loader to skip.

    python scripts/make_skip_lists.py --labels data/labels --out splits/skip [--max-copies 100]

Reads labels/<source>.jsonl.gz (scripts/collect_labels.py), train split only, keeps the first
--max-copies lines of every identical text in file order and lists the rest. Same rule as the
vocabulary count, so both see the same lines.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--out", default="splits/skip")
    ap.add_argument("--max-copies", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(a.labels).glob("*.jsonl.gz")):
        name = path.name.split(".")[0]
        seen, skip = Counter(), []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("split", "train") != "train":
                    continue
                seen[r["text"]] += 1
                if seen[r["text"]] > a.max_copies:
                    skip.append(r["key"])
        dest = out / f"{name}.txt.gz"
        if skip:
            with gzip.open(dest, "wt", encoding="utf-8") as g:
                g.write("\n".join(skip) + "\n")
        elif dest.exists():
            dest.unlink()
        print(f"{name}: {len(skip):,} keys over the cap")


if __name__ == "__main__":
    main()
