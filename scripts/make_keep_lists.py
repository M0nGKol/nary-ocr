"""Keep lists from bootstrap scores (scripts/score_lines.py): which training lines the loader uses.

    python scripts/make_keep_lists.py --scores data/scores --out data/keep [--push]

Every line is put in a stratum: label length in clusters (1-4, 5-14, 15-29, 30-49, 50+) times
rarity (0: only common clusters, 1: a cluster outside the 1,000 most frequent, 2: a cluster the
vocabulary spells with code points). Then:
- Selection (--select, default chanrith): lines with CER above --select-max-cer are dropped as
  clear errors; the --chanrith-lines kept lines are split over the strata in proportion to the
  whole source (quota left unused by a short stratum goes to the others), and inside each stratum
  the first copy of a text comes before repeats, then lower CER, then higher confidence. So the kept
  set has the same mix of long, short and rare lines as the source, instead of the easiest lines.
- Agreement filter (every other scored source): a line is kept when CER <= --filter-max-cer.
Writes <out>/<source>.txt.gz (keys), report.json, audit.md (kept vs dropped per stratum), and
<source>_dropped.tsv (300 random dropped lines with label and reading, to check by eye).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
csv.field_size_limit(1 << 24)

LENGTHS = [(1, 4), (5, 14), (15, 29), (30, 49), (50, 10**9)]
RARITY = ["common", "uncommon", "fallback"]


def length_bucket(n: int) -> str:
    for lo, hi in LENGTHS:
        if lo <= n <= hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    return "0"


class Strata:
    """Stratum of a label: length bucket x rarity, from the vocabulary's cluster counts."""

    def __init__(self, vocab_dir: Path, common: int = 1000):
        from nary.vocab import Vocab
        self.vocab = Vocab.load(vocab_dir / "vocab.json")
        ranks = {}
        with open(vocab_dir / "vocab_counts.tsv", encoding="utf-8") as f:
            for line in f:
                rank, c, _ = line.rstrip("\n").split("\t")
                ranks[c] = int(rank)
        self.ranks, self.common = ranks, common

    def __call__(self, label: str) -> tuple[str, str]:
        from nary.text import clusters, normalize
        cs = clusters(normalize(label))
        rarity = 0
        for c in cs:
            if len(c) > 1:
                if c not in self.vocab.index:
                    rarity = 2
                    break
                if self.ranks.get(c, 10**9) > self.common:
                    rarity = 1
        return length_bucket(len(cs)), RARITY[rarity]


def order(stratum) -> tuple:
    names = [length_bucket(lo) for lo, _ in LENGTHS]
    a, b = stratum
    return (names.index(a) if a in names else -1, a, RARITY.index(b) if b in RARITY else -1, b)


def rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            r["cer"], r["confidence"] = float(r["cer"]), float(r["confidence"])
            yield r


def quotas(target: int, total: Counter, available: dict) -> dict:
    """Split target over strata in proportion to total; a stratum short of lines gives its rest to the others."""
    out, open_ = {}, set(total)
    left = target
    while open_ and left > 0:
        weight = sum(total[s] for s in open_)
        share = {s: left * total[s] / weight for s in open_}
        full = {s for s in open_ if available.get(s, 0) <= share[s]}
        if not full:
            for s in open_:
                out[s] = out.get(s, 0) + share[s]
            break
        for s in full:
            out[s] = out.get(s, 0) + available.get(s, 0)
            left -= available.get(s, 0)
        open_ -= full
    return {s: round(v) for s, v in out.items()}


def select(path: Path, target: int, max_cer: float, strata):
    seen, total, by = Counter(), Counter(), defaultdict(list)
    dropped = []
    for r in rows(path):
        s = strata(r["label"])
        total[s] += 1
        rank = seen[r["label"]]
        seen[r["label"]] += 1
        if r["cer"] <= max_cer:
            by[s].append((rank, r["cer"], -r["confidence"], r["key"]))
        else:
            dropped.append(r)
    q = quotas(target, total, {s: len(v) for s, v in by.items()})
    keep, kept = [], Counter()
    for s, n in q.items():
        take = sorted(by[s])[:n]
        keep += [t[3] for t in take]
        kept[s] = len(take)
    keep = keep[:target]
    info = {"lines": sum(total.values()), "dropped_as_errors": len(dropped),
            "candidates": sum(len(v) for v in by.values()), "kept": len(keep),
            "rule": f"cer <= {max_cer}; {target:,} lines with per-stratum quotas"}
    strat = {f"{a} / {b}": {"all": total[(a, b)], "kept": kept[(a, b)]} for (a, b) in sorted(total, key=order)}
    return keep, dropped, info, strat


def agree(path: Path, max_cer: float, strata):
    keep, dropped, total, kept = [], [], Counter(), Counter()
    for r in rows(path):
        s = strata(r["label"])
        total[s] += 1
        if r["cer"] <= max_cer:
            keep.append(r["key"])
            kept[s] += 1
        else:
            dropped.append(r)
    info = {"lines": sum(total.values()), "kept": len(keep), "dropped": len(dropped),
            "rule": f"cer <= {max_cer}"}
    strat = {f"{a} / {b}": {"all": total[(a, b)], "kept": kept[(a, b)]} for (a, b) in sorted(total, key=order)}
    return keep, dropped, info, strat


def audit_md(report: dict) -> str:
    out = ["# Keep-list audit", "", "Kept share per stratum (label length in clusters / rarity). A good filter keeps",
           "roughly the same share everywhere; a much lower share for long or rare lines means it is",
           "throwing away hard lines rather than wrong ones.", ""]
    for name, r in report.items():
        info = r["info"]
        out += [f"## {name}", "", "`" + json.dumps(info, ensure_ascii=False) + "`", "",
                "| stratum | lines | kept | kept share |", "|---|---:|---:|---:|"]
        for s, v in r["strata"].items():
            share = v["kept"] / v["all"] if v["all"] else 0
            out.append(f"| {s} | {v['all']:,} | {v['kept']:,} | {share:.1%} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="data/scores")
    ap.add_argument("--out", default="data/keep")
    ap.add_argument("--select", nargs="*", default=["chanrith"])
    ap.add_argument("--chanrith-lines", type=int, default=3_000_000)
    ap.add_argument("--select-max-cer", type=float, default=0.25)
    ap.add_argument("--filter-max-cer", type=float, default=0.4)
    ap.add_argument("--vocab-dir", default=str(ROOT / "vocab"))
    ap.add_argument("--push", action="store_true", help="upload to keep/ in the private shards repo")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    strata = Strata(Path(a.vocab_dir))
    report = {}
    for path in sorted(Path(a.scores).glob("*.tsv.gz")):
        name = path.name.split(".")[0]
        if name in a.select:
            keep, dropped, info, strat = select(path, a.chanrith_lines, a.select_max_cer, strata)
        else:
            keep, dropped, info, strat = agree(path, a.filter_max_cer, strata)
        sample = random.Random(0).sample(dropped, min(300, len(dropped)))
        with open(out / f"{name}_dropped.tsv", "w", encoding="utf-8") as f:
            f.write("key\tcer\tconfidence\tlabel\tprediction\n")
            f.writelines(f"{r['key']}\t{r['cer']:.3f}\t{r['confidence']:.3f}\t{r['label']}\t{r['prediction']}\n"
                         for r in sorted(sample, key=lambda r: r["key"]))
        with gzip.open(out / f"{name}.txt.gz", "wt", encoding="utf-8") as g:
            g.write("\n".join(sorted(keep)) + "\n")
        report[name] = {"info": info, "strata": strat}
        print(f"{name}: {json.dumps(info)}")
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "audit.md").write_text(audit_md(report), encoding="utf-8")
    print(f"audit -> {out / 'audit.md'}")
    if a.push:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from huggingface_hub import CommitOperationAdd, HfApi
        from prepare_datasets import PUSH_REPO, ensure_private
        api = HfApi()
        ensure_private(api)
        files = sorted(p for p in out.iterdir() if p.is_file())
        api.create_commit(PUSH_REPO, repo_type="dataset", commit_message="keep lists from the bootstrap model",
                          operations=[CommitOperationAdd(f"keep/{p.name}", str(p)) for p in files])
        print(f"pushed {len(files)} files to {PUSH_REPO}/keep/")


if __name__ == "__main__":
    main()
