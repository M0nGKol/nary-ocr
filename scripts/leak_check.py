"""Audit: how much test-set text also appears in the training text (KHOB above all).

    python scripts/leak_check.py --corpus data/decoder_text data/labels [--out outputs/leak_check]

The build steps already drop exact leaks (training lines equal to a test line, decoder segments
that contain a whole test line). This check also catches partial ones: each test line of
splits/*_hashes.tsv is cut into 20-character pieces (every 10 characters, spaces removed), and a
test line counts as overlapping when at least half of its pieces occur somewhere in the corpus.
Lines under 20 characters are only checked for exact equality, because common short words occur
everywhere. Corpus files: *.txt.gz (one text per line) or *.jsonl.gz (a "text" field; only rows whose
"split" is train or val, since data/labels also lists each test set's own lines).
Writes summary.json, hits.tsv (test set, key, share of pieces found, exact, text) and
<set>_seen.txt (keys of lines counted as seen: an exact match of 20+ characters, or half the
pieces found); copied to splits/, predict.py also scores each set without those lines.
A healthy result: no exact KHOB hits and very few overlapping lines; overlaps from boilerplate
(the national motto, letter headings) are expected and harmless.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
csv.field_size_limit(1 << 24)
SPACES = re.compile(r"\s+")


def squash(t: str) -> str:
    return SPACES.sub("", t)


def test_lines(splits: Path) -> list[tuple[str, str, str]]:
    from nary.text import normalize
    out = []
    from nary.hashes import hash_files
    for p in hash_files(splits):
        name = p.name[: -len("_hashes.tsv")]
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                t = squash(normalize(r.get("text_clean") or ""))
                if t:
                    out.append((name, r["key"], t))
    return out


def pieces(t: str, k: int, step: int) -> list[str]:
    if len(t) < k:
        return []
    starts = list(range(0, len(t) - k + 1, step))
    if starts[-1] != len(t) - k:
        starts.append(len(t) - k)
    return [t[s:s + k] for s in starts]


def corpus_texts(paths: list[Path], use_splits: set[str]):
    files = []
    for p in paths:
        files += sorted(p.rglob("*.txt.gz")) + sorted(p.rglob("*.jsonl.gz")) if p.is_dir() else [p]
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as g:
            if f.name.endswith(".jsonl.gz"):
                for line in g:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("split", "train") in use_splits:
                        yield f.parent.name + "/" + f.name, r.get("text") or ""
            else:
                for line in g:
                    yield f.parent.name + "/" + f.name, line.rstrip("\n")


def main() -> None:
    import ahocorasick
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True, help="folders or files of training text")
    ap.add_argument("--splits", default=str(ROOT / "splits"))
    ap.add_argument("--piece", type=int, default=20)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/leak_check")
    ap.add_argument("--use-splits", nargs="+", default=["train", "val"],
                    help="jsonl rows of these splits are training text (test rows are the test lines themselves)")
    a = ap.parse_args()
    lines = test_lines(Path(a.splits))
    exact = defaultdict(list)
    auto = ahocorasick.Automaton()
    owners = defaultdict(list)
    for i, (_, _, t) in enumerate(lines):
        exact[t].append(i)
        for p in set(pieces(t, a.piece, a.step)):
            owners[p].append(i)
    for j, p in enumerate(owners):
        auto.add_word(p, j)
    auto.make_automaton()
    keys = list(owners)
    found = bytearray(len(keys))
    exact_hit = defaultdict(set)
    n, t0 = 0, time.time()
    for src, text in corpus_texts([Path(p) for p in a.corpus], set(a.use_splits)):
        s = squash(text)
        if s in exact:
            for i in exact[s]:
                exact_hit[i].add(src)
        for _, j in auto.iter(s):
            found[j] = 1
        n += 1
        if n % 2_000_000 == 0:
            print(f"  {n:,} texts, {n / (time.time() - t0):,.0f}/s", flush=True)
    share = {}
    for j, p in enumerate(keys):
        if found[j]:
            for i in owners[p]:
                share[i] = share.get(i, 0) + 1
    total = {}
    for i, (_, _, t) in enumerate(lines):
        total[i] = len(set(pieces(t, a.piece, a.step)))
    summary = defaultdict(lambda: {"lines": 0, "exact": 0, "exact_long": 0, "overlapping": 0})
    seen = defaultdict(list)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hits.tsv", "w", encoding="utf-8") as f:
        f.write("set\tkey\tshare_of_pieces_found\texact_in\ttext\n")
        for i, (name, key, t) in enumerate(lines):
            s = summary[name]
            s["lines"] += 1
            sh = share.get(i, 0) / total[i] if total[i] else 0.0
            ex = exact_hit.get(i)
            s["exact"] += bool(ex)
            s["exact_long"] += bool(ex) and len(t) >= a.piece
            s["overlapping"] += sh >= a.min_share
            if (ex and len(t) >= a.piece) or sh >= a.min_share:
                seen[name].append(key)
            if ex or sh >= a.min_share:
                f.write(f"{name}\t{key}\t{sh:.2f}\t{','.join(sorted(ex or []))}\t{t}\n")
    for name in summary:
        (out / f"{name}_seen.txt").write_text("".join(k + "\n" for k in sorted(seen[name])), encoding="utf-8")
    res = {"corpus_texts": n, "piece": a.piece, "step": a.step, "min_share": a.min_share, "sets": dict(summary)}
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{n:,} corpus texts checked")
    print(f"{'test set':22s} {'lines':>6s} {'exact':>6s} {'exact, 20+ chars':>17s} {'half the pieces found':>22s}")
    for name, s in sorted(summary.items()):
        print(f"{name:22s} {s['lines']:6d} {s['exact']:6d} {s['exact_long']:17d} "
              f"{s['overlapping']:6d} ({s['overlapping'] / max(s['lines'], 1):.1%})")
    print(f"\nhits -> {out / 'hits.tsv'}")


if __name__ == "__main__":
    main()
