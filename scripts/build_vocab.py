"""Build the cluster vocabulary from training labels; validation and test labels only measure coverage.

    python scripts/build_vocab.py --labels data/labels/*.jsonl.gz --out vocab/vocab.json
    python scripts/build_vocab.py --vocab vocab/vocab.json --coverage data/khob/labels.jsonl

Counting uses split == "train" only, with at most --max-copies of any identical text per source file.
Characters outside the code-point fallback that appear at least --extra-char-min times are added to it.
"""
import argparse
import glob
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nary.text import clusters, normalize  # noqa: E402
from nary.vocab import SPECIALS, Vocab, default_fallback  # noqa: E402


def files(patterns):
    return [f for pat in patterns for f in sorted(glob.glob(pat))]


def rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def label(r, field):
    t = r.get(field)
    return r.get("text", "") if t is None else t


def count(paths, split, max_copies):
    clu, chars, stats = Counter(), Counter(), {}
    for f in paths:
        seen, used, capped = Counter(), 0, 0
        for r in rows(f):
            if r.get("split", "train") != split:
                continue
            t = r["text"]
            seen[t] += 1
            if seen[t] > max_copies:
                capped += 1
                continue
            used += 1
            for c in clusters(normalize(t)):
                (clu if len(c) > 1 else chars)[c] += 1
        stats[Path(f).name.split(".")[0]] = {"lines": used, "capped": capped}
        print(f"  {Path(f).name}: {used:,} lines counted, {capped:,} over the copy cap", flush=True)
    return clu, chars, stats


def coverage(v: Vocab, texts):
    lines = total = whole = unk = 0
    missing = Counter()
    for t in texts:
        lines += 1
        for c in clusters(normalize(t)):
            total += 1
            if c in v.index:
                whole += 1
                continue
            for ch in c:
                if ch not in v.index:
                    unk += 1; missing[ch] += 1
    return {"lines": lines, "clusters": total, "whole": whole / max(total, 1),
            "unk_chars": unk, "unk_top": [f"U+{ord(c):04X} {c!r} x{n}" for c, n in missing.most_common(10)]}


def show(name, r):
    print(f"coverage {name}: {r['whole']:.2%} of {r['clusters']:,} clusters whole "
          f"({r['lines']:,} lines), unknown chars {r['unk_chars']:,}"
          + (f"  top: {', '.join(r['unk_top'][:5])}" if r["unk_chars"] else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=[], help="label files (.jsonl or .jsonl.gz)")
    ap.add_argument("--vocab", help="measure coverage with this vocabulary instead of building one")
    ap.add_argument("--size", type=int, default=3500)
    ap.add_argument("--max-copies", type=int, default=100)
    ap.add_argument("--extra-char-min", type=int, default=100)
    ap.add_argument("--out", default="vocab/vocab.json")
    ap.add_argument("--coverage", nargs="*", default=[], help="label files to measure coverage on")
    ap.add_argument("--coverage-field", default="text_clean", help="falls back to text when missing")
    a = ap.parse_args()
    paths = files(a.labels)
    report = {}
    if a.vocab:
        v = Vocab.load(a.vocab)
    else:
        if not paths:
            raise SystemExit("--labels matched no files")
        clu, chars, report["sources"] = count(paths, "train", a.max_copies)
        fb = default_fallback()
        extra = [c for c, n in chars.most_common() if n >= a.extra_char_min and c not in fb and c.isprintable()]
        v = Vocab.from_counts(clu, a.size, fb + extra)
        kept = sum(n for c, n in clu.most_common(a.size))
        report.update({
            "size": len(v), "specials": len(SPECIALS), "fallback": len(fb), "extra_chars": extra,
            "clusters": min(a.size, len(clu)), "distinct_multi_clusters": len(clu),
            "multi_cluster_occurrences_whole": kept / max(sum(clu.values()), 1),
            "rare_chars_left_out": [f"U+{ord(c):04X} {c!r} x{n}" for c, n in chars.most_common()
                                    if c not in v.index][:30],
            "max_copies": a.max_copies, "extra_char_min": a.extra_char_min})
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        v.save(a.out)
        Path(a.out).with_name(Path(a.out).stem + "_counts.tsv").write_text(
            "".join(f"{i}\t{c}\t{n}\n" for i, (c, n) in enumerate(clu.most_common(), 1)), encoding="utf-8")
        print(f"vocabulary: {len(v)} units ({len(SPECIALS)} specials, {len(fb) + len(extra)} characters, "
              f"{report['clusters']} clusters of {len(clu):,} seen) -> {a.out}")
        print(f"multi-character cluster occurrences kept whole in train: {report['multi_cluster_occurrences_whole']:.3%}")
        if extra:
            print(f"extra characters: {''.join(extra)}")
    report["coverage"] = {}
    if not a.vocab:
        for f in paths:
            r = coverage(v, (x["text"] for x in rows(f) if x.get("split") == "val"))
            if r["lines"]:
                name = Path(f).name.split(".")[0] + " val"
                report["coverage"][name] = r; show(name, r)
    for f in files(a.coverage):
        r = coverage(v, (label(x, a.coverage_field) for x in rows(f)))
        report["coverage"][f] = r; show(f, r)
    stats_path = Path(a.vocab or a.out).with_name(Path(a.vocab or a.out).stem
                                                  + ("_coverage.json" if a.vocab else "_report.json"))
    stats_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report -> {stats_path}")


if __name__ == "__main__":
    main()
