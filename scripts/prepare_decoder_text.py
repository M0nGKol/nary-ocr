"""Khmer text for the decoder's language-model pretraining (and the cluster n-gram LM).

    python scripts/prepare_decoder_text.py --raw corpus/raw --out data/decoder_text [--workers 2]

Inputs: Khmer Wikipedia (wikimedia/wikipedia 20231101.km, CC BY-SA 4.0) and the Khmer part of
sailor2/sea-commoncrawl (ODC-BY), downloaded to --raw as km_wiki.parquet and chunk_*.jsonl.
Every document is cut into line-sized segments (sentence ends, then spaces, at most
--max-clusters clusters), normalized, filtered, deduplicated and checked against every test set
in splits/*_hashes.tsv: a segment is dropped if it contains a test line of 12 or more clusters,
or equals a shorter one. Output: part-NNN.txt.gz, one segment per line, plus stats.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.text import KHMER_RE, clusters, normalize  # noqa: E402
from nary.vocab import default_fallback  # noqa: E402

SENTENCE_END = re.compile(r"(?<=[។៕!?])\s*")
SPACES = re.compile(r"\s+")
BAD = re.compile(r"https?:|www\.|@|[<>{}\[\]\\|_=#~^]|\.(com|org|net|kh)\b", re.I)
REPEAT = re.compile(r"(.)\1{5,}")
ORPHAN = re.compile("(?:^|[^\u1780-\u17b3\u17b6-\u17d3\u17dd\u200c\u200d])[\u17b6-\u17d3\u17dd]")
ALLOWED = set(default_fallback())
MIN_CLUSTERS, LEAK_MIN = 4, 12


def segments(doc: str, max_clusters: int):
    for line in doc.split("\n"):
        line = SPACES.sub(" ", normalize(line)).strip()
        if not line:
            continue
        for sent in SENTENCE_END.split(line):
            sent = sent.strip()
            if not sent:
                continue
            cs = clusters(sent)
            if len(cs) <= max_clusters:
                yield sent, len(cs)
                continue
            piece, n = [], 0
            for word in sent.split(" "):
                k = len(clusters(word))
                if piece and n + k + 1 > max_clusters:
                    yield " ".join(piece), n
                    piece, n = [], 0
                if k > max_clusters:
                    continue
                piece.append(word)
                n += k + (1 if len(piece) > 1 else 0)
            if piece:
                yield " ".join(piece), n


def keep(seg: str, n: int) -> str | None:
    if n < MIN_CLUSTERS:
        return "short"
    if BAD.search(seg):
        return "url_or_markup"
    if REPEAT.search(seg):
        return "repeated_char"
    if any(ch not in ALLOWED for ch in seg):
        return "char_outside_vocab"
    if ORPHAN.search(seg):
        return "broken_khmer"
    words = seg.split(" ")
    if len(words) >= 4 and sum(len(clusters(w)) == 1 for w in words) > len(words) / 2:
        return "spaced_letters"
    letters = [ch for ch in seg if not ch.isspace()]
    if sum(bool(KHMER_RE.match(ch)) for ch in letters) < 0.6 * len(letters):
        return "mostly_not_khmer"
    return None


def documents(task):
    path, start, end = task
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for t in pq.read_table(path, columns=["text"]).column("text").to_pylist():
            yield t
        return
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() <= end:
            line = f.readline()
            if not line:
                break
            yield json.loads(line)["text"]


def work(args):
    task, out, max_clusters = args
    stats = Counter()
    src = "wiki" if task[0].endswith(".parquet") else "cc"
    with open(out, "w", encoding="utf-8") as g:
        for doc in documents(task):
            stats["documents"] += 1
            for seg, n in segments(doc, max_clusters):
                why = keep(seg, n)
                if why:
                    stats[f"drop_{why}"] += 1
                    continue
                stats["segments"] += 1
                h = hashlib.sha1(seg.encode()).hexdigest()[:16]
                g.write(f"{h}\t{src}\t{seg}\n")
    return task, dict(stats)


def tasks(raw: Path, block: int, max_bytes: int | None):
    out = [(str(p), 0, 0) for p in sorted(raw.glob("*.parquet"))]
    for p in sorted(raw.glob("chunk_*.jsonl")):
        size = min(p.stat().st_size, max_bytes or p.stat().st_size)
        out += [(str(p), s, min(s + block, size)) for s in range(0, size, block)]
    return out


def test_lines() -> tuple[set[str], list[str]]:
    short, long = set(), []
    from nary.hashes import hash_files
    for p in hash_files(ROOT / "splits"):
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                t = SPACES.sub(" ", normalize(r.get("text_clean") or "")).strip()
                if t:
                    (long.append(t) if len(clusters(t)) >= LEAK_MIN else short.add(t))
    return short, sorted(set(long))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="corpus/raw")
    ap.add_argument("--out", default="data/decoder_text")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-clusters", type=int, default=100)
    ap.add_argument("--block-mb", type=int, default=128)
    ap.add_argument("--part-lines", type=int, default=2_000_000)
    ap.add_argument("--mb-per-file", type=int, default=0, help="read only the first N MB of each crawl file (0 = all)")
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = tasks(Path(a.raw), a.block_mb << 20, a.mb_per_file << 20)
    jobs = [(t, str(tmp / f"seg-{i:04d}.tsv"), a.max_clusters) for i, t in enumerate(todo)]
    stats = Counter()
    with Pool(a.workers) as pool:
        for i, (task, st) in enumerate(pool.imap_unordered(work, jobs), 1):
            stats.update(st)
            print(f"  {i}/{len(jobs)} blocks, {stats['segments']:,} segments kept so far", flush=True)
    print("deduplicating", flush=True)
    merged = tmp / "unique.tsv"
    env = dict(os.environ, LC_ALL="C")
    with open(merged, "w") as m:
        subprocess.run(["sort", "-u", "-t", "\t", "-k1,1", "-S", "2G", "-T", str(tmp),
                        *sorted(str(p) for p in tmp.glob("seg-*.tsv"))], stdout=m, env=env, check=True)
    for p in tmp.glob("seg-*.tsv"):
        p.unlink()

    import ahocorasick
    short, long = test_lines()
    auto = ahocorasick.Automaton()
    for i, t in enumerate(long):
        auto.add_word(t, i)
    auto.make_automaton()
    part, n_part, kept, by_src, leaks = None, 0, 0, Counter(), Counter()
    with open(merged, encoding="utf-8") as f:
        for line in f:
            _, src, seg = line.rstrip("\n").split("\t", 2)
            if seg in short:
                leaks["equals_short_test_line"] += 1
                continue
            if next(auto.iter(seg), None) is not None:
                leaks["contains_test_line"] += 1
                continue
            if part is None or n_part >= a.part_lines:
                if part:
                    part.close()
                part = gzip.open(out / f"part-{kept // a.part_lines:03d}.txt.gz", "wt", encoding="utf-8")
                n_part = 0
            part.write(seg + "\n")
            n_part += 1
            kept += 1
            by_src[src] += 1
    if part:
        part.close()
    merged.unlink()
    tmp.rmdir()
    report = {"segments_before_dedup": stats["segments"], "unique_kept": kept, "by_source": dict(by_src),
              "test_leaks_removed": dict(leaks), "test_lines": {"long": len(long), "short": len(short)},
              "documents": stats["documents"],
              "dropped": {k[5:]: v for k, v in sorted(stats.items()) if k.startswith("drop_")},
              "max_clusters": a.max_clusters, "mb_per_crawl_file": a.mb_per_file or "all"}
    (out / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
