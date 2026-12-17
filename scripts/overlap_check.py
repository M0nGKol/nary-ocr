"""How much of a page set's text a training source already contains (leak check).

    python scripts/overlap_check.py --pages data/pages/khmeredudoc_dev.jsonl --labels data/labels/text_book.jsonl.gz

For every training line of at least --min-chars characters (whitespace removed, nary.text.normalize;
lines under 60% Khmer letters, such as dot leaders and number rows, are left out),
it looks for the same text inside each page's transcript (or joined line texts). Reports how many
pages contain at least one training line, what share of the pages' characters those lines cover,
and the pages most covered; writes the per-page table next to the page file (<name>.overlap_<source>.tsv).
A page that is mostly covered was, in effect, trained on: score the set with and without such pages.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.text import normalize  # noqa: E402

WS = re.compile(r"\s+")
KHMER_LETTER = re.compile("[\u1780-\u17dd]")


def page_text(p: dict) -> str:
    t = p.get("text") or "\n".join(x.get("text", "") for x in p.get("lines", []))
    return WS.sub("", normalize(t))


def load_lines(path: Path, min_chars: int) -> set[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = set()
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = WS.sub("", normalize(json.loads(line).get("text", "")))
            # long enough, and mostly Khmer letters (dot leaders and number rows match everywhere)
            if len(t) >= min_chars and len(KHMER_LETTER.findall(t)) >= 0.6 * len(t):
                out.add(t)
    return out


def coverage(text: str, lines: set[str], n: int) -> tuple[int, int]:
    """(training lines found in text, characters of text they cover). Lines are found through
    their first n characters, so the scan is one dictionary lookup per position."""
    if not text:
        return 0, 0
    by_head: dict[str, list[str]] = {}
    for t in lines:
        by_head.setdefault(t[:n], []).append(t)
    covered = bytearray(len(text))
    found = 0
    for i in range(len(text) - n + 1):
        for t in by_head.get(text[i:i + n], ()):
            if text.startswith(t, i):
                found += 1
                covered[i:i + len(t)] = b"\x01" * len(t)
    return found, sum(covered)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="data/labels/<source>.jsonl.gz")
    ap.add_argument("--min-chars", type=int, default=25)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    lines = load_lines(a.labels, a.min_chars)
    pages = [json.loads(x) for x in open(a.pages, encoding="utf-8") if x.strip()]
    rows = []
    for p in pages:
        text = page_text(p)
        found, cov = coverage(text, lines, a.min_chars)
        rows.append((p["key"], p.get("book_id", ""), len(text), found, cov))
    chars = sum(r[2] for r in rows)
    hit = [r for r in rows if r[3]]
    print(f"{a.labels.name}: {len(lines):,} training lines of {a.min_chars}+ characters")
    print(f"{a.pages.name}: {len(rows)} pages, {len(hit)} contain at least one of them; "
          f"they cover {sum(r[4] for r in rows) / max(chars, 1):.2%} of all characters")
    for cut in (0.25, 0.5, 0.8):
        n = sum(1 for r in rows if r[2] and r[4] / r[2] >= cut)
        print(f"  pages covered {cut:.0%} or more: {n}")
    for r in sorted(rows, key=lambda r: -(r[4] / max(r[2], 1)))[: a.top]:
        if r[4]:
            print(f"  {r[0]}  book {r[1]}  {r[4] / max(r[2], 1):.0%} of {r[2]} characters, {r[3]} lines")
    out = a.pages.with_name(f"{a.pages.stem}.overlap_{a.labels.name.split('.')[0]}.tsv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("key\tbook_id\tchars\tlines_found\tchars_covered\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"per-page table: {out}")


if __name__ == "__main__":
    main()
