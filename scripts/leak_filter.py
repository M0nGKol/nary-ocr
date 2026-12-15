"""Flag training samples that match a test line by file, image (dHash) or text (docs/DATA_RULES.md).

    python scripts/leak_filter.py index --labels L.jsonl --out INDEX.tsv
    python scripts/leak_filter.py check --index INDEX.tsv --images DIR [--labels L.jsonl]
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nary.text import normalize  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def dhash(im: Image.Image, size: int = 16) -> int:
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, :-1] > g[:, 1:]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def build_index(labels: Path, out: Path) -> None:
    root = labels.parent
    with open(out, "w", encoding="utf-8") as f:
        f.write("key\tsha1\tdhash16\ttext_clean\n")
        for line in labels.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            b = (root / r["image"]).read_bytes()
            h = dhash(Image.open(root / r["image"]))
            text = r.get("text_clean", r.get("text", ""))
            f.write(f"{r['key']}\t{hashlib.sha1(b).hexdigest()}\t{h:064x}\t{text}\n")
    print("wrote", out)


def _words(h: int) -> list[int]:
    """A 256-bit hash as four uint64 words, for vectorized Hamming distances."""
    return [(h >> s) & 0xFFFFFFFFFFFFFFFF for s in (192, 128, 64, 0)]


class LeakIndex:
    """One or more index files; check() says which test line a sample leaks, if any."""

    def __init__(self, paths, max_hamming: int = 10, min_text: int = 12):
        self.sha, self.txt, keys, words = {}, {}, [], []
        for path in paths:
            for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
                key, s, d, *t = line.split("\t", 3)
                self.sha[s] = key
                keys.append(key); words.append(_words(int(d, 16)))
                if t and t[0]:
                    self.txt.setdefault(normalize(t[0]), key)
        self.keys, self.words = keys, np.array(words, dtype=np.uint64).reshape(-1, 4)
        self.max_hamming, self.min_text = max_hamming, min_text

    def __len__(self) -> int:
        return len(self.keys)

    def check(self, image: Image.Image | None = None, raw: bytes | None = None,
              text: str | None = None) -> tuple[str, str] | None:
        """(kind, test key) for the first rule that fires: sha1 of raw bytes, dhash, text."""
        if raw is not None and (k := self.sha.get(hashlib.sha1(raw).hexdigest())):
            return "sha1", k
        if image is not None and len(self.keys):
            d = np.bitwise_count(self.words ^ np.array(_words(dhash(image)), dtype=np.uint64)).sum(1)
            i = int(d.argmin())
            if d[i] <= self.max_hamming:
                return f"dhash<={int(d[i])}", self.keys[i]
        if text is not None:
            t = normalize(text)
            if len(t) >= self.min_text and t in self.txt:
                return "text", self.txt[t]
        return None


def check(index: Path, images: Path | None, labels: Path | None, max_hamming: int, min_text: int) -> int:
    idx = LeakIndex([index], max_hamming, min_text)
    flagged = []
    if images:
        for p in sorted(images.rglob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            hit = idx.check(Image.open(p), p.read_bytes())
            if hit:
                flagged.append((hit[0], str(p), hit[1]))
    if labels:
        for line in labels.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hit = idx.check(text=r.get("text", ""))
            if hit:
                flagged.append((hit[0], r.get("key", "?"), hit[1]))
    for kind, what, key in flagged:
        print(f"{kind}\t{what}\t{key}")
    print(f"{len(flagged)} flagged", file=sys.stderr)
    return len(flagged)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index"); a.add_argument("--labels", type=Path, required=True); a.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check"); c.add_argument("--index", type=Path, required=True)
    c.add_argument("--images", type=Path); c.add_argument("--labels", type=Path)
    c.add_argument("--max-hamming", type=int, default=10); c.add_argument("--min-text", type=int, default=12)
    x = ap.parse_args()
    if x.cmd == "index":
        build_index(x.labels, x.out)
    else:
        sys.exit(1 if check(x.index, x.images, x.labels, x.max_hamming, x.min_text) else 0)


if __name__ == "__main__":
    main()
