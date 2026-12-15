"""Run Tesseract and Chakkhu on the KHOB crops; writes outputs/baselines/<model>.tsv (resumable).

    python scripts/run_baselines.py --model tesseract chakkhu    # needs pip install -e ".[baselines]"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

CHAKKHU_REPO = "INGMUYLEANG/chakkhu-ocr"


def load_done(path: Path) -> set[str]:
    """Keys already in an output file; drops a last line cut off by a kill mid-write."""
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8")
    return {line.partition("\t")[0] for line in text.splitlines() if line}


def one_line(text: str) -> str:
    return " ".join(text.split())


def tesseract(paths: list[Path]):
    import pytesseract
    langs = pytesseract.get_languages()
    if "khm" not in langs or "eng" not in langs:
        raise SystemExit(f"Tesseract has {langs}; needs khm and eng: brew install tesseract tesseract-lang")
    print(f"tesseract {pytesseract.get_tesseract_version()}")

    def run(p):
        return pytesseract.image_to_string(Image.open(p), lang="khm+eng", config="--psm 7")

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for text in pool.map(run, paths):
            yield [text]


def chakkhu(paths: list[Path], chunk: int = 128):
    from huggingface_hub import snapshot_download
    folder = snapshot_download(CHAKKHU_REPO)
    print(f"chakkhu from {folder}")
    sys.path.insert(0, folder)
    from chakkhu import load, read
    model, tok = load(folder, device="cpu")
    for s in range(0, len(paths), chunk):
        yield read(model, tok, [str(p) for p in paths[s: s + chunk]])


MODELS = {"tesseract": tesseract, "chakkhu": chakkhu}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--labels", default="data/khob/labels.jsonl")
    ap.add_argument("--out-dir", default="outputs/baselines")
    ap.add_argument("--limit", type=int, default=None, help="only the first N crops (smoke test)")
    a = ap.parse_args()

    labels = Path(a.labels)
    rows = [json.loads(l) for l in labels.read_text(encoding="utf-8").splitlines() if l][: a.limit]
    rows.sort(key=lambda r: r["width"] / max(r["height"], 1))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in a.model:
        out = out_dir / f"{name}.tsv"
        done = load_done(out)
        todo = [r for r in rows if r["key"] not in done]
        print(f"{name}: {len(done)} done, {len(todo)} to go -> {out}")
        if not todo:
            continue
        keys = iter(r["key"] for r in todo)
        with open(out, "a", encoding="utf-8") as f, tqdm(total=len(todo), unit="line", desc=name) as bar:
            for texts in MODELS[name]([labels.parent / r["image"] for r in todo]):
                f.write("".join(f"{next(keys)}\t{one_line(t)}\n" for t in texts))
                f.flush()
                bar.update(len(texts))


if __name__ == "__main__":
    main()
