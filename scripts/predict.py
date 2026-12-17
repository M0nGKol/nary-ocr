"""Read test-set line images with a trained checkpoint and score them.

    python scripts/predict.py --ckpt Nary-ocr/nary-ocr-ckpt:phase2_small/last.ckpt --all
    python scripts/predict.py --ckpt checkpoints/phase1a_small/last.ckpt \
        --labels data/khob/labels.jsonl --modality print --out outputs/preds/khob.tsv
    python scripts/predict.py --onnx outputs/onnx/phase2_small --all     # the exported reader (int8)

Each labels.jsonl row needs "key" and "image" (a path relative to the labels file). Lines are
scaled to 48 px (with --box-jitter SEED also re-cropped as a text detector might, the same crop
for a key every time: nary.data.augment._box_jitter), put in their width bucket (squeezed at most 1.25x; wider lines keep their width),
and read with greedy CTC, or with the decoder (--decoder). The prediction file is key<TAB>text,
the format nary.evaluate reads; --all reads KHOB and every set under data/testsets, scores each
with nary.evaluate (both KHOB CER and standard CER) and writes outputs/preds/<run>/summary.json;
--dev does the same for the dev sets in data/devsets (scripts/make_devsets.py), into summary_dev.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SETS = {"khob": ("data/khob/labels.jsonl", "print"),
        "khmerst_test": ("data/testsets/khmerst_test/labels.jsonl", "scene"),
        "wild_khmer_test": ("data/testsets/wild_khmer_test/labels.jsonl", "scene"),
        "thareah_test": ("data/testsets/thareah_test/labels.jsonl", "handwriting"),
        "soyvitou_hw_test": ("data/testsets/soyvitou_hw_test/labels.jsonl", "handwriting")}


def load_line(path: Path) -> np.ndarray:
    from nary.data.shards import HEIGHT
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {path}")
    h, w = img.shape
    return cv2.resize(img, (max(8, round(w * HEIGHT / h)), HEIGHT), interpolation=cv2.INTER_AREA)


def jitter(img: np.ndarray, key: str, seed: int) -> np.ndarray:
    """A detector-style re-crop that depends only on (seed, key), so every run reads the same lines."""
    from nary.data.augment import _box_jitter
    s = int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:8], 16)
    return _box_jitter(img, np.random.default_rng(s))


def batches(rows: list[dict], root: Path, budget: int, squeeze: float | None = None, stretch: float = 1.0,
            box_jitter: int | None = None):
    """squeeze: how much a line may be narrowed to fit a width bucket (training uses 1.25; 1.0 = never);
    stretch: widen every line by this factor first, so dense lines get more CTC frames;
    box_jitter: a seed to re-crop every line as a detector might (None: the crops as given)."""
    from nary.data.shards import BUCKETS, HEIGHT, SQUEEZE, bucket_width, fit
    items = []
    for r in rows:
        img = load_line(root / r["image"])
        if box_jitter is not None:
            img = jitter(img, r["key"], box_jitter)
        if stretch != 1.0:
            img = cv2.resize(img, (max(8, round(img.shape[1] * stretch)), HEIGHT), interpolation=cv2.INTER_CUBIC)
        b = bucket_width(img.shape[1], BUCKETS, SQUEEZE if squeeze is None else squeeze) \
            or int(math.ceil(img.shape[1] / 128) * 128)
        image, width = fit(img, b)
        items.append((b, r["key"], image, width))
    items.sort(key=lambda t: t[0])
    i = 0
    while i < len(items):
        b = items[i][0]
        n = max(1, budget // (HEIGHT * b))
        group = [t for t in items[i:i + n] if t[0] == b]
        i += len(group)
        yield ([t[1] for t in group], torch.from_numpy(np.stack([t[2] for t in group]))[:, None],
               torch.tensor([t[3] for t in group]))


@torch.no_grad()
def predict(model, vocab, rows, root: Path, modality: str, device: str, decoder: bool = False,
            budget: int = 6_291_456, squeeze: float | None = None, stretch: float = 1.0,
            density: dict | None = None, box_jitter: int | None = None) -> dict[str, str]:
    """density: if given, filled with (share of non-blank CTC frames, mean top probability of those
    frames) per line; a share near 1 means the line has about as many characters as frames."""
    from nary.model.nary import MODALITIES
    from nary.vocab import BOS, EOS
    tag = MODALITIES.index(modality)
    out = {}
    for keys, images, widths in batches(rows, root, budget, squeeze, stretch, box_jitter):
        x = (images.to(device).float() / 255.0) * 2 - 1
        mod = torch.full((len(keys),), tag, dtype=torch.long, device=device)
        o = model(x, mod, widths.to(device))
        if decoder and model.decoder is not None:
            texts = [vocab.decode(g) for g in model.decoder.generate(o["features"], o["mask"], BOS, EOS)]
        else:
            top, best = o["ctc_logits"].float().softmax(-1).max(-1)
            ids, top = best.tolist(), top.tolist()
            lens = o["ctc_lengths"].tolist()
            texts = [vocab.ctc_decode(r[:k]) for r, k in zip(ids, lens)]
            if density is not None:
                from nary.vocab import BLANK
                for key, r, q, k in zip(keys, ids, top, lens):
                    conf = [c for i, c in zip(r[:k], q[:k]) if i != BLANK]
                    density[key] = (len(conf) / max(k, 1), sum(conf) / len(conf) if conf else 0.0)
        out.update(zip(keys, texts))
    return out


def write(preds: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for k, t in preds.items():
            f.write(f"{k}\t{t.replace(chr(9), ' ').replace(chr(10), ' ')}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="local .ckpt, or repo_id:path/in/repo.ckpt")
    ap.add_argument("--onnx", help="exported model folder: read with nary.infer.Reader instead (retry built in)")
    ap.add_argument("--fp32", action="store_true", help="with --onnx: the fp32 model instead of int8")
    ap.add_argument("--labels", help="one labels.jsonl (with --out)")
    ap.add_argument("--modality", default="generic", help="print, scene, handwriting, whiteboard, generic")
    ap.add_argument("--out", help="prediction file for --labels")
    ap.add_argument("--all", action="store_true", help="KHOB and every set under data/testsets")
    ap.add_argument("--dev", action="store_true", help="every dev set in data/devsets (scripts/make_devsets.py)")
    ap.add_argument("--box-jitter", type=int, default=None, metavar="SEED",
                    help="re-crop every line as a text detector might (same crop per key and seed); --ckpt only")
    ap.add_argument("--decoder", action="store_true", help="read with the decoder instead of CTC")
    ap.add_argument("--raw", action="store_true", help="raw weights instead of the EMA")
    ap.add_argument("--out-dir", default="outputs/preds")
    ap.add_argument("--no-squeeze", action="store_true", help="never narrow a line to fit a width bucket")
    ap.add_argument("--stretch-retry", type=float, default=0.0,
                    help="read dense lines again widened by this factor (e.g. 2); keep that read if longer and as sure; 0 = off")
    ap.add_argument("--dense", type=float, default=0.6, help="share of non-blank frames that counts as dense")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. adaptive")
    a = ap.parse_args()
    from nary.evaluate import report
    if bool(a.ckpt) == bool(a.onnx):
        raise SystemExit("give --ckpt or --onnx")
    if a.box_jitter is not None and a.onnx:
        raise SystemExit("--box-jitter works with --ckpt only")
    if a.onnx:
        from nary.infer import Reader
        reader = Reader(a.onnx, int8=not a.fp32)
        run = f"onnx_{Path(a.onnx).name}_{'fp32' if a.fp32 else 'int8'}" + (f"_{a.tag}" if a.tag else "")
    else:
        from nary.checkpoint import model_from_checkpoint
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model, cfg, vocab = model_from_checkpoint(a.ckpt, ema=not a.raw, map_location=dev)
        run = (cfg.get("run_name") or cfg.model.name) + ("_decoder" if a.decoder else "") + (f"_{a.tag}" if a.tag else "")
        if a.box_jitter is not None:
            run += f"_jitter{a.box_jitter}"
    squeeze = 1.0 if a.no_squeeze else None
    jobs = []
    if a.all:
        jobs = [(n, ROOT / p, m, Path(a.out_dir) / run / f"{n}.tsv") for n, (p, m) in SETS.items() if (ROOT / p).exists()]
    elif a.dev:
        jobs = []
        for lab in sorted((ROOT / "data" / "devsets").glob("*/labels.jsonl")):
            first = json.loads(lab.read_text(encoding="utf-8").splitlines()[0])
            jobs.append((f"dev_{lab.parent.name}", lab, first.get("modality", "print"),
                         Path(a.out_dir) / run / f"dev_{lab.parent.name}.tsv"))
        if not jobs:
            raise SystemExit("no dev sets: run scripts/make_devsets.py first")
    elif a.labels:
        jobs = [(Path(a.labels).parent.name, Path(a.labels), a.modality, Path(a.out or Path(a.out_dir) / run / "preds.tsv"))]
    else:
        raise SystemExit("give --labels (and --out), --all or --dev")
    summary = {}
    for name, labels, modality, out in jobs:
        rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
        if a.onnx:
            mod = modality if modality in reader.modalities else "print"
            preds = dict(zip([r["key"] for r in rows], reader.read([labels.parent / r["image"] for r in rows], mod)))
        else:
            mod, dens = modality, {}
            preds = predict(model, vocab, rows, labels.parent, modality, dev, a.decoder, squeeze=squeeze, density=dens,
                            box_jitter=a.box_jitter)
        if a.stretch_retry and not a.decoder and not a.onnx:
            again = [r for r in rows if dens.get(r["key"], (0, 0))[0] >= a.dense]
            wd: dict = {}
            wide = predict(model, vocab, again, labels.parent, modality, dev, squeeze=1.0,
                           stretch=a.stretch_retry, density=wd, box_jitter=a.box_jitter) if again else {}
            longer = {k: t for k, t in wide.items()
                      if len(t) > len(preds.get(k, "")) and wd[k][1] >= dens[k][1]}
            preds.update(longer)
            print(f"[predict] {name}: read {len(again)} dense lines again at {a.stretch_retry}x width, "
                  f"kept {len(longer)} longer, as sure reads")
        write(preds, out)
        print(f"\n== {name}: {len(preds):,} lines, {'ONNX reader, ' if a.onnx else ''}modality {mod} -> {out}")
        field = "text_clean" if "text_clean" in rows[0] else "text"
        seen_file = ROOT / "splits" / f"{name}_seen.txt"
        seen = set(seen_file.read_text(encoding="utf-8").split()) if seen_file.exists() else None
        scores = report(str(out), str(labels), field, str(out.with_suffix(".worst.tsv")), seen_keys=seen)
        summary[name] = {k: scores[k] for k in ("ALL", "ALL (no blank crops)", "ALL (text seen in training)",
                                                "ALL (text not seen in training)") if k in scores}
    if a.all or a.dev:
        path = Path(a.out_dir) / run / ("summary.json" if a.all else "summary_dev.json")
        path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"\nsummary -> {path}")


if __name__ == "__main__":
    main()
