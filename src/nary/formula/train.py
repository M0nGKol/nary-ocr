"""Train the formula reader on one GPU (about 1 to 2 hours on an RTX 4090).

    pip install matplotlib
    python -m nary.formula.train --out ~/nary_work/formula --hub Nary-ocr/nary-ocr-ckpt

Data: im2latex-100k (yuntian-deng/im2latex-100k, CC0-1.0): 55,033 formulas drawn by LaTeX, used as they are (35% of the samples)
and drawn again by matplotlib in other fonts (30%); random school formulas (nary.formula.school, 35%). Every picture is then
resized, blurred, turned a little, faded or given noise. Validation: the val part of im2latex, and school formulas in a font
that training never sees. The test part of im2latex stays closed until the model is final.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .infer import ink, ink_box, prepare  # noqa: F401
from .model import DIM, HEADS, LAYERS, MAX_LEN, EncoderExport, FormulaReader, StepExport
from .school import formula
from .tex import balanced, canonical, join

REPO = "yuntian-deng/im2latex-100k"
FONTS, UNSEEN = ("cm", "stix", "stixsans", "dejavuserif"), "dejavusans"
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]
BUCKETS = (192, 320, 448, 608, 768)                       # picture widths; pictures of one batch share a bucket
SKIP = ("phantom", "label", "raisebox", "special", "footnote", "ref", "cite", "rule", "vspace", "hspace", "kern", "vphantom", "hskip")


def draw(tex: str, font: str, dpi: int) -> np.ndarray | None:
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser
    global _parser
    try:
        _parser
    except NameError:
        logging.getLogger("matplotlib").setLevel(logging.CRITICAL)
        _parser = MathTextParser("agg")
    try:
        r = _parser.parse(f"${tex}$", dpi=dpi, prop=FontProperties(size=12, math_fontfamily=font))
    except Exception:                                     # noqa: BLE001  (mathtext raises many kinds)
        return None
    a = np.asarray(r.image if hasattr(r, "image") else r[5])
    return 255 - a if a.ndim == 2 and min(a.shape) > 3 else None


def worn(g: np.ndarray, r: random.Random) -> np.ndarray:
    """A clean drawing -> as it looks on a scanned or photographed page."""
    g = cv2.copyMakeBorder(g, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    k = r.random()
    if k < 0.25:                                          # thicker or thinner strokes
        g = (cv2.erode if r.random() < 0.6 else cv2.dilate)(g, np.ones((2, 2), np.uint8))
    if r.random() < 0.35:
        a, h, w = r.uniform(-2.5, 2.5), *g.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        M[0, 1] += r.uniform(-0.08, 0.08)
        g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    if r.random() < 0.5:                                  # scanned small, then enlarged
        s = max(r.uniform(0.4, 0.95), 44 / g.shape[0])    # 44 px with the border: about 16 px of ink at least
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if r.random() < 0.35:
        g = cv2.GaussianBlur(g, (3, 3), r.uniform(0.3, 1.1))
    f, ink_, paper = g.astype(np.float32), 0.0, 255.0
    if r.random() < 0.6:                                  # paper shade, pale ink
        ink_, paper = r.uniform(0, 110), r.uniform(185, 255)
        f = ink_ + f * (paper - ink_) / 255
    if r.random() < 0.3:
        f += np.linspace(0, r.uniform(-45, 0), f.shape[1])[None]
    if r.random() < 0.45:
        f += np.random.default_rng(r.randrange(2 ** 31)).normal(0, r.uniform(0.01, 0.055) * (paper - ink_), f.shape)
    g = np.clip(f, 0, 255).astype(np.uint8)
    if r.random() < 0.15:                                 # photocopy: black and white
        lo, hi = float(np.percentile(f, 1)), float(np.percentile(f, 60))
        b = cv2.threshold(g, int(lo + (hi - lo) * r.uniform(0.35, 0.65)), 255, cv2.THRESH_BINARY)[1]
        g = b if 0.5 * (f < (lo + hi) / 2).mean() < (b == 0).mean() < 0.35 else g
    if r.random() < 0.3:
        g = cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, r.randint(30, 85)])[1], 0)
    return g


class Data(torch.utils.data.IterableDataset):
    """Whole batches, one width bucket each."""

    def __init__(self, rows: list[tuple[list[str], bytes]], vocab: dict[str, int], batch: int, seed: int):
        self.rows, self.vocab, self.batch, self.seed = rows, vocab, batch, seed

    def sample(self, r: random.Random):
        k = r.random()
        if k < 0.65:
            toks, png = r.choice(self.rows)
            g = cv2.imdecode(np.frombuffer(png, np.uint8), 0) if k < 0.35 else draw(join(toks), r.choice(FONTS), r.randint(90, 230))
        else:
            toks = canonical(formula(r))
            g = draw(join(toks), r.choice(FONTS), r.randint(90, 230))
        if g is None or not 0 < len(toks) < MAX_LEN - 2:
            return None
        x = prepare(worn(g, r), r.uniform(0.55, 1.0))
        return None if x is None else (x[0, 0], [1] + [self.vocab.get(t, 3) for t in toks] + [2])

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        r = random.Random((self.seed, w.id if w else 0, time.time_ns()).__hash__())
        cv2.setNumThreads(1)
        hold: dict[int, list] = {b: [] for b in BUCKETS}
        while True:
            s = self.sample(r)
            if s is None:
                continue
            b = next(b for b in BUCKETS if s[0].shape[1] <= b)
            hold[b].append(s)
            n = max(8, round(self.batch * min(1.5, 448 / b)))
            if len(hold[b]) >= n:
                yield collate(hold[b])
                hold[b] = []


def collate(items):
    H, W, T = max(x.shape[0] for x, _ in items), max(x.shape[1] for x, _ in items), max(len(i) for _, i in items)
    img, ids = np.zeros((len(items), 1, H, W), np.float32), np.zeros((len(items), T), np.int64)
    for k, (x, i) in enumerate(items):
        img[k, 0, : x.shape[0], : x.shape[1]], ids[k, : len(i)] = x, i
    return torch.from_numpy(img), torch.from_numpy(ids)


def load_rows(split: str, folder: Path, cache: bool = True) -> list[tuple[list[str], bytes]]:
    """(canonical tokens, PNG bytes) of one im2latex split."""
    import pyarrow.parquet as pq
    files = sorted(folder.glob(f"*{split}*.parquet"))
    if not files:
        from huggingface_hub import HfApi, hf_hub_download
        names = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet") and f"/{split}-" in f"/{f}"]
        files = [Path(hf_hub_download(REPO, f, repo_type="dataset")) for f in sorted(names)]
    out = []
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(2000, columns=["formula", "image"]):
            for r in b.to_pylist():
                if not any("\\" + s in r["formula"].replace(" ", "") for s in SKIP):
                    t = canonical(r["formula"])
                    if 0 < len(t) < MAX_LEN - 2 and balanced(t):
                        out.append((t, r["image"]["bytes"]))
    if not out:
        raise SystemExit(f"no rows for {split}")
    return out


def distance(a: list, b: list) -> int:
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


@torch.no_grad()
def greedy(model, images, amp):
    ids = torch.ones(len(images), 1, dtype=torch.long, device=images.device)
    with amp():
        mem = model.encode(images)
        cross = [m.cross.keys(mem) for m in model.dec]
        past = [None] * LAYERS
        done = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        for t in range(MAX_LEN - 1):
            x = model.emb(ids[:, -1:]) + model.pos[t:t + 1]
            for i, m in enumerate(model.dec):
                y = m.n1(x)
                k, v = m.self_attn.keys(y)
                if past[i] is not None:
                    k, v = torch.cat([past[i][0], k], 2), torch.cat([past[i][1], v], 2)
                past[i] = (k, v)
                x = x + m.self_attn(y, k, v)
                x = x + m.cross(m.n2(x), *cross[i])
                x = x + m.ff(m.n3(x))
            nxt = (model.dec_norm(x) @ model.emb.weight.T)[:, 0].argmax(-1).masked_fill(done, 0)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt == 2
            if done.all():
                break
    return [[i for i in row.tolist()[1:] if i > 2 or i == 3] for row in ids]


def score(model, items, vocab, device, amp) -> dict:
    """items: [(tokens, grey picture)] -> share read exactly, and wrong tokens per token (%)."""
    names, err, n, exact = list(vocab), 0, 0, 0
    xs = [(prepare(g), t) for t, g in items]
    xs = sorted(((x[0, 0], t) for x, t in xs if x is not None), key=lambda p: p[0].shape[1])
    for k in range(0, len(xs), 64):
        part = xs[k:k + 64]
        img, _ = collate([(x, [1]) for x, _ in part])
        for got, (_, want) in zip(greedy(model, img.to(device), amp), part):
            d = distance([names[i] for i in got], want)
            err, n, exact = err + d, n + len(want), exact + (d == 0)
    return {"exact": round(100 * exact / len(xs), 2), "token_error": round(100 * err / n, 2), "formulas": len(xs)}


def validation(folder: Path, n: int):
    rows = load_rows("val", folder)
    r = random.Random(5)
    tex = [(t, cv2.imdecode(np.frombuffer(b, np.uint8), 0)) for t, b in r.sample(rows, min(n, len(rows)))]
    school = []
    while len(school) < n:
        t = canonical(formula(r))
        g = draw(join(t), UNSEEN, 150)
        if g is not None and len(t) < MAX_LEN - 2:
            school.append((t, worn(g, r)))
    return {"im2latex": tex, "school": school}


def export(model, vocab: dict[str, int], out: Path, scores: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    m = model.cpu().float().eval()
    x = torch.zeros(1, 1, 64, 320)
    enc, step = EncoderExport(m).eval(), StepExport(m).eval()
    kw = dict(opset_version=17, dynamo=False)
    with torch.no_grad():
        ck, cv = enc(x)
        torch.onnx.export(enc, (x,), str(out / "encoder.onnx"), input_names=["images"], output_names=["cross_k", "cross_v"],
                          dynamic_axes={"images": {2: "h", 3: "w"}, "cross_k": {3: "n"}, "cross_v": {3: "n"}}, **kw)
        past = torch.zeros(LAYERS, 1, HEADS, 2, DIM // HEADS)
        torch.onnx.export(step, (torch.ones(1, 1, dtype=torch.long), ck, cv, past, past), str(out / "step.onnx"),
                          input_names=["token", "cross_k", "cross_v", "past_k", "past_v"], output_names=["logits", "k", "v"],
                          dynamic_axes={"cross_k": {3: "n"}, "cross_v": {3: "n"}, "past_k": {3: "t"}, "past_v": {3: "t"}, "k": {3: "t1"}, "v": {3: "t1"}}, **kw)
    (out / "formula.json").write_text(json.dumps({"vocab": list(vocab), "max_len": MAX_LEN, "layers": LAYERS, "heads": HEADS, "dim": DIM,
                                                  "scores": scores}, ensure_ascii=False), encoding="utf-8")
    from .infer import FormulaReader as Onnx
    o = Onnx(out)
    r = random.Random(1)
    same = 0
    for _ in range(8):                                    # the ONNX model must read what the PyTorch model reads
        g = None
        while g is None:
            g = draw(join(canonical(formula(r))), "cm", 150)
        x = prepare(g)
        names = list(vocab)
        want = [names[i] for i in greedy(m, torch.from_numpy(x), lambda: torch.autocast("cpu", enabled=False))[0]]
        same += o._read(x)[0] == want
    print(f"exported to {out}: {sum(f.stat().st_size for f in out.glob('*.onnx')) / 1e6:.1f} MB, ONNX = PyTorch on {same} of 8 formulas", flush=True)
    if same < 7:
        raise SystemExit("the ONNX model reads other text than the PyTorch model")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("im2latex"), help="folder with the parquet files; downloaded when missing")
    ap.add_argument("--hub", default=None, help="model repo for checkpoints (private)")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=max(2, min(16, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--val", type=int, default=800)
    ap.add_argument("--limit", type=int, default=0, help="only this many im2latex rows (smoke test)")
    a = ap.parse_args()
    a.out = a.out.expanduser()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (lambda: torch.autocast("cuda", torch.bfloat16)) if dev == "cuda" else (lambda: torch.autocast("cpu", enabled=False))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    rows = load_rows("train", a.data)
    if a.limit:
        rows = rows[: a.limit]
    last, vf = a.out / "last.pt", a.out / "vocab.json"
    if vf.exists():
        vocab = json.loads(vf.read_text())
    else:
        r, c = random.Random(0), Counter(t for x, _ in rows for t in x)
        c.update(t for _ in range(20000) for t in canonical(formula(r)))
        vocab = {t: i for i, t in enumerate(SPECIAL + sorted(t for t, n in c.items() if n >= (1 if a.limit else 5)))}
        vf.write_text(json.dumps(vocab, ensure_ascii=False))
    print(f"{len(rows):,} im2latex formulas, {len(vocab)} tokens, {a.workers} workers, {dev}", flush=True)
    model = FormulaReader(len(vocab)).to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    decay = [p for p in model.parameters() if p.ndim >= 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), fused=dev == "cuda")
    step, best = 0, None
    if last.exists():
        s = torch.load(last, map_location=dev, weights_only=True)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        ema, step, best = s["ema"], s["step"], s["best"]
        print(f"going on from step {step}", flush=True)
    val = validation(a.data, a.val)
    dl = iter(torch.utils.data.DataLoader(Data(rows, vocab, a.batch, 0), batch_size=None, num_workers=a.workers,
                                          pin_memory=dev == "cuda", prefetch_factor=6 if a.workers else None,
                                          multiprocessing_context="spawn" if a.workers else None))   # forked workers can hang
    warm, t0, wait, seen, run = max(1, min(1000, a.steps // 10)), time.time(), 0.0, 0, 0.0

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step, "best": best}, str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)

    while step < a.steps:
        t = time.time()
        img, ids = next(dl)
        wait += time.time() - t
        img, ids = img.to(dev, non_blocking=True), ids.to(dev, non_blocking=True)
        lr = a.lr * min(1, (step + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, step / a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        with amp():
            z = model(img, ids[:, :-1])
        loss = F.cross_entropy(z.float().flatten(0, 1), ids[:, 1:].flatten(), ignore_index=0, label_smoothing=0.05)
        if not torch.isfinite(loss):
            raise SystemExit(f"the loss is {loss.item()} at step {step}: stopped. Start again with a smaller --lr")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        d = min(0.9995, (step + 1) / (step + 10))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 1 - d) if v.is_floating_point() else ema[k].copy_(v)
        run += loss.detach()
        seen += len(img)
        if step % min(200, max(1, a.steps // 10)) == 0:
            n, el = min(200, max(1, a.steps // 10)), time.time() - t0
            print(f"[step {step}/{a.steps}] loss {float(run) / n:.3f}  {seen / el:.0f} formulas/s  waiting for data {100 * wait / el:.0f}%  "
                  f"about {(a.steps - step) * el / n / 60:.0f} min left", flush=True)
            t0, wait, seen, run = time.time(), 0.0, 0, 0.0
        if step % a.eval_every == 0 or step == a.steps:
            keep = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema), model.eval()
            s = {k: score(model, v, vocab, dev, amp) for k, v in val.items()}
            m = sum(x["exact"] for x in s.values())
            print(f"[val at step {step}] " + "  ".join(f"{k}: {x['exact']}% read exactly, {x['token_error']}% wrong tokens" for k, x in s.items()), flush=True)
            if best is None or m >= best["sum"]:
                best = {"sum": m, "step": step, "scores": s}
                torch.save({"model": ema, "scores": s, "step": step}, a.out / "best.pt")
            model.load_state_dict(keep), model.train()
            save()
            t0, wait = time.time(), 0.0
        elif step % 1000 == 0:
            save()
    b = torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(b["model"])
    export(model, vocab, a.out / "onnx", b["scores"])
    if a.hub:
        from huggingface_hub import HfApi
        for tries in range(5):
            try:
                HfApi().upload_folder(folder_path=str(a.out), path_in_repo="formula", repo_id=a.hub, allow_patterns=["best.pt", "vocab.json", "onnx/*"])
                print(f"uploaded to {a.hub}/formula", flush=True)
                break
            except Exception as e:                        # noqa: BLE001
                print(f"upload failed ({type(e).__name__}), try {tries + 1} of 5", flush=True)
                time.sleep(20)
        else:
            raise SystemExit(f"trained but not uploaded: copy {a.out / 'onnx'} and best.pt by hand before you destroy the machine")
    print(f"formula reader done: best at step {b['step']}, {json.dumps(b['scores'])}", flush=True)


if __name__ == "__main__":
    main()
