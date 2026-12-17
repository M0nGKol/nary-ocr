"""Calibrate line confidence: the chance that a line is read exactly right (Phase 1, step 7).

    # 1. read the dev pages with the page reader and keep every detected line that matches a true line
    python scripts/calibrate.py collect --model outputs/onnx/phase2_edudoc_small \
        --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
        --pages data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl
    # 2. fit a small logistic model on half of the pages, report on the other half, then fit on all
    #    and write it into the model folder's nary.json (--write)
    python scripts/calibrate.py fit --model outputs/onnx/phase2_edudoc_small --write

Only dev pages: never KHOB or the KhmerEduDoc test sets (refused), and not KhmerEduDoc dev either (no
line boxes to match). A line counts as right when its text equals the true text after Khmer
normalisation with dot runs collapsed (the training labels' rule), spaces ignored. Lines are split into fit and
check halves by page, so lines of one page never sit on both sides.

Inputs (nary.infer.feature): min / mean = log of the lowest / mean top probability of the character
frames, path = mean log top probability over all frames, chars = log of the characters read. A few
logistic models over them are fitted on the fit half; the one with the lowest log loss on the check
half is refitted on all lines and kept. A line is right when its characters equal the true ones
(spaces ignored: Khmer spacing in labels is not reliable; dot runs collapsed). Reported: log loss,
ECE (10 equal-width bins), AUROC, and how right the lines at confidence >= 0.9 and < 0.5 are,
overall and per page set.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

LOCKED = ("khob", "khmeredudoc")
BINS = 10


def _half(key: str) -> str:
    return "fit" if int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 2 == 0 else "check"


def collect(a) -> None:
    from predict_pages import load_gray, straighten

    from nary.detect.infer import Detector
    from nary.detect.postprocess import reading_order
    from nary.infer import Reader, to_height
    from nary.pages import _norm, load_pages, match
    reader = Reader(a.model, int8=not a.fp32, threads=a.threads)
    detector = Detector(a.detector, threads=a.threads or None)
    out = Path(a.out or Path(a.model) / "calibration_lines.jsonl")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for path in a.pages:
            pages = load_pages(path)
            if any(str(p.get("set", "")).startswith(LOCKED) for p in pages.values()):
                raise SystemExit(f"{path}: test pages and KhmerEduDoc pages are not used for calibration")
            t0 = time.time()
            for page in pages.values():
                gray = load_gray(page["image"])
                found = detector(gray)
                order = reading_order([q for q, _ in found])
                crops, polys = [], []
                for i in order:
                    c = straighten(gray, found[i][0])
                    if c is not None:
                        crops.append(to_height(c))
                        polys.append(np.round(found[i][0], 1).tolist())
                res = reader.read_scored(crops, page.get("modality", "print")) if crops else []
                pred = [{"polygon": q} for q in polys]
                for gi, pj, iou in match(page["lines"], pred):
                    g = page["lines"][gi]
                    if g.get("ignore"):
                        continue
                    r = res[pj]
                    t, p = _norm(g["text"], "collapse"), _norm(r["text"], "collapse")
                    f.write(json.dumps({"set": page.get("set", Path(path).stem), "key": page["key"],
                                        "gt": t, "pred": p, "right": t == p, "chars": len(t),
                                        "width": crops[pj].shape[1], "reread": r["reread"],
                                        "scores": r["scores"], "iou": round(iou, 3)}, ensure_ascii=False) + "\n")
                    n += 1
            print(f"{Path(path).stem}: {len(pages)} pages ({time.time() - t0:.0f} s), {n} lines so far", flush=True)
    print(f"-> {out}")


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def report(p: np.ndarray, y: np.ndarray) -> dict:
    eps = 1e-9
    ll = float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean())
    edges = np.linspace(0, 1, BINS + 1)
    ece, rows = 0.0, []
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "lines": int(m.sum()), "confidence": round(float(p[m].mean()), 3),
                         "right": round(float(y[m].mean()), 3)})
    order = np.argsort(-p)
    ys = y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    auroc = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(tp / max(tp[-1], 1), fp / max(fp[-1], 1))) if 0 < y.sum() < len(y) else float("nan")
    hi, lo = p >= 0.9, p < 0.5
    return {"lines": len(y), "right": round(float(y.mean()), 4), "log_loss": round(ll, 4),
            "ece": round(float(ece), 4), "auroc": round(auroc, 4),
            "share_ge_0.9": round(float(hi.mean()), 3), "right_ge_0.9": round(float(y[hi].mean()), 4) if hi.any() else None,
            "share_lt_0.5": round(float(lo.mean()), 3), "right_lt_0.5": round(float(y[lo].mean()), 4) if lo.any() else None,
            "bins": rows}


MODELS = (("min",), ("min", "mean"), ("min", "mean", "chars"), ("min", "mean", "path", "chars"))


def logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 100) -> np.ndarray:
    """Weights (last = bias) of a logistic model by Newton's method, a little L2 for stability."""
    X1 = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = _sig(X1 @ w)
        g = X1.T @ (p - y) + l2 * w
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def fit(a) -> None:
    from nary.infer import feature
    path = Path(a.lines or Path(a.model) / "calibration_lines.jsonl")
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    for r in rows:
        r["scores"].setdefault("chars", len(r["pred"]))
    # right = same characters; spaces do not count (Khmer spacing in the labels is not reliable)
    y = np.array(["".join(r["gt"].split()) == "".join(r["pred"].split()) for r in rows], float)
    half = np.array([_half(r["key"]) for r in rows])
    sets = np.array([r["set"] for r in rows])
    fit_, check = half == "fit", half == "check"

    def X(names):
        return np.array([[feature(r["scores"], n) for n in names] for r in rows])

    results = {}
    for names in MODELS:
        Xn = X(names)
        w = logistic(Xn[fit_], y[fit_])
        p = _sig(Xn @ w[:-1] + w[-1])
        results[names] = {"w": w, "check": report(p[check], y[check]),
                          "check_by_set": {s: report(p[check & (sets == s)], y[check & (sets == s)])["ece"]
                                           for s in sorted(set(sets))}}
    raw = np.array([r["scores"]["mean"] for r in rows])
    best = min(results, key=lambda k: results[k]["check"]["log_loss"])
    Xb = X(best)
    w = logistic(Xb, y)
    p = _sig(Xb @ w[:-1] + w[-1])
    cal = {"features": list(best), "weights": [round(float(v), 6) for v in w[:-1]], "bias": round(float(w[-1]), 6)}
    summary = {"lines": len(rows), "fit_lines": int(fit_.sum()), "check_lines": int(check.sum()),
               "right": round(float(y.mean()), 4), "uncalibrated_check": report(raw[check], y[check]),
               "models": {"+".join(k): v["check"] | {"ece_by_set": v["check_by_set"]} for k, v in results.items()},
               "chosen": cal, "by_set_all_lines": {s: report(p[sets == s], y[sets == s]) for s in sorted(set(sets))}}
    print(f"{len(rows)} lines ({summary['fit_lines']} fit / {summary['check_lines']} check), {y.mean():.1%} read right")
    print(f"{'scores (check half)':24s} {'log loss':>9s} {'ECE':>7s} {'AUROC':>7s}  {'>=0.9: share / right':>21s}  ECE by set")
    show = {"uncalibrated mean": (summary["uncalibrated_check"], {})}
    show |= {"+".join(k): (v["check"], v["check_by_set"]) for k, v in results.items()}
    for k, (r, by) in show.items():
        sets_txt = " ".join(f"{s.split('_')[0]} {e:.3f}" for s, e in by.items())
        print(f"{k:24s} {r['log_loss']:9.4f} {r['ece']:7.4f} {r['auroc']:7.4f}  {r['share_ge_0.9']:>8} / {r['right_ge_0.9']}  {sets_txt}")
    print(f"chosen: {'+'.join(best)} (refit on all lines): {cal}")
    for s, r in summary["by_set_all_lines"].items():
        print(f"  {s:16s} {r['lines']:5d} lines, right {r['right']:.1%}, ECE {r['ece']:.4f}, "
              f">=0.9: {r['share_ge_0.9']:.0%} of lines, {r['right_ge_0.9']} right; <0.5: {r['share_lt_0.5']:.0%}, {r['right_lt_0.5']} right")
    (path.parent / "calibration.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if a.write:
        meta_path = Path(a.model) / "nary.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["calibration"] = cal | {"lines": len(rows), "sets": sorted(set(sets)),
                                     "ece_check": results[best]["check"]["ece"],
                                     "means": "chance that the line is read right (spaces ignored, dot runs collapsed)"}
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote calibration into {meta_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--detector", required=True)
    c.add_argument("--pages", nargs="+", required=True)
    c.add_argument("--out")
    c.add_argument("--threads", type=int, default=0)
    c.add_argument("--fp32", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--model", required=True)
    f.add_argument("--lines", help="default: <model>/calibration_lines.jsonl")
    f.add_argument("--write", action="store_true", help="store the result in <model>/nary.json")
    a = ap.parse_args()
    (collect if a.cmd == "collect" else fit)(a)


if __name__ == "__main__":
    main()
