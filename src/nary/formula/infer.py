"""Read a formula picture with the ONNX model. numpy, OpenCV and onnxruntime only.

    reader = FormulaReader("formula/")           # encoder.onnx, step.onnx, formula.json
    reader.read(gray)  ->  {"latex": "x^2+1", "confidence": 0.97}
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

MAX_H, MAX_W, MARGIN = 128, 768, 6
SIZES = (1.0, 0.75)             # a formula is read at these sizes and the surer answer is kept


def ink(gray: np.ndarray) -> np.ndarray:
    """Grey picture -> ink strength 0..1, with shadows and the paper's shade taken out."""
    g = gray.astype(np.float32)
    k = max(15, min(gray.shape) // 2 * 2 + 1)
    paper = cv2.blur(cv2.dilate(cv2.blur(g, (3, 3)), np.ones((k, k), np.uint8)), (k, k), borderType=cv2.BORDER_REPLICATE)
    d = np.maximum(paper - g, 0)
    return np.clip(d / max(20.0, float(np.percentile(d, 99.5))), 0, 1)


def ink_box(strength: np.ndarray) -> tuple[int, int, int, int] | None:
    """The part of the picture that holds strokes; single specks of noise do not count."""
    b = cv2.blur(strength, (3, 3), borderType=cv2.BORDER_REPLICATE)
    dark = b > max(0.16, 2.5 * float(np.median(b)))
    ys, xs = np.flatnonzero(dark.any(1)), np.flatnonzero(dark.any(0))
    return None if not len(ys) else (max(0, int(xs[0]) - 1), max(0, int(ys[0]) - 1), int(xs[-1]) + 2, int(ys[-1]) + 2)


def prepare(gray: np.ndarray, size: float = 1.0, max_h: int = MAX_H, max_w: int = MAX_W) -> np.ndarray | None:
    """grey uint8 -> (1, 1, H, W) float32, 1 = ink, cut to the ink, no larger than max_h x max_w, sides multiples of 32."""
    x = ink(gray)
    b = ink_box(x)
    if b is None:
        return None
    x = x[b[1]:b[3], b[0]:b[2]]
    h, w = x.shape
    s = min((max_h - 2 * MARGIN) / h, (max_w - 2 * MARGIN) / w, 1.6) * size
    x = cv2.resize(x, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    H, W = -(-(x.shape[0] + 2 * MARGIN) // 32) * 32, -(-(x.shape[1] + 2 * MARGIN) // 32) * 32
    out = np.zeros((H, W), np.float32)
    y = (H - x.shape[0]) // 2
    out[y:y + x.shape[0], MARGIN:MARGIN + x.shape[1]] = x
    return out[None, None]


class FormulaReader:
    def __init__(self, folder: str | Path, threads: int = 0):
        import onnxruntime as ort
        d = Path(folder)
        meta = json.loads((d / "formula.json").read_text(encoding="utf-8"))
        self.vocab, self.max_len, self.shape = meta["vocab"], meta["max_len"], (meta["layers"], 1, meta["heads"], 0, meta["dim"] // meta["heads"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        load = lambda n: ort.InferenceSession(str(d / n), so, providers=["CPUExecutionProvider"])
        self.encoder, self.step = load("encoder.onnx"), load("step.onnx")

    def _read(self, x: np.ndarray) -> tuple[list[str], float]:
        ck, cv = self.encoder.run(None, {"images": x})
        pk, pv = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        tok, out, logp = 1, [], []                       # 0 = pad, 1 = start, 2 = end, 3 = unknown
        for _ in range(self.max_len - 1):
            z, pk, pv = self.step.run(None, {"token": np.array([[tok]], np.int64), "cross_k": ck, "cross_v": cv, "past_k": pk, "past_v": pv})
            z = z[0].astype(np.float64)
            z[[0, 1, 3]] = -1e9
            tok = int(z.argmax())
            logp.append(float(z[tok] - np.log(np.exp(z - z.max()).sum()) - z.max()))
            if tok == 2:
                break
            out.append(self.vocab[tok])
        return out, float(np.exp(np.mean(logp))) * (1.0 if tok == 2 else 0.3)

    def read(self, gray: np.ndarray, sizes=SIZES) -> dict:
        from .tex import balanced, join
        best = {"latex": "", "confidence": 0.0}
        for s in sizes:
            x = prepare(gray, s)
            if x is None:
                break
            toks, c = self._read(x)
            c *= 1.0 if balanced(toks) else 0.5
            if c > best["confidence"]:
                best = {"latex": join(toks), "confidence": round(c, 4)}
            if c > 0.97:
                break
        return best
