"""Read Khmer text from line images on CPU with the exported ONNX model.

    nary line1.png line2.png --model outputs/onnx/phase2_small [--modality print] [--fp32]
    from nary.infer import Reader; Reader("outputs/onnx/phase2_small").read(["line.png"])

A line is scaled to 48 px high and fitted to its width bucket the way training does (squeezed
at most 1.25x, otherwise padded on the right with its own background; wider lines are padded to a
multiple of 128). Lines of the same bucket are read in one batch; decoding is greedy CTC.
Dense lines (most CTC frames used) are read again at twice the width, unsqueezed; that read is
kept if it is longer and at least as sure: a line with more characters than frames loses some
otherwise, while a stretched tilted line can come out longer but wrong.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

HEIGHT = 48
BUCKETS = [128, 256, 384, 512, 640, 768, 1024, 1280]


def to_height(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    if h != HEIGHT:
        img = cv2.resize(img, (max(8, round(w * HEIGHT / h)), HEIGHT), interpolation=cv2.INTER_AREA)
    return img


def prepare(img: np.ndarray, stretch: float = 1.0) -> tuple[np.ndarray, int, int]:
    """(48, w) uint8 -> (48, bucket) uint8, the real width, the bucket. stretch > 1 widens the line
    first and never squeezes it."""
    from .data.shards import bucket_width, fit
    if stretch != 1.0:
        img = cv2.resize(img, (max(8, round(img.shape[1] * stretch)), HEIGHT), interpolation=cv2.INTER_CUBIC)
    w = img.shape[1]
    b = (bucket_width(w, BUCKETS) if stretch == 1.0 else bucket_width(w, BUCKETS, 1.0)) or int(math.ceil(w / 128) * 128)
    out, width = fit(img, b)
    return out, width, b


class Reader:
    def __init__(self, model_dir: str | Path, int8: bool = True, threads: int = 0,
                 stretch: float = 2.0, dense: float = 0.6):
        import onnxruntime as ort

        from .vocab import Vocab
        d = Path(model_dir)
        self.meta = json.loads((d / "nary.json").read_text(encoding="utf-8"))
        self.vocab = Vocab.load(d / "vocab.json")
        name = "model.int8.onnx" if int8 and (d / "model.int8.onnx").exists() else "model.onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(d / name), so, providers=["CPUExecutionProvider"])
        self.modalities = self.meta.get("modalities", ["print"])
        self.stretch, self.dense = stretch, dense

    def run(self, images: np.ndarray, widths: np.ndarray, modality: str = "print") -> list[tuple[str, float, float]]:
        """Texts, the share of their CTC frames that are not blank, and the mean top probability of those."""
        from .vocab import BLANK
        m = np.full(len(images), self.modalities.index(modality), np.int64)
        logits, lengths = self.session.run(None, {"images": images[:, None], "modality": m,
                                                  "widths": widths.astype(np.int64)})
        z = np.exp(logits - logits.max(-1, keepdims=True))
        top = (z.max(-1) / z.sum(-1))
        ids = logits.argmax(-1)
        out = []
        for row, q, k in zip(ids, top, lengths):
            nb = row[:k] != BLANK
            out.append((self.vocab.ctc_decode(row[:k].tolist()), float(nb.mean()) if k else 0.0,
                        float(q[:k][nb].mean()) if nb.any() else 0.0))
        return out

    def _batched(self, lines: list, modality: str, batch: int) -> list[tuple[str, float, float]]:
        out: list = [("", 0.0, 0.0)] * len(lines)
        order = sorted(range(len(lines)), key=lambda i: lines[i][2])
        i = 0
        while i < len(order):
            b = lines[order[i]][2]
            group = [j for j in order[i:i + batch] if lines[j][2] == b]
            res = self.run(np.stack([lines[j][0] for j in group]), np.array([lines[j][1] for j in group]), modality)
            for j, r in zip(group, res):
                out[j] = r
            i += len(group)
        return out

    def read(self, images, modality: str = "print", batch: int = 32) -> list[str]:
        gray = []
        for im in images:
            img = cv2.imread(str(im), cv2.IMREAD_GRAYSCALE) if isinstance(im, (str, Path)) else im
            if img is None:
                raise ValueError(f"cannot read {im}")
            gray.append(to_height(img))
        first = self._batched([prepare(g) for g in gray], modality, batch)
        out = [t for t, _, _ in first]
        if self.stretch and self.stretch != 1.0:
            again = [i for i, (_, d, _) in enumerate(first) if d >= self.dense]
            wide = self._batched([prepare(gray[i], self.stretch) for i in again], modality, batch) if again else []
            for i, (t, _, c) in zip(again, wide):
                if len(t) > len(out[i]) and c >= first[i][2]:
                    out[i] = t
        return out


def read(images, model_path: str | None = None, modality: str = "print") -> list[str]:
    return Reader(model_path or "outputs/onnx/model").read(images, modality)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="outputs/onnx/model")
    ap.add_argument("--modality", default="print")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--no-retry", action="store_true", help="do not read dense lines again at 2x width")
    a = ap.parse_args()
    reader = Reader(a.model, int8=not a.fp32, stretch=1.0 if a.no_retry else 2.0)
    for path, text in zip(a.images, reader.read(a.images, a.modality)):
        print(f"{path}\t{text}")


if __name__ == "__main__":
    main()
