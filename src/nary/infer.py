"""Read Khmer text from line images on CPU with the exported ONNX model.

    nary line1.png line2.png --model outputs/onnx/phase2_small [--modality print] [--fp32]
    from nary.infer import Reader; Reader("outputs/onnx/phase2_small").read(["line.png"])

A line is scaled to 48 px high and fitted to its width bucket the way training does (squeezed
at most 1.25x, otherwise padded on the right with its own background; wider lines are padded to a
multiple of 128). Lines of the same bucket are read in one batch; decoding is greedy CTC.
Dense lines (at least 75% of CTC frames used) are read again at twice the width, unsqueezed; that
read is kept if it is longer and at least as sure: a line with more characters than frames loses
some otherwise, while a stretched tilted line can come out longer but wrong. (The threshold was
0.6 in v0.1; on the dev pages 0.75 reads as well (newspaper line CER 3.22% vs 3.24%) and spends 45%
less time reading newspaper pages, where a third of the lines passed 0.6.)

Each line also gets a confidence: the chance that the whole line is read exactly right. Raw scores
come from the CTC frames (mean and lowest top probability of the character frames, mean log top
probability of all frames) and the line's length; scripts/calibrate.py fits a small logistic model
on dev lines and stores it in the model folder's nary.json ("calibration"). Without it the
confidence is the mean top probability of the character frames, which is not calibrated.

Inside a line, every Khmer cluster (or other character) gets its own confidence: the top probability
of its CTC frames. That number is already honest on the dev pages (40,701 clusters: mean gap to the
real accuracy 0.07 points in 100), so it is used as it is. It points at the doubtful spots of a line;
it cannot show a character that is missing.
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
    from .lines import bucket_width, fit
    if stretch != 1.0:
        img = cv2.resize(img, (max(8, round(img.shape[1] * stretch)), HEIGHT), interpolation=cv2.INTER_CUBIC)
    w = img.shape[1]
    b = (bucket_width(w, BUCKETS) if stretch == 1.0 else bucket_width(w, BUCKETS, 1.0)) or int(math.ceil(w / 128) * 128)
    out, width = fit(img, b)
    return out, width, b


# Re-read a line at 2x width when at least this share of its CTC frames is not blank. Printed
# pages: 0.75 (same accuracy as 0.6 on newspaper_dev, 45% less reading time); photos and
# handwriting gain much more from the re-read: 0.6 (wild_khmer dev lines: 17.56% at 0.6 vs
# 17.99% at 0.75, docs/PAGES.md). A float in Reader(dense=...) sets every modality.
DENSE = {"print": 0.75, "generic": 0.75, "scene": 0.6, "handwriting": 0.6, "whiteboard": 0.6}
AUTO_MODALITIES = ("print", "scene")   # modality="auto" reads every line both ways
ROTATE_GAIN = 0.1                      # a turned read must be this much more confident to win


class Reader:
    def __init__(self, model_dir: str | Path, int8: bool = True, threads: int = 0,
                 stretch: float = 2.0, dense: float | dict | None = None):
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
        self.stretch, self.dense = stretch, DENSE if dense is None else dense

    def dense_for(self, modality: str) -> float:
        d = self.dense
        return float(d) if not isinstance(d, dict) else float(d.get(modality, d.get("print", 0.75)))

    def run(self, images: np.ndarray, widths: np.ndarray, modality: str = "print") -> list[tuple]:
        """Per line: text, the share of its CTC frames that are not blank, the mean top probability
        of those, and the raw confidence scores (scores())."""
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
            sc = scores(q[:k], nb)
            sc["clusters"] = cluster_scores(unit_scores(row[:k], q[:k], self.vocab.units))
            out.append((self.vocab.ctc_decode(row[:k].tolist()), float(nb.mean()) if k else 0.0,
                        float(q[:k][nb].mean()) if nb.any() else 0.0, sc))
        return out

    def _batched(self, lines: list, modality: str, batch: int) -> list[tuple]:
        out: list = [("", 0.0, 0.0, {})] * len(lines)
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
        return [r["text"] for r in self.read_scored(images, modality, batch)]

    def read_scored(self, images, modality: str = "print", batch: int = 32, rotate: float | None = None) -> list[dict]:
        """Per line {"text", "confidence", "clusters", "scores", "reread", "modality", "rotation", "tries"};
        clusters: [[text, confidence], ...], which joined give the line's text; tries:
        every read made of the line ({"modality", "rotation", "text", "confidence"}), the kept one included.
        reread: the 2x-wide read was kept. modality="auto": every line is read as print and as scene,
        and the more confident read is kept (twice the reading time). rotate=R: a crop more than R
        times as tall as it is wide is also read turned 90 degrees both ways (vertical text, a photo
        held sideways); a turned read is kept when it is at least ROTATE_GAIN more confident."""
        gray = []
        for im in images:
            img = cv2.imread(str(im), cv2.IMREAD_GRAYSCALE) if isinstance(im, (str, Path)) else im
            if img is None:
                raise ValueError(f"cannot read {im}")
            gray.append(img)
        variants = [(i, 0, g) for i, g in enumerate(gray)]
        if rotate:
            for i, g in enumerate(gray):
                if g.shape[0] > rotate * g.shape[1]:
                    variants += [(i, 90, cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)),
                                 (i, 270, cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE))]
        mods = AUTO_MODALITIES if modality == "auto" else (modality,)
        best: list = [None] * len(gray)
        tries: list[list[dict]] = [[] for _ in gray]
        for m in mods:
            res = self._read([to_height(v) for _, _, v in variants], m, batch)
            for (i, angle, _), r in zip(variants, res):
                r["modality"], r["rotation"] = m, angle
                tries[i].append({"modality": m, "rotation": angle, "text": r["text"], "confidence": r["confidence"]})
                cur = best[i]
                gain = ROTATE_GAIN if angle and (cur is None or not cur["rotation"]) else 0.0
                if cur is None or r["confidence"] > cur["confidence"] + gain:
                    best[i] = r
        for i, r in enumerate(best):
            r["tries"] = tries[i]
        return best

    def _read(self, gray: list, modality: str, batch: int) -> list[dict]:
        first = self._batched([prepare(g) for g in gray], modality, batch)
        best, reread = list(first), [False] * len(first)
        if self.stretch and self.stretch != 1.0:
            th = self.dense_for(modality)
            again = [i for i, r in enumerate(first) if r[1] >= th]
            wide = self._batched([prepare(gray[i], self.stretch) for i in again], modality, batch) if again else []
            for i, r in zip(again, wide):
                if len(r[0]) > len(best[i][0]) and r[2] >= first[i][2]:
                    best[i], reread[i] = r, True
        out = []
        for r, again in zip(best, reread):
            sc = {"mean": r[2], "dense": r[1], "chars": len(r[0]), **(r[3] if len(r) > 3 else {})}
            parts = [[c, round(p, 4)] for c, p in sc.pop("clusters", [])]
            out.append({"text": r[0], "confidence": self.confidence(sc), "clusters": parts, "scores": sc, "reread": again})
        return out

    def confidence(self, sc: dict) -> float:
        """Chance that the line is read exactly right (calibrated when nary.json has "calibration")."""
        cal = getattr(self, "meta", {}).get("calibration")
        if not cal:
            return round(float(sc.get("mean", 0.0)), 4)
        return round(calibrated(sc, cal), 4)


FEATURES = ("mean", "min", "path", "chars")


def calibrated(sc: dict, cal: dict) -> float:
    """sigmoid(sum of weight * feature + bias): a logistic model fitted by scripts/calibrate.py."""
    z = cal["bias"] + sum(w * feature(sc, f) for f, w in zip(cal["features"], cal["weights"]))
    return float(1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0))))


def unit_scores(ids: np.ndarray, top: np.ndarray, units: list[str]) -> list[tuple[str, float]]:
    """(unit, top probability) of every unit greedy CTC writes: the best frame of its run of equal ids."""
    out: list[tuple[str, float]] = []
    prev = -1
    for i, p in zip(ids.tolist(), top.tolist()):
        if i != prev and i >= SPECIAL:
            out.append((units[i], p))
        elif i == prev and i >= SPECIAL:
            out[-1] = (out[-1][0], max(out[-1][1], p))
        prev = i
    return out


SPECIAL = 5       # ids below this are <blank>, <pad>, ... (nary.vocab.SPECIALS)


def cluster_scores(units: list[tuple[str, float]]) -> list[list]:
    """Units (whole clusters or single code points) -> [[cluster, lowest probability of its units]]."""
    from .text import clusters
    owner = [i for i, (u, _) in enumerate(units) for _ in u]
    out, at = [], 0
    for c in clusters("".join(u for u, _ in units)):
        out.append([c, min(units[i][1] for i in owner[at:at + len(c)])])
        at += len(c)
    return out


# Clusters below this are listed as unsure in a page's lines and underlined in the demo. On held-out
# dev pages 0.7 marks 2.7% of the clusters: 54% of the marked ones are wrong, and 60% of all wrong
# ones are marked (0.5: 1.4%, 64%, 37%; 0.9: 5.4%, 38%, 84%).
UNSURE = 0.7


def unsure_spans(parts: list, thr: float = UNSURE) -> list[list]:
    """[[start, end, confidence], ...]: the spans of a line's text (character offsets) worth a second
    look; neighbours are joined, with the lowest confidence. Spaces never count."""
    out, at = [], 0
    for c, p in parts:
        if p < thr and c.strip():
            if out and out[-1][1] == at:
                out[-1] = [out[-1][0], at + len(c), min(out[-1][2], p)]
            else:
                out.append([at, at + len(c), p])
        at += len(c)
    return out


def scores(top: np.ndarray, nb: np.ndarray) -> dict:
    """Raw confidence scores of one line from its CTC frames: top = top probability per frame,
    nb = frame is not blank. min: lowest top probability of a character frame; path: mean log top
    probability over all frames (the best path's probability per frame)."""
    if not len(top):
        return {"min": 0.0, "path": -20.0}
    return {"min": float(top[nb].min()) if nb.any() else 0.0,
            "path": float(np.log(np.maximum(top, 1e-9)).mean())}


def feature(sc: dict, name: str) -> float:
    """A calibration input: log of the mean / lowest character-frame probability, path, or the log
    of the number of characters read (longer lines have more chances to hold one mistake)."""
    if name == "path":
        return float(sc.get("path", -20.0))
    if name == "chars":
        return float(math.log(max(int(sc.get("chars", 1)), 1)))
    return float(math.log(max(float(sc.get(name, 0.0)), 1e-6)))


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
