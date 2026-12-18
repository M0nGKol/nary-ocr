"""Run the line detector on a page, and export it to ONNX.

    from nary.detect.infer import Detector
    det = Detector("outputs/onnx/detect_small/detect.onnx")      # or a .ckpt / "repo:path.ckpt"
    lines = det(gray)        # [(polygon 4x2 in page pixels, tl/tr/br/bl; score), ...]

    python -m nary.detect.infer export checkpoints/detect_small/best.ckpt --out outputs/onnx/detect_small
    python -m nary.detect.infer bench outputs/onnx/detect_small/detect.onnx --threads 2

The page is resized so its long side is `long_side` (default 1024) and padded to multiples of 32;
the model returns the probability map, postprocess.boxes turns it into polygons.

Small print (a two-page spread, a dense table): when the page was shrunk to fit `long_side` and
more than MISSED_INK of its ink lies outside the lines found, the detector runs again with the page
at up to twice the size (at most its own size) and the two passes are merged: every line from the
larger pass, plus lines from the first pass that no larger-pass line covers (very large headings,
which grow past the sizes the detector was trained on).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .image import resize_pad
from .postprocess import boxes

POST = {"thresh": 0.3, "box_thresh": 0.5, "min_core": 1.5, "edge": 2.0}
MISSED_INK = 0.2
COVER = 0.5


def missed_ink(gray: np.ndarray, polys: list[np.ndarray], size: int = 768) -> float:
    """Share of the page's dark ink outside the given line polygons (at a small size, quickly)."""
    import cv2
    h, w = gray.shape
    s = size / max(h, w)
    small = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(small, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    # drop page edges and ruling: long thin components are not text
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big = (st[:, 2] > 0.25 * small.shape[1]) | (st[:, 3] > 0.25 * small.shape[0])
    big[0] = True
    ink[big[lab]] = 0
    total = int(ink.sum())
    if total == 0:
        return 0.0
    cover = np.zeros_like(ink)
    for p in polys:
        cv2.fillPoly(cover, [np.round(p * s).astype(np.int32)], 1)
    return float((ink & (1 - cover)).sum()) / total


def _box(q: np.ndarray) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def _inside(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's bounding box that lies inside b's bounding box."""
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    return iw * ih / max((ax1 - ax0) * (ay1 - ay0), 1.0) if iw > 0 and ih > 0 else 0.0


def _covered(q: np.ndarray, others: list[np.ndarray]) -> bool:
    """True if more than COVER of q's bounding box lies inside one of the others' boxes."""
    return any(_inside(q, o) > COVER for o in others)


def merge_passes(big: list, found: list) -> list:
    """Boxes of the second (larger) pass plus first-pass boxes it did not find. A first-pass line
    that the second pass split into pieces (two or more boxes, each mostly inside it, together
    covering most of it) is kept whole and the pieces are dropped; otherwise a first-pass box
    inside one second-pass box is dropped, as before."""
    drop, extra = set(), []
    polys = [q for q, _ in big]
    for q, sc in found:
        pieces = [i for i, o in enumerate(polys) if _inside(o, q) >= 0.7]
        if len(pieces) >= 2 and _union_cover(q, [polys[i] for i in pieces]) > COVER:
            drop.update(pieces)
            extra.append((q, sc))
        elif not _covered(q, polys):
            extra.append((q, sc))
    return [b for i, b in enumerate(big) if i not in drop] + extra


def _union_cover(q: np.ndarray, others: list[np.ndarray]) -> float:
    """Share of q's area inside the others taken together (rasterised small)."""
    import cv2
    x0, y0, x1, y1 = _box(q)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    s = min(1.0, 256 / max(w, h))
    own = np.zeros((max(1, round(h * s)), max(1, round(w * s))), np.uint8)
    cv2.fillPoly(own, [np.round((q - [x0, y0]) * s).astype(np.int32)], 1)
    cover = np.zeros_like(own)
    for o in others:
        cv2.fillPoly(cover, [np.round((o - [x0, y0]) * s).astype(np.int32)], 1)
    area = int(own.sum())
    return int((own & cover).sum()) / area if area else 0.0


def load_model(source: str):
    from .. import checkpoint as ckpt
    from .model import LineDetector
    ck = ckpt.read(source)
    cfg = ck.get("nary_cfg") or {}
    model = LineDetector((cfg.get("model") or {}).get("size", "small"))
    model.load_state_dict(ckpt.model_state(ck), strict=True)
    return model.eval(), cfg


class Detector:
    def __init__(self, source: str, long_side: int = 1024, threads: int | None = None, post: dict | None = None,
                 second_pass: bool = True):
        self.long_side = long_side
        self.second_pass = second_pass
        self.last_passes = 1
        self.post = dict(POST, **(post or {}))
        self.onnx = str(source).endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
                so.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(str(source), so, providers=["CPUExecutionProvider"])
            meta = Path(source).with_name("detect.json")
            if meta.exists():
                self.post = dict(self.post, **json.loads(meta.read_text()).get("post", {}))
        else:
            import torch
            from .model import ExportWrapper
            model, cfg = load_model(source)
            self.post = dict(self.post, **(cfg.get("post") or {}), **(post or {}))
            self.net = ExportWrapper(model).eval()
            if threads:
                torch.set_num_threads(threads)

    def prob(self, gray: np.ndarray, long_side: int | None = None) -> tuple[np.ndarray, float]:
        img, s = resize_pad(gray, long_side or self.long_side, square=False)
        x = img[None, None].astype(np.float32)
        if self.onnx:
            p = self.sess.run(None, {"image": x})[0]
        else:
            import torch
            with torch.inference_mode():
                p = self.net(torch.from_numpy(x)).numpy()
        h, w = gray.shape
        return p[0, 0, : max(1, round(h * s)), : max(1, round(w * s))], s

    def detect(self, gray: np.ndarray, long_side: int | None = None) -> list[tuple[np.ndarray, float]]:
        p, s = self.prob(gray, long_side)
        return [(q / s, score) for q, score in
                boxes(p, self.post["thresh"], self.post["box_thresh"], self.post["min_core"], edge=self.post.get("edge", 2.0))]

    def __call__(self, gray: np.ndarray) -> list[tuple[np.ndarray, float]]:
        found = self.detect(gray)
        self.last_passes = 1
        native = max(gray.shape)
        if not self.second_pass or native < 1.25 * self.long_side:
            return found
        if missed_ink(gray, [q for q, _ in found]) <= MISSED_INK:
            return found
        self.last_passes = 2
        big = self.detect(gray, min(native, 2 * self.long_side))
        return merge_passes(big, found)


def export(source: str, out: Path) -> Path:
    import torch
    from .model import ExportWrapper
    model, cfg = load_model(source)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "detect.onnx"
    x = torch.full((1, 1, 1024, 736), 200.0)
    net = ExportWrapper(model).eval()
    torch.onnx.export(net, (x,), str(path), input_names=["image"], output_names=["prob"],
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "prob": {0: "n", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    (out / "detect.json").write_text(json.dumps({"source": str(source), "size": (cfg.get("model") or {}).get("size", "small"),
                                                 "post": dict(POST, **(cfg.get("post") or {}))}, indent=1))
    import onnxruntime as ort
    net.eval()  # export restores the wrapper's mode, which would put batch norm in training mode
    with torch.inference_mode():
        ref = net(x).numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    print(f"exported {path} ({path.stat().st_size / 1e6:.1f} MB); max difference from torch {np.abs(ref - got).max():.2e}")
    return path


def bench(source: str, threads: int | None, long_side: int, runs: int = 5) -> None:
    det = Detector(source, long_side, threads)
    page = np.full((1754, 1240), 235, np.uint8)
    rng = np.random.default_rng(0)
    for y in range(120, 1650, 42):
        page[y:y + 22, 120:1120] = rng.integers(0, 120, (22, 1000))
    det(page)
    t = time.perf_counter()
    for _ in range(runs):
        found = det(page)
    ms = (time.perf_counter() - t) / runs * 1000
    print(f"{source}: A4 page at long side {long_side}, {threads or 'all'} threads: {ms:.0f} ms, {len(found)} lines")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("source")
    e.add_argument("--out", type=Path, default=Path("outputs/onnx/detect_small"))
    b = sub.add_parser("bench")
    b.add_argument("source")
    b.add_argument("--threads", type=int, default=None)
    b.add_argument("--long-side", type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.source, a.out)
    else:
        bench(a.source, a.threads, a.long_side)


if __name__ == "__main__":
    main()
