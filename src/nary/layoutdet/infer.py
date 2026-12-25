"""Layout detector inference: ONNX on CPU (or a .ckpt), export, scoring and drawing.

    python -m nary.layoutdet.infer export checkpoints/layout_small/best.ckpt --out outputs/onnx/layout_small
    python -m nary.layoutdet.infer bench outputs/onnx/layout_small/layout.onnx --threads 2
    python -m nary.layoutdet.infer score outputs/onnx/layout_small/layout.onnx --pages data/layout/rendered/val/layout.jsonl
    python -m nary.layoutdet.infer draw outputs/onnx/layout_small/layout.onnx page.jpg --out page_layout.jpg

    from nary.layoutdet.infer import LayoutDetector
    regions = LayoutDetector("layout.onnx")(gray)   # [{"label", "box": [x0, y0, x1, y1], "score"}]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..layout import LABELS
from .targets import decode

POST = {"thresh": 0.3, "nms_iou": 0.7}
COLOURS = {"title": (200, 0, 0), "heading": (230, 120, 0), "paragraph": (0, 140, 0), "list_item": (0, 160, 160),
           "table": (160, 0, 160), "formula": (0, 0, 220), "header": (120, 120, 120), "footer": (120, 120, 120),
           "form_key": (90, 60, 200), "form_value": (40, 130, 220), "caption": (180, 140, 0),
           "footnote": (100, 100, 200), "picture": (200, 0, 120), "figure": (150, 60, 0), "stamp": (220, 0, 0),
           "signature": (0, 90, 0), "ornament": (160, 160, 0)}


def load_model(source: str):
    from .. import checkpoint as ckpt
    from .model import LayoutDetector as Net
    ck = ckpt.read(source)
    cfg = ck.get("nary_cfg") or {}
    model = Net((cfg.get("model") or {}).get("size", "small"))
    model.load_state_dict(ckpt.model_state(ck), strict=True)
    return model.eval(), cfg


def prepare(gray: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    s = long_side / max(gray.shape)
    img = cv2.resize(gray, (max(1, round(gray.shape[1] * s)), max(1, round(gray.shape[0] * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    H, W = (img.shape[0] + 31) // 32 * 32, (img.shape[1] + 31) // 32 * 32
    canvas = np.full((H, W), 255, np.uint8)
    canvas[: img.shape[0], : img.shape[1]] = img
    return canvas, s


class LayoutDetector:
    def __init__(self, source: str, long_side: int = 1024, threads: int | None = None, post: dict | None = None):
        self.long_side = long_side
        self.post = dict(POST, **(post or {}))
        self.onnx = str(source).endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
            self.sess = ort.InferenceSession(str(source), so, providers=["CPUExecutionProvider"])
            meta = Path(source).with_name("layout.json")
            if meta.exists():
                self.post = dict(self.post, **json.loads(meta.read_text()).get("post", {}), **(post or {}))
        else:
            import torch

            from .model import ExportWrapper
            model, cfg = load_model(source)
            self.post = dict(self.post, **{k: v for k, v in (cfg.get("post") or {}).items() if k in POST}, **(post or {}))
            self.net = ExportWrapper(model).eval()
            if threads:
                torch.set_num_threads(threads)

    def outputs(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        img, s = prepare(gray, self.long_side)
        x = img[None, None].astype(np.float32)
        if self.onnx:
            heat, size, off = self.sess.run(None, {"image": x})
        else:
            import torch
            with torch.inference_mode():
                heat, size, off = (t.numpy() for t in self.net(torch.from_numpy(x)))
        return heat[0], size[0], off[0], s

    def __call__(self, gray: np.ndarray, thresh: float | None = None) -> list[dict]:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        heat, size, off, s = self.outputs(gray)
        found = decode(heat, size, off, thresh=self.post["thresh"] if thresh is None else thresh,
                       nms_iou=self.post["nms_iou"], scale=s)
        H, W = gray.shape
        return [{"label": LABELS[lab], "score": round(score, 3),
                 "box": [round(float(np.clip(b[0], 0, W)), 1), round(float(np.clip(b[1], 0, H)), 1),
                         round(float(np.clip(b[2], 0, W)), 1), round(float(np.clip(b[3], 0, H)), 1)]}
                for b, lab, score in found]


def draw(gray: np.ndarray, regions: list[dict]) -> np.ndarray:
    v = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    t = max(2, round(max(v.shape[:2]) / 700))
    for r in regions:
        c = COLOURS.get(r["label"], (0, 0, 0))[::-1]
        x0, y0, x1, y1 = (int(round(float(x))) for x in r["box"])  # noqa: RUF046
        cv2.rectangle(v, (x0, y0), (x1, y1), c, t)
        label = f"{r['label']} {r['score']:.2f}" if "score" in r else r["label"]
        cv2.putText(v, label, (x0 + 2, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, c, max(1, t // 2))
    return v


def export(source: str, out: Path) -> Path:
    import torch

    from .model import ExportWrapper
    model, cfg = load_model(source)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "layout.onnx"
    x = torch.full((1, 1, 1024, 736), 200.0)
    net = ExportWrapper(model).eval()
    names = ["heat", "size", "offset"]
    torch.onnx.export(net, (x,), str(path), input_names=["image"], output_names=names,
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, **{k: {0: "n", 2: "h4", 3: "w4"} for k in names}},
                      opset_version=17, dynamo=False)
    post = dict(POST, **{k: v for k, v in (cfg.get("post") or {}).items() if k in POST})
    (out / "layout.json").write_text(json.dumps({"source": str(source), "labels": list(LABELS),
                                                 "size": (cfg.get("model") or {}).get("size", "small"), "post": post}, indent=1))
    import onnxruntime as ort
    net.eval()
    with torch.inference_mode():
        ref = net(x)[0].numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    print(f"exported {path} ({path.stat().st_size / 1e6:.1f} MB); max difference from torch {np.abs(ref - got).max():.2e}")
    return path


def score(source: str, pages: list[Path], long_side: int, limit: int | None = None) -> dict:
    """mAP@0.5 and precision / recall of a model on layout page files (nary.layoutdet.metrics)."""
    from ..layout import load_layout
    from .dataset import LABEL_ID
    from .metrics import LayoutScore, table
    from .targets import page_boxes
    det = LayoutDetector(source, long_side)
    out = {}
    for f in pages:
        sc = LayoutScore(LABELS, thresh=det.post["thresh"])
        t0, n = time.perf_counter(), 0
        for p in list(load_layout(f).values())[:limit]:
            gray = cv2.imread(p["image"], cv2.IMREAD_GRAYSCALE)
            heat, size, off, s = det.outputs(gray)
            pred = decode(heat, size, off, thresh=0.05, nms_iou=det.post["nms_iou"], scale=s)
            gt, ids = page_boxes(p["regions"] + p.get("items", []), LABEL_ID, s)   # same size cut as training
            sc.add(pred, gt / s, ids)
            n += 1
        summ = sc.summary()
        print(f"== {f} ({n} pages, {(time.perf_counter() - t0) / max(n, 1):.2f} s/page)\n{table(summ)}\n", flush=True)
        out[str(f)] = summ
    return out


def bench(source: str, threads: int | None, long_side: int, runs: int = 5) -> None:
    det = LayoutDetector(source, long_side, threads)
    page = np.full((1754, 1240), 235, np.uint8)
    rng = np.random.default_rng(0)
    for y in range(120, 1650, 42):
        page[y:y + 22, 120:1120] = rng.integers(0, 120, (22, 1000))
    det(page)
    t = time.perf_counter()
    for _ in range(runs):
        found = det(page)
    ms = (time.perf_counter() - t) / runs * 1000
    print(f"{source}: A4 page at long side {long_side}, {threads or 'all'} threads: {ms:.0f} ms, {len(found)} regions")



def _plain(o):
    """numpy numbers and arrays -> plain Python, for json.dumps."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("source")
    e.add_argument("--out", type=Path, default=Path("outputs/onnx/layout_small"))
    b = sub.add_parser("bench")
    b.add_argument("source")
    b.add_argument("--threads", type=int, default=None)
    b.add_argument("--long-side", type=int, default=1024)
    s = sub.add_parser("score")
    s.add_argument("source")
    s.add_argument("--pages", type=Path, nargs="+", required=True)
    s.add_argument("--long-side", type=int, default=1024)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--json", type=Path, default=None, help="also write the scores here")
    d = sub.add_parser("draw")
    d.add_argument("source")
    d.add_argument("images", type=Path, nargs="+")
    d.add_argument("--out", type=Path, default=Path("outputs/layout_draw"))
    d.add_argument("--long-side", type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.source, a.out)
    elif a.cmd == "bench":
        bench(a.source, a.threads, a.long_side)
    elif a.cmd == "score":
        res = score(a.source, a.pages, a.long_side, a.limit)
        if a.json:
            a.json.write_text(json.dumps(res, indent=1, default=_plain))
    else:
        det = LayoutDetector(a.source, a.long_side)
        a.out.mkdir(parents=True, exist_ok=True)
        for p in a.images:
            img = cv2.imread(str(p))
            regs = det(img)
            cv2.imwrite(str(a.out / f"{p.stem}_layout.jpg"), draw(img, regs), [cv2.IMWRITE_JPEG_QUALITY, 88])
            (a.out / f"{p.stem}_layout.json").write_text(json.dumps(regs, ensure_ascii=False, indent=1, default=_plain))
            print(f"{p}: {len(regs)} regions -> {a.out}")


if __name__ == "__main__":
    main()
