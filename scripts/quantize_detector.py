"""int8 detector: static quantisation of the detector ONNX, then accuracy and speed against float.

    python scripts/quantize_detector.py --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
        --calib data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl \
        --check data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl

Writes detect.int8.onnx next to the float model (QDQ format, per-channel weights, activations
calibrated on --calib-pages pages from the --calib files, every 2nd page so check pages are mostly
others). Then reports line detection P/R/F1 (IoU 0.5, nary.pages.match) and ms per page for both
models on the --check files, same images, same post-processing, 1 and all threads. Keep int8 only
if F1 drops by less than about 0.3 points. Dev pages only: test pages are refused.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LOCKED = ("khob", "khmeredudoc")


def calib_inputs(files: list[str], n: int, long_side: int) -> list[np.ndarray]:
    from nary.detect.image import resize_pad
    from nary.page import to_gray
    from nary.pages import load_pages
    out = []
    for f in files:
        pages = list(load_pages(f).values())[::2]
        for p in pages[: max(1, n // len(files))]:
            img, _ = resize_pad(to_gray(ROOT / p["image"] if not Path(p["image"]).is_absolute() else p["image"]),
                                long_side, square=False)
            out.append(img[None, None].astype(np.float32))
    return out


def quantize(src: Path, dst: Path, inputs: list[np.ndarray]) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"image": x} for x in inputs])

        def get_next(self):
            return next(self.it, None)

    pre = dst.with_name("detect.pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    op_types_to_quantize=["Conv", "ConvTranspose"])
    pre.unlink(missing_ok=True)


def check(model: Path, files: list[str], threads: int) -> dict:
    from nary.detect.infer import Detector
    from nary.page import to_gray
    from nary.pages import load_pages, match
    det = Detector(str(model), threads=threads or None)
    tp = fp = fn = 0
    ms = []
    for f in files:
        for p in load_pages(f).values():
            gray = to_gray(ROOT / p["image"])
            t0 = time.perf_counter()
            found = det(gray)
            ms.append(1000 * (time.perf_counter() - t0))
            gt = [x for x in p["lines"]]
            pairs = match(gt, [{"polygon": q} for q, _ in found])
            ok = sum(1 for i, _, _ in pairs if not gt[i].get("ignore"))
            tp += ok
            fn += sum(1 for x in gt if not x.get("ignore")) - ok
            fp += 0 if p.get("partial") else len(found) - len(pairs)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9),
            "ms_p50": float(np.median(ms)), "ms_p95": float(np.percentile(ms, 95)), "pages": len(ms)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, help="float detect.onnx")
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--calib-pages", type=int, default=60)
    ap.add_argument("--check", nargs="+", required=True)
    ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0], help="0 = all cores")
    ap.add_argument("--skip-quantize", action="store_true", help="only compare an existing detect.int8.onnx")
    a = ap.parse_args()
    for f in a.calib + a.check:
        if Path(f).stem.startswith(LOCKED):
            raise SystemExit(f"{f}: test pages are not used here")
    src = Path(a.detector)
    dst = src.with_name("detect.int8.onnx")
    if not a.skip_quantize:
        t0 = time.time()
        quantize(src, dst, calib_inputs(a.calib, a.calib_pages, a.long_side))
        print(f"wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB, float {src.stat().st_size / 1e6:.1f} MB, "
              f"{time.time() - t0:.0f} s)")
    for f in a.check:
        for th in a.threads:
            for name, m in (("float", src), ("int8", dst)):
                r = check(m, [f], th)
                print(f"{Path(f).stem:16s} {name:5s} threads={th or 'all'}: P {r['precision']:.2%} R {r['recall']:.2%} "
                      f"F1 {r['f1']:.2%}  {r['ms_p50']:.0f} ms/page (p95 {r['ms_p95']:.0f}, {r['pages']} pages)", flush=True)


if __name__ == "__main__":
    main()
