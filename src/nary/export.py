"""Export the CTC path (encoder, row pooling, CTC head) to ONNX for CPU inference.

    python -m nary.export --ckpt Nary-ocr/nary-ocr-ckpt:bootstrap_tiny/last.ckpt --out outputs/onnx/bootstrap_tiny
    python -m nary.export --experiment ablation_a2_stride4 --random --out outputs/onnx/stride4_random

Writes model.onnx (float32), model.int8.onnx (weights of the matrix products in int8, dynamic
quantization), vocab.json and nary.json (input height, CTC stride, modality names). The graph takes
images uint8 (B, 1, 48, W), modality int64 (B,) and widths int64 (B,), with any batch size and any
width that is a multiple of the CTC stride; it returns logits (B, W/stride, V) and lengths (B,).
The composed weight of the compositional head is folded into a plain matrix. Both files are
checked against PyTorch on random lines: logits for float32, greedy text for int8.
--random exports an untrained model of a config, to time its CPU cost before training it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model.nary import NaryOCR, output_stride

HEIGHT = 48


class CTCPath(nn.Module):
    """uint8 images -> CTC logits and valid lengths, the part of NaryOCR that ships."""

    def __init__(self, model: NaryOCR):
        super().__init__()
        self.encoder, self.pool = model.encoder, model.pool
        head = model.ctc_head
        w = head.weight() if hasattr(head, "weight") and callable(head.weight) else head.weight
        self.head = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(w.detach())
            self.head.bias.copy_(head.bias.detach())

    def forward(self, images: torch.Tensor, modality: torch.Tensor, widths: torch.Tensor):
        x = images.float() / 127.5 - 1.0
        feats, mask = self.encoder(x, modality, widths)
        return self.head(self.pool(feats)), mask.sum(1)


def load(ckpt: str | None, experiment: str | None, random: bool, overrides: list[str] | None = None):
    from .vocab import Vocab
    if ckpt:
        from .checkpoint import model_from_checkpoint
        model, cfg, vocab = model_from_checkpoint(ckpt, map_location="cpu")
        return model.eval(), cfg, vocab
    from hydra import compose, initialize_config_dir
    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={experiment or 'ablation_base'}", *(overrides or [])])
    vocab = Vocab.load(root / cfg.vocab_path)
    if not random:
        raise SystemExit("give --ckpt, or --random with --experiment")
    return NaryOCR.from_config(cfg.model, vocab).eval(), cfg, vocab


def sample_inputs(batch: int, width: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randint(0, 256, (batch, 1, HEIGHT, width), dtype=torch.uint8, generator=g)
    widths = torch.full((batch,), width, dtype=torch.long)
    widths[0] = max(width // 2, 8)
    return images, torch.zeros(batch, dtype=torch.long), widths


def export_onnx(path: CTCPath, out: Path, stride: int) -> Path:
    images, modality, widths = sample_inputs(2, 64 * stride)
    f = out / "model.onnx"
    kw = {"input_names": ["images", "modality", "widths"], "output_names": ["logits", "lengths"],
          "opset_version": 17,
          "dynamic_axes": {"images": {0: "batch", 3: "width"}, "modality": {0: "batch"}, "widths": {0: "batch"},
                           "logits": {0: "batch", 1: "columns"}, "lengths": {0: "batch"}}}
    try:
        torch.onnx.export(path, (images, modality, widths), str(f), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(path, (images, modality, widths), str(f), **kw)
    return f


def quantize(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst.with_suffix(".pre.onnx")
    try:
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    except Exception:  # noqa: BLE001
        shutil.copy(src, pre)
    quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    pre.unlink(missing_ok=True)
    return dst


def session(path: Path, threads: int = 0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def greedy(logits: np.ndarray, lengths: np.ndarray, vocab) -> list[str]:
    ids = logits.argmax(-1)
    return [vocab.ctc_decode(row[:k].tolist()) for row, k in zip(ids, lengths)]


def check(path: CTCPath, fp32: Path, int8: Path | None, vocab, stride: int) -> dict:
    report = {}
    for width in (32 * stride, 96 * stride, 160 * stride):
        images, modality, widths = sample_inputs(3, width, seed=width)
        with torch.no_grad():
            ref, ref_len = (t.numpy() for t in path(images, modality, widths))
        feeds = {"images": images.numpy(), "modality": modality.numpy(), "widths": widths.numpy()}
        got, got_len = session(fp32).run(None, feeds)
        valid = np.arange(ref.shape[1])[None, :] < ref_len[:, None]
        r = {"max_abs_diff": float(np.abs(got - ref)[valid].max()), "lengths_equal": bool((got_len == ref_len).all()),
             "argmax_agree": float((got.argmax(-1) == ref.argmax(-1))[valid].mean())}
        if int8 is not None:
            q, _ = session(int8).run(None, feeds)
            r["int8_argmax_agree"] = float((q.argmax(-1) == ref.argmax(-1))[valid].mean())
        report[str(width)] = r
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="local .ckpt or repo_id:path/in/repo.ckpt (EMA weights)")
    ap.add_argument("--experiment", default=None, help="with --random: the config to build")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("overrides", nargs="*", help="with --random: config overrides, e.g. model=tiny")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-int8", action="store_true")
    a = ap.parse_args()
    model, cfg, vocab = load(a.ckpt, a.experiment, a.random, a.overrides)
    stride = output_stride(cfg.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = CTCPath(model).eval()
    fp32 = export_onnx(path, out, stride)
    int8 = None if a.no_int8 else quantize(fp32, out / "model.int8.onnx")
    vocab.save(out / "vocab.json")
    meta = {"height": HEIGHT, "ctc_stride": stride, "modalities": list(model.modalities),
            "input": "uint8 grayscale, height 48, width a multiple of ctc_stride, padded with the background",
            "model": cfg.model.name, "source": a.ckpt or f"random {a.experiment}",
            "parameters": model.parameter_counts()}
    (out / "nary.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    meta["check"] = check(path, fp32, int8, vocab, stride)
    meta["sizes_mb"] = {p.name: round(p.stat().st_size / 2**20, 2) for p in sorted(out.glob("*.onnx"))}
    print(json.dumps({k: meta[k] for k in ("source", "ctc_stride", "sizes_mb", "check")}, indent=1))


if __name__ == "__main__":
    main()
