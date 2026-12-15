import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predict  # noqa: E402
from nary.model.nary import NaryOCR  # noqa: E402
from nary.vocab import Vocab  # noqa: E402


def test_predict_reads_every_line_any_width(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i, (h, w) in enumerate([(30, 90), (60, 900), (48, 2500), (20, 40)]):
        cv2.imwrite(str(tmp_path / "images" / f"{i}.png"), np.full((h, w), 200, np.uint8))
        rows.append({"key": f"k{i}", "image": f"images/{i}.png", "text_clean": "ក"})
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    widths = [b[1].shape[-1] for b in predict.batches(rows, tmp_path, 6_291_456)]
    assert sorted(widths) == [128, 640, 2560]
    v = Vocab.load(ROOT / "vocab/vocab.json")
    m = NaryOCR.from_config(OmegaConf.load(ROOT / "configs/model/tiny.yaml"), v).eval()
    preds = predict.predict(m, v, rows, tmp_path, "print", "cpu")
    assert set(preds) == {"k0", "k1", "k2", "k3"}
    with torch.no_grad():
        dec = predict.predict(m, v, rows[:1], tmp_path, "print", "cpu", decoder=True)
    assert set(dec) == {"k0"}
