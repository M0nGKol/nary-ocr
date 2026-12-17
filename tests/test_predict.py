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


def test_box_jitter_is_the_same_crop_for_a_key_and_seed(tmp_path):
    img = np.full((48, 300), 220, np.uint8)
    img[8:40, 20:280] = 30
    a, b = predict.jitter(img, "k1", 0), predict.jitter(img, "k1", 0)
    assert np.array_equal(a, b) and a.shape[0] == 48
    assert len({predict.jitter(img, f"k{i}", 0).shape[1] for i in range(30)}) > 5  # other keys, other crops
    cv2.imwrite(str(tmp_path / "x.png"), img)
    rows = [{"key": "k1", "image": "x.png"}]
    clean = next(predict.batches(rows, tmp_path, 6_291_456))
    jit = next(predict.batches(rows, tmp_path, 6_291_456, box_jitter=0))
    assert int(clean[2][0]) != int(jit[2][0]) or not torch.equal(clean[1], jit[1])


def test_make_devsets_writes_the_val_lines_predict_dev_reads(tmp_path, monkeypatch):
    import importlib.util
    import io
    import tarfile
    for name in ("text_book", "khmerst"):
        (tmp_path / "shards" / name).mkdir(parents=True)
        with tarfile.open(tmp_path / "shards" / name / "val-000000.tar", "w") as tf:
            for i in range(5):
                key = f"{name}_{i:04d}"
                webp = cv2.imencode(".webp", np.full((48, 120), 210, np.uint8))[1].tobytes()
                meta = json.dumps({"key": key, "text": "ក", "split": "val"}).encode()
                for ext, data in (("webp", webp), ("json", meta)):
                    ti = tarfile.TarInfo(f"{key}.{ext}"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    spec = importlib.util.spec_from_file_location("make_devsets", ROOT / "scripts/make_devsets.py")
    md = importlib.util.module_from_spec(spec); spec.loader.exec_module(md)
    cfg = tmp_path / "data.yaml"
    cfg.write_text("slices:\n  scene: {share: 1.0, modality: scene, sources: {khmerst: 1}}\n"
                   "validation:\n  text_book: 3\n  khmerst: 10\n", encoding="utf-8")
    monkeypatch.setattr(md, "ROOT", tmp_path)
    (tmp_path / "configs" / "data").mkdir(parents=True)
    (tmp_path / "configs" / "data" / "x.yaml").write_text(cfg.read_text(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["make_devsets", "--data", "x", "--shard-root", str(tmp_path / "shards"),
                                      "--out", str(tmp_path / "devsets")])
    md.main()
    tb = [json.loads(x) for x in (tmp_path / "devsets/text_book/labels.jsonl").read_text().splitlines()]
    st = [json.loads(x) for x in (tmp_path / "devsets/khmerst/labels.jsonl").read_text().splitlines()]
    assert len(tb) == 3 and len(st) == 5  # the quota, or every val line there is
    assert st[0]["modality"] == "scene" and tb[0]["modality"] == "print"
    assert (tmp_path / "devsets/text_book" / tb[0]["image"]).exists()
