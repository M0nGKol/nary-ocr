import json
import sys

import numpy as np
import pytest

pytest.importorskip("onnxruntime")


def test_export_matches_torch_and_reader_reads(tmp_path, monkeypatch):
    from nary import export
    from nary.infer import Reader
    monkeypatch.setattr(sys, "argv", ["export", "--random", "--experiment", "ablation_base", "--no-int8",
                                      "--out", str(tmp_path), "model=tiny"])
    export.main()
    meta = json.loads((tmp_path / "nary.json").read_text())
    assert meta["ctc_stride"] == 8 and (tmp_path / "vocab.json").exists()
    lines = [np.full((60, 300), 255, np.uint8), np.full((48, 900), 200, np.uint8)]
    texts = Reader(tmp_path, int8=False).read(lines)
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)


def test_exported_logits_close_to_torch(tmp_path):
    import torch

    from nary import export
    model, _, vocab = export.load(None, "ablation_base", True, ["model=tiny"])
    path = export.CTCPath(model).eval()
    f = export.export_onnx(path, tmp_path, 8)
    rep = export.check(path, f, None, vocab, 8)
    for v in rep.values():
        assert v["max_abs_diff"] < 1e-3 and v["lengths_equal"] and v["argmax_agree"] > 0.99
    assert torch.is_tensor(path.head.weight)


def test_reader_keeps_the_longer_stretched_read():
    from nary.infer import Reader
    r = object.__new__(Reader)
    r.run = lambda images, widths, modality="print": [("x" * (images.shape[2] // 128), 1.0, 0.9)] * len(images)
    lines = [np.full((48, 200), 255, np.uint8)]
    r.stretch, r.dense = 2.0, 0.6
    assert r.read(lines) == ["xxxx"]
    r.dense = 1.1
    assert r.read(lines) == ["xx"]
    r.run = lambda images, widths, modality="print": [("x" * (5 - images.shape[2] // 128), 1.0, 0.9)] * len(images)
    r.dense = 0.6
    assert r.read(lines) == ["xxx"]
    r.run = lambda images, widths, modality="print": [("x" * (images.shape[2] // 128), 1.0,
                                                       0.9 if images.shape[2] < 512 else 0.5)] * len(images)
    assert r.read(lines) == ["xx"]
