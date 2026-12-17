import gzip
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from nary.data.augment import cpu_augment, gpu_augment
from nary.data.mix import train_streams, val_streams
from nary.data.shards import bucket_width, fit, make_loader
from nary.vocab import Vocab

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["ព្រះរាជាណាចក្រកម្ពុជា", "ជាតិ សាសនា", "ក", "សួស្ដី 2026"]


def write_shard(path: Path, prefix: str, n: int, split: str, modality: str, width=200):
    with tarfile.open(path, "w") as tf:
        for i in range(n):
            key = f"{prefix}_{i:09d}_0000"
            img = np.full((48, width + 10 * (i % 7)), 230, np.uint8)
            cv2.putText(img, str(i), (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, 20, 2)
            webp = cv2.imencode(".webp", img)[1].tobytes()
            meta = json.dumps({"key": key, "text": TEXTS[i % len(TEXTS)], "modality": modality,
                               "split": split}).encode()
            for ext, data in (("webp", webp), ("json", meta)):
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))


@pytest.fixture()
def shards(tmp_path):
    for name, mod in [("alpha", "print"), ("beta", "print"), ("hw", "handwriting")]:
        (tmp_path / name).mkdir()
        write_shard(tmp_path / name / "train-000000.tar", name, 60, "train", mod)
        write_shard(tmp_path / name / "val-000000.tar", name, 10, "val", mod)
    return tmp_path


def cfg(root, **kw):
    c = {"shard_root": str(root), "width_buckets": [128, 256, 384], "batch_pixel_budget": 48 * 256 * 8,
         "max_label_clusters": 128, "augment": {"strength": "light", "gpu": True}, "skip_lists": None,
         "sources": [{"name": "alpha", "lines": 3}, {"name": "beta", "lines": 1}],
         "validation": {"alpha": 5, "beta": 20}, "lines_per_epoch": 200, "shuffle_buffer": 20}
    c.update(kw)
    return OmegaConf.create(c)


@pytest.fixture(scope="module")
def vocab():
    return Vocab.load(ROOT / "vocab" / "vocab.json")


def test_buckets_squeeze_at_most_1_25():
    assert bucket_width(100, [128, 256]) == 128
    assert bucket_width(160, [128, 256]) == 128
    assert bucket_width(161, [128, 256]) == 256
    assert bucket_width(400, [128, 256]) is None
    img = np.zeros((48, 150), np.uint8)
    out, w = fit(img, 128)
    assert out.shape == (48, 128) and w == 128
    out, w = fit(np.zeros((48, 90), np.uint8), 128)
    assert out.shape == (48, 128) and w == 90


def test_train_batches_respect_budget_and_weights(shards, vocab):
    loader = make_loader(cfg(shards), vocab, "train", num_workers=0)
    seen, lines = {"alpha": 0, "beta": 0}, 0
    for b in loader:
        B, _, H, W = b["images"].shape
        assert H == 48 and b["images"].dtype == torch.uint8
        assert B == max(1, 48 * 256 * 8 // (48 * W))
        assert int(b["target_lengths"].sum()) == len(b["target_flat"])
        assert (b["widths"] <= W).all()
        for k in b["keys"]:
            seen[k.split("_")[0]] += 1
        lines += B
    assert lines <= 200 and seen["alpha"] > 2 * seen["beta"]


def test_validation_reads_quotas_in_order(shards, vocab):
    keys = [k for b in make_loader(cfg(shards), vocab, "val", num_workers=0) for k in b["keys"]]
    assert sum(k.startswith("alpha") for k in keys) == 5
    assert sum(k.startswith("beta") for k in keys) == 10


def test_phase2_slices_override_modality_and_use_generic(shards, vocab):
    c = cfg(shards, sources=None, generic_tag_prob=0.5, slices={
        "replay": {"share": 0.5, "modality": "print", "sources": {"alpha": 1}},
        "handwriting": {"share": 0.5, "modality": "handwriting", "sources": {"hw": 1}}})
    s = train_streams(c)
    assert sum(x.weight for x in s) == pytest.approx(1.0)
    assert val_streams(cfg(shards))[0] == ("alpha", 5, None)
    mods = torch.cat([b["modality"] for b in make_loader(c, vocab, "train", num_workers=0)])
    counts = torch.bincount(mods, minlength=5)
    assert counts[2] > 0 and counts[4] > 0 and counts[1] == 0


def test_skip_list_and_limit_lines(shards, vocab, tmp_path):
    skip = tmp_path / "skip"
    skip.mkdir()
    with gzip.open(skip / "alpha.txt.gz", "wt") as f:
        f.write("\n".join(f"alpha_{i:09d}_0000" for i in range(0, 60, 2)))
    c = cfg(shards, skip_lists=str(skip), limit_lines=12, sources=[{"name": "alpha", "lines": 1}])
    b = list(make_loader(c, vocab, "train"))
    keys = [k for x in b for k in x["keys"]]
    assert len(keys) == 12 and all(int(k.split("_")[1]) % 2 == 1 for k in keys)
    assert sorted(keys) == sorted(k for x in make_loader(c, vocab, "train") for k in x["keys"])


def test_augmentations_keep_height_and_range():
    rng = np.random.default_rng(0)
    img = np.full((48, 300), 200, np.uint8)
    for strength in ["light", "full"]:
        for _ in range(20):
            out = cpu_augment(img, strength, rng, "handwriting", elastic=0.5)
            assert out.shape[0] == 48 and out.dtype == np.uint8 and 235 < out.shape[1] < 400
    x = torch.rand(4, 1, 48, 128)
    y = gpu_augment(x, "full")
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def _line_with_ink_at_both_ends(w=300):
    img = np.full((48, w), 230, np.uint8)
    img[10:38, 2:12] = 20          # a glyph at the very start
    img[10:38, w - 12: w - 2] = 20  # and one at the very end
    img[6:10, 40:200] = 60          # a top vowel band near the box edge
    return img


def test_new_augmentations_are_off_by_default():
    img = _line_with_ink_at_both_ends()
    for strength in ["light", "full"]:
        a = cpu_augment(img, strength, np.random.default_rng(7), "print")
        b = cpu_augment(img, strength, np.random.default_rng(7), "print", 0.0, box_jitter=0.0, scan=0.0)
        assert np.array_equal(a, b)


def test_box_jitter_keeps_height_and_never_cuts_the_ends():
    from nary.data.augment import _box_jitter
    rng = np.random.default_rng(0)
    img = _line_with_ink_at_both_ends()
    widths = set()
    for _ in range(200):
        out = _box_jitter(img, rng)
        assert out.shape[0] == 48 and out.dtype == np.uint8
        ink = np.where((out < 100).any(axis=0))[0]
        # both end glyphs survive: ink near the left edge and near the right edge
        assert ink.min() < 0.35 * 48 + 12 and ink.max() > out.shape[1] - 0.35 * 48 - 12
        widths.add(out.shape[1])
    assert len(widths) > 20  # the box really changes


def test_box_jitter_and_scan_through_cpu_augment():
    rng = np.random.default_rng(1)
    img = _line_with_ink_at_both_ends()
    for modality in ["print", "scene", "handwriting"]:
        for _ in range(30):
            out = cpu_augment(img, "full", rng, modality, elastic=0.5, box_jitter=1.0, scan=1.0)
            assert out.shape[0] == 48 and out.dtype == np.uint8 and out.shape[1] >= 8


def test_scan_style_flattens_the_background():
    from nary.data.augment import _scan_style
    rng = np.random.default_rng(2)
    img = _line_with_ink_at_both_ends()
    img = (img.astype(np.float32) * np.linspace(0.6, 1.0, img.shape[1])[None, :]).astype(np.uint8)  # a shadow
    for _ in range(20):
        out = _scan_style(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
        paper = out[40:46, 60:240]
        assert paper.mean() > img[40:46, 60:240].mean()  # paper is brighter than the shaded input


def test_keep_list_limits_a_source(shards, vocab, tmp_path):
    keep = tmp_path / "keep"
    keep.mkdir()
    with gzip.open(keep / "alpha.txt.gz", "wt") as f:
        f.write("\n".join(f"alpha_{i:09d}_0000" for i in range(5)))
    c = cfg(shards, keep_lists=str(keep), sources=[{"name": "alpha", "lines": 1}, {"name": "beta", "lines": 1}])
    keys = [k for b in make_loader(c, vocab, "train", num_workers=0) for k in b["keys"]]
    alpha = {k for k in keys if k.startswith("alpha")}
    assert alpha and alpha <= {f"alpha_{i:09d}_0000" for i in range(5)}
    assert any(k.startswith("beta") for k in keys)


def test_scan_reads_every_line_once(shards, vocab):
    from nary.data.shards import make_scan_loader
    keys = [k for b in make_scan_loader(cfg(shards), vocab, ["alpha", "hw"], num_workers=0) for k in b["keys"]]
    assert len(keys) == len(set(keys)) == 120


def test_loader_applies_box_jitter_and_scan_only_in_training(shards, vocab):
    from nary.data.shards import LineDataset
    aug = {"strength": "full", "gpu": True, "box_jitter": 0.5, "scan": 0.25}
    train = LineDataset(cfg(shards, augment=aug), vocab, "train")
    val = LineDataset(cfg(shards, augment=aug), vocab, "val")
    assert (train.box_jitter, train.scan) == (0.5, 0.25)
    assert val.strength == "none"  # validation lines are never augmented, whatever the config says
    batches = 0
    for b in make_loader(cfg(shards, augment=aug), vocab, "train", num_workers=0):
        assert b["images"].shape[2] == 48
        batches += 1
        if batches == 3:
            break
    assert batches == 3


def test_dot_leaders_collapse_so_long_runs_are_trainable(tmp_path, vocab):
    (tmp_path / "lead").mkdir()
    path = tmp_path / "lead" / "train-000000.tar"
    text = "ឈ្មោះ៖ " + "." * 60          # 60 dots need 119 CTC frames; a 200 px line has 25
    with tarfile.open(path, "w") as tf:
        for i in range(8):
            key = f"lead_{i:09d}_0000"
            webp = cv2.imencode(".webp", np.full((48, 200), 230, np.uint8))[1].tobytes()
            meta = json.dumps({"key": key, "text": text, "modality": "print", "split": "train"}).encode()
            for ext, data in (("webp", webp), ("json", meta)):
                ti = tarfile.TarInfo(f"{key}.{ext}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    base = dict(sources=[{"name": "lead", "lines": 1}], limit_lines=8)
    kept = [t for b in make_loader(cfg(tmp_path, leaders="collapse", **base), vocab, "train", num_workers=0)
            for t in b["texts"]]
    assert kept and set(kept) == {"ឈ្មោះ៖ …"}
    with pytest.raises(Exception):    # kept as written, every line is dropped: nothing to batch
        next(iter(make_loader(cfg(tmp_path, leaders="keep", **base), vocab, "train", num_workers=0)))
