import gzip
from pathlib import Path

from omegaconf import OmegaConf

from nary.lm import TextDataset
from nary.vocab import BOS, EOS, PAD, Vocab

ROOT = Path(__file__).resolve().parents[1]
WORDS = ["ព្រះរាជាណាចក្រកម្ពុជា", "ជាតិ សាសនា ព្រះមហាក្សត្រ", "សួស្ដី", "ភ្នំពេញ"]


def test_text_batches_hold_out_validation_and_respect_budget(tmp_path):
    for i in range(2):
        with gzip.open(tmp_path / f"part-00{i}.txt.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(f"{WORDS[j % 4]} {i}-{j}" for j in range(200)) + "\n")
    v = Vocab.load(ROOT / "vocab/vocab.json")
    cfg = OmegaConf.create({"path": str(tmp_path), "tokens_per_batch": 600, "val_lines": 20,
                            "lines_per_epoch": 300, "shuffle_buffer": 50})
    train = list(TextDataset(cfg, v, 128, "train"))
    val = list(TextDataset(cfg, v, 128, "val"))
    assert sum(b["inputs"].shape[0] for b in val) == 20
    assert sum(b["inputs"].shape[0] for b in train) == 300
    for b in train:
        assert b["inputs"].numel() <= 600 or b["inputs"].shape[0] == 1
        assert (b["inputs"][:, 0] == BOS).all()
        rows = (b["targets"] == EOS).sum(1)
        assert (rows == 1).all() and (b["targets"][b["inputs"] == PAD] == PAD).all()
