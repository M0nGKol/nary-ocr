import gzip
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_keep_lists  # noqa: E402
import score_lines  # noqa: E402
from nary.vocab import Vocab  # noqa: E402


def test_line_scores_cer_and_confidence():
    v = Vocab.load(ROOT / "vocab" / "vocab.json")
    k = v.index["ក"]
    logits = torch.full((1, 6, len(v)), -10.0)
    for t, i in enumerate([0, k, k, 0, k, 0]):
        logits[0, t, i] = 10.0
    (cer, conf, pred), = score_lines.line_scores(logits, torch.tensor([6]), v, ["កក"])
    assert pred == "កក" and cer == 0.0 and conf > 0.99
    (cer, _, _), = score_lines.line_scores(logits, torch.tensor([6]), v, ["ខខ"])
    assert cer == 1.0


def write_scores(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("key\tcer\tconfidence\tlabel\tprediction\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")


class FakeStrata:
    def __call__(self, label):
        return ("long" if len(label) > 1 else "short"), "common"


def test_select_prefers_first_copies_then_low_cer(tmp_path):
    write_scores(tmp_path / "c.tsv.gz", [("a", 0.0, 0.9, "x", "x"), ("b", 0.0, 0.9, "x", "x"),
                                         ("c", 0.1, 0.5, "y", "y"), ("d", 0.5, 0.9, "z", "q")])
    keep, dropped, info, _ = make_keep_lists.select(tmp_path / "c.tsv.gz", 2, 0.25, FakeStrata())
    assert sorted(keep) == ["a", "c"] and info["candidates"] == 3 and dropped[0]["key"] == "d"


def test_select_keeps_the_mix_of_strata(tmp_path):
    rows = [(f"s{i}", 0.0, 0.9, f"{i % 10}", "") for i in range(80)]
    rows += [(f"l{i}", 0.2, 0.5, f"long{i}", "") for i in range(20)]
    write_scores(tmp_path / "c.tsv.gz", rows)
    keep, _, _, strat = make_keep_lists.select(tmp_path / "c.tsv.gz", 50, 0.25, FakeStrata())
    assert len(keep) == 50 and sum(k.startswith("l") for k in keep) == 10
    assert strat["long / common"] == {"all": 20, "kept": 10}


def test_quotas_move_the_rest_from_short_strata():
    q = make_keep_lists.quotas(100, {"a": 50, "b": 50}, {"a": 10, "b": 500})
    assert q == {"a": 10, "b": 90}


def test_agreement_filter(tmp_path):
    write_scores(tmp_path / "n.tsv.gz", [("a", 0.1, 0.9, "xy", "xy"), ("b", 0.9, 0.2, "yz", "zz")])
    keep, dropped, info, strat = make_keep_lists.agree(tmp_path / "n.tsv.gz", 0.4, FakeStrata())
    assert keep == ["a"] and dropped[0]["key"] == "b" and info["dropped"] == 1
    assert strat["long / common"] == {"all": 2, "kept": 1}


def test_strata_rarity():
    st = make_keep_lists.Strata(ROOT / "vocab")
    assert st("កា") == ("1-4", "common")
    assert make_keep_lists.length_bucket(60) == "50+"
