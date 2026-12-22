from pathlib import Path

from nary.vocab import BLANK, SPECIALS, Vocab


def test_round_trip_with_fallback(tmp_path):
    v = Vocab.build(["ព្រះរាជាណាចក្រកម្ពុជា"] * 3, size=10)
    text = "ព្រះ ស្ត្រី abc ១២"
    assert v.decode(v.encode(text)) == text
    p = tmp_path / "vocab.json"; v.save(p)
    assert Vocab.load(p).units == v.units


def test_whole_clusters_are_single_ids():
    v = Vocab.build(["ព្រះ"], size=10)
    assert len(v.encode("ព្រះ")) == 1


def test_ctc_decode_merges_repeats_and_drops_blanks():
    v = Vocab.build(["ក"], size=10)
    k = v.index["ក"]
    assert v.ctc_decode([BLANK, k, k, BLANK, k]) == "កក"
    assert v.units[: len(SPECIALS)] == SPECIALS


def test_fallback_spelling_keeps_text_and_only_touches_rare_clusters():
    import numpy as np

    from nary.vocab import Vocab
    v = Vocab.load(Path(__file__).resolve().parents[1] / "vocab" / "vocab.json")
    rare = v.units[v.first_cluster + 2000]
    common = v.units[v.first_cluster]
    text = common + rare + common
    always = v.encode(text, (np.random.default_rng(0), 1.0, 1000))
    assert v.decode(always) == v.decode(v.encode(text))
    assert always[0] == v.index[common] and always[-1] == v.index[common]
    assert v.index[rare] not in always and len(always) == 2 + len(rare)
    assert v.encode(text, (np.random.default_rng(0), 0.0, 1000)) == v.encode(text)


def test_vocab_d_is_vocab_plus_extra_units():
    from pathlib import Path
    from nary.vocab import EXTRA_UNITS, Vocab, allowed_chars, extended
    root = Path(__file__).resolve().parents[1]
    v, d = Vocab.load(root / "vocab/vocab.json"), Vocab.load(root / "vocab/vocab_d.json")
    assert d.units == extended(v).units and len(d) == len(v) + 175
    assert all(s in v.index for s in EXTRA_UNITS.values())
    assert d.encode("x² ≤ ①")[:2] == [d.index["x"], d.index["²"]] and "①" in allowed_chars()
