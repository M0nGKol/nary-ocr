"""Confidence of the clusters inside a line (nary.infer) and the spans marked as unsure."""
import numpy as np

from nary.infer import cluster_scores, unit_scores, unsure_spans
from nary.vocab import Vocab


def test_unit_scores_follow_greedy_ctc():
    v = Vocab.load("vocab/vocab.json")
    a, b = v.index["ក"], v.index["1"]
    ids = np.array([0, a, a, 0, a, b, b, 0])
    top = np.array([.9, .4, .8, .9, .6, .7, .2, .9])
    got = unit_scores(ids, top, v.units)
    assert [u for u, _ in got] == ["ក", "ក", "1"]                      # repeats merged, a blank splits
    assert np.allclose([p for _, p in got], [.8, .6, .7])              # the best frame of each run
    assert "".join(u for u, _ in got) == v.ctc_decode(ids.tolist())


def test_cluster_scores_join_spelled_out_clusters():
    got = cluster_scores([("ខ្មែ", .9), ("រ", .95), (" ", .99), ("ក", .9), ("្", .3), ("ក", .8)])
    assert got == [["ខ្មែ", .9], ["រ", .95], [" ", .99], ["ក្ក", .3]]  # the least sure code point counts
    assert cluster_scores([]) == []


def test_unsure_spans_are_offsets_into_the_text():
    parts = [["ខ្មែ", .9], ["រ", .5], ["ក", .4], [" ", .1], ["1", .69], ["2", .7]]
    text = "".join(c for c, _ in parts)
    got = unsure_spans(parts)
    assert [text[a:b] for a, b, _ in got] == ["រក", "1"]               # neighbours joined, spaces never marked
    assert got[0][2] == .4 and unsure_spans([]) == []
