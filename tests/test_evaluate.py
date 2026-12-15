import json

import pytest

from nary import evaluate as ev


@pytest.mark.parametrize("pred, label, official, std", [
    ("abc", "abd", 1 / 3, 1 / 3),
    ("ab", "abc", 1 / 3, 1 / 3),
    ("abcd", "abc", 1 / 4, 1 / 3),
    ("ABC", "abc", 0.0, 1.0),
    ("", "abc", 1.0, 1.0),
    ("", "", 0.0, 0.0),
])
def test_both_formulas(pred, label, official, std):
    assert ev.khob_official_cer(pred, label) == pytest.approx(official)
    assert ev.standard_cer([pred], [label]) == pytest.approx(std)


def test_fallback_matches_levenshtein_on_simple_cases(monkeypatch):
    cases = [("abc", "abd"), ("ab", "abc"), ("abcd", "abc"), ("ការដើរ", "ការដើលេង")]
    expected = [ev._editops_counts(a, b) for a, b in cases]
    monkeypatch.setattr(ev, "_lev", None)
    assert [ev._editops_counts(a, b)[0] for a, b in cases] == [e[0] for e in expected]


def test_cluster_error_rate_counts_clusters():
    assert ev.cluster_error_rate(["ព្រះ ក"], ["ព្ទះ ក"]) == pytest.approx(1 / 3)


def test_report_groups(tmp_path):
    rows = [{"key": "a", "text": "x\\ty", "text_clean": "x y", "level": "L1", "task": "pdf", "blank_crop": False},
            {"key": "b", "text": "z", "text_clean": "z", "level": "L2", "task": "day", "blank_crop": True}]
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "pred.tsv").write_text("a\tx y\nb\tq\n", encoding="utf-8")
    out = ev.report(str(tmp_path / "pred.tsv"), str(tmp_path / "labels.jsonl"))
    assert out["L1-pdf"]["khob_official_cer"] == 0
    assert out["ALL"]["lines"] == 2 and out["ALL (no blank crops)"]["lines"] == 1


def test_doc_bootstrap_interval_contains_estimate_and_paired_diff():
    import numpy as np

    from nary.evaluate import _metrics, doc_bootstrap, line_stats
    labels = ["កខគ", "ឃង", "ចឆជ", "ញដ"] * 10
    preds = ["កខគ", "ឃ", "ចឆជ", "ញដ"] * 10
    worse = ["ក", "ឃ", "ច", "ញ"] * 10
    docs = [f"d{i // 4}" for i in range(40)]
    a, b = line_stats(preds, labels), line_stats(worse, labels)
    ci = doc_bootstrap(a, docs, b, n=300)
    est = _metrics(a, np.ones(len(labels)))
    assert ci["documents"] == 10
    assert ci["standard_cer"][0] <= est[1] <= ci["standard_cer"][1]
    assert ci["standard_cer_diff"][1] < 0 and ci["standard_cer_p_a_not_better"] == 0.0


def test_report_writes_intervals(tmp_path):
    import json

    from nary.evaluate import report
    rows = [{"key": f"k{i}", "text_clean": "កខ", "source": f"doc{i % 3}", "level": "L1", "task": "pdf"}
            for i in range(9)]
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (tmp_path / "p.tsv").write_text("\n".join(f"k{i}\tកខ" for i in range(9)), encoding="utf-8")
    out = report(str(tmp_path / "p.tsv"), str(tmp_path / "l.jsonl"), resamples=50)
    assert out["ALL"]["ci95"]["documents"] == 3 and out["ALL"]["ci95"]["khob_official_cer"] == [0.0, 0.0]


def test_report_splits_seen_lines(tmp_path):
    import json

    from nary.evaluate import report
    rows = [{"key": f"k{i}", "text_clean": "កខ", "source": f"doc{i % 3}"} for i in range(6)]
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (tmp_path / "p.tsv").write_text("\n".join(f"k{i}\t{'កខ' if i < 3 else 'ក'}" for i in range(6)), encoding="utf-8")
    out = report(str(tmp_path / "p.tsv"), str(tmp_path / "l.jsonl"), resamples=0, seen_keys={"k3", "k4", "k5"})
    assert out["ALL (text not seen in training)"]["standard_cer"] == 0.0
    assert out["ALL (text seen in training)"]["standard_cer"] == 0.5
