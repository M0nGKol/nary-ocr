import gzip
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("ahocorasick")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import leak_check  # noqa: E402


def test_pieces_cover_the_end():
    assert leak_check.pieces("abcdefghij", 4, 3) == ["abcd", "defg", "ghij"]
    assert leak_check.pieces("abc", 4, 3) == []


def test_partial_overlap_and_exact_hits(tmp_path, monkeypatch):
    splits = tmp_path / "splits"
    splits.mkdir()
    long_line = "ការអប់រំគឺជាគន្លឹះនៃការអភិវឌ្ឍប្រទេសជាតិរបស់យើង"
    (splits / "khob_hashes.tsv").write_text(
        f"key\tsha1\tdhash16\ttext_clean\na\tx\ty\t{long_line}\nb\tx\ty\tស្ដីពី\nc\tx\ty\tមិនមានទេនៅក្នុងអត្ថបទណាមួយឡើយពិតណាស់\n",
        encoding="utf-8")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with gzip.open(corpus / "part-000.txt.gz", "wt", encoding="utf-8") as f:
        f.write("មុន " + long_line + " ក្រោយ\nស្ដីពី\n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["leak_check", "--corpus", str(corpus), "--splits", str(splits),
                                      "--out", str(out)])
    leak_check.main()
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["sets"]["khob"]
    assert s == {"lines": 3, "exact": 1, "exact_long": 0, "overlapping": 1}
    assert (out / "khob_seen.txt").read_text(encoding="utf-8").split() == ["a"]


def test_jsonl_test_rows_are_not_corpus(tmp_path):
    f = tmp_path / "x.jsonl.gz"
    with gzip.open(f, "wt", encoding="utf-8") as g:
        g.write(json.dumps({"text": "a", "split": "train"}) + "\n" + json.dumps({"text": "b", "split": "test"}) + "\n")
    assert [t for _, t in leak_check.corpus_texts([f], {"train", "val"})] == ["a"]
