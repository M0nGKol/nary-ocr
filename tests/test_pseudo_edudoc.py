import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_datasets  # noqa: E402
import pseudo_edudoc  # noqa: E402


def test_align_lines_splits_a_paragraph_and_fixes_spelling():
    t = "ការអប់រំបណ្តុះបណ្តាលសិស្សានុសិស្សឱ្យមានលក្ខណៈ សម្បត្តិប្រកបដោយភាពរីកចម្រើន។\nចំណងជើងថ្មី"
    preds = ["ការអប់រំបណ្ដុះបណ្តាលសិស្សា", "នុសិស្សឱ្យមានលក្ខណៈ សម្បត្តិ", "ប្រកបដោយភាពរីកចម្រើន។", "ចំណងជើងថ្មី"]
    assert pseudo_edudoc.align_lines(preds, t) == [
        "ការអប់រំបណ្តុះបណ្តាលសិស្សា", "នុសិស្សឱ្យមានលក្ខណៈ សម្បត្តិ", "ប្រកបដោយភាពរីកចម្រើន។", "ចំណងជើងថ្មី"]


def test_align_lines_missed_and_extra_text():
    assert pseudo_edudoc.align_lines(["ក ខ", "គ"], "ក ខ ឃ\nគ") == ["ក ខ ឃ", "គ"]
    assert pseudo_edudoc.align_lines(["ក ខ", "x y z", "គ"], "ក ខ\nគ") == ["ក ខ", "", "គ"]


def test_page_lines_keeps_only_agreeing_lines(monkeypatch):
    def rect(y):
        return np.float32([[10, y], [190, y], [190, y + 20], [10, y + 20]])
    monkeypatch.setitem(pseudo_edudoc.W, "detector", lambda g: [(rect(10), 0.9), (rect(40), 0.9), (rect(70), 0.9)])

    class Reader:
        def read(self, crops, modality):
            return ["កខគឃង", "ចឆជឈញ", "ដឋឌឍណ"]
    monkeypatch.setitem(pseudo_edudoc.W, "reader", Reader())
    gray = np.full((100, 200), 240, np.uint8)
    keep, page_cer = pseudo_edudoc.page_lines(gray, "កខគ ឃង\nចឆជឈញ\nដឋឌតណ", 0.0, 0.35)
    assert [k[3] for k in keep] == ["កខគ ឃង", "ចឆជឈញ"]   # spacing differs: kept, with the transcript's spacing
    keep, _ = pseudo_edudoc.page_lines(gray, "កខគឃង\nចឆជឈញ\nដឋឌតណ", 0.25, 0.35)
    assert len(keep) == 3                                  # a looser filter keeps the 1-in-5 disagreement
    assert 0 < page_cer < 0.1
    keep, page_cer = pseudo_edudoc.page_lines(gray, "អ្វីផ្សេងទៀតទាំងស្រុងនៅលើទំព័រនេះ", 0.15, 0.35)
    assert keep == [] and page_cer > 0.35


def test_held_out_books_and_ranges(tmp_path, monkeypatch):
    (tmp_path / "data" / "pages").mkdir(parents=True)
    (tmp_path / "data" / "pages" / "khmeredudoc_dev.jsonl").write_text('{"book_id": "b1"}\n{"book_id": ""}\n')
    monkeypatch.setattr(pseudo_edudoc, "ROOT", tmp_path)
    assert pseudo_edudoc.held_out_books() == {"b1"}
    assert pseudo_edudoc.parse_range("0-2,7") == [0, 1, 2, 7]


def test_edudoc_pseudo_source_is_local_and_never_pushed(tmp_path):
    src = prepare_datasets.SOURCES["edudoc_pseudo"]
    assert src.no_push and src.read is prepare_datasets.read_local_chunk
    with pytest.raises(SystemExit, match="refused"):
        prepare_datasets.run("edudoc_pseudo", tmp_path, do_push=True)
    _, buf = cv2.imencode(".jpg", np.full((20, 80), 200, np.uint8))
    row = {"id": "edudoc:x:000", "split": "val", "image": {"bytes": buf.tobytes(), "path": "x.jpg"}, "text": "ក"}
    line = src.lines(row, {"file": "part-00000.parquet", "row": 0}, None)[0]
    assert (line.id, line.split, line.text) == ("edudoc:x:000", "val", "ក")
