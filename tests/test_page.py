import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import nary
from nary import page as P
from nary.cli import main as cli_main


def _lines(*boxes):
    return [{"id": i, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": t, "confidence": 0.9, "order": i}
            for i, (x0, y0, x1, y1, t) in enumerate(boxes)]


def test_page_outputs_and_blocks():
    pg = P.Page(800, 600, _lines((10, 10, 300, 40, "ចំណងជើង"), (10, 50, 700, 80, "បន្ទាត់ ១"), (10, 85, 700, 115, "បន្ទាត់ ២"),
                                  (10, 200, 500, 230, "កថាខណ្ឌថ្មី")))
    assert pg.to_text() == "ចំណងជើង\nបន្ទាត់ ១\nបន្ទាត់ ២\nកថាខណ្ឌថ្មី" == pg.text
    assert pg.to_markdown() == "ចំណងជើង\nបន្ទាត់ ១\nបន្ទាត់ ២\n\nកថាខណ្ឌថ្មី"
    d = json.loads(pg.to_json())
    assert d["page"] == {"width": 800, "height": 600} and d["source"] == "ocr" and len(d["lines"]) == 4
    cols = P.Page(800, 600, _lines((10, 10, 300, 40, "ក"), (10, 45, 300, 75, "ខ"), (400, 10, 700, 40, "គ")))
    assert [len(b) for b in cols.blocks()] == [2, 1]           # the right column is its own block


def test_parse_pages_and_legacy_font():
    assert P.parse_pages("1-3,5,3", 4) == [1, 2, 3]
    assert P.parse_pages(None, 2) == [1, 2] and P.parse_pages([2, 9], 3) == [2]
    assert P.legacy_font_suspect("RksYgsuxaPi?al " * 5)          # Limon-style garbage
    assert not P.legacy_font_suspect("ក្រសួងសុខាភិបាល Ministry of Health")
    assert not P.legacy_font_suspect("short")


def test_to_gray_inputs(tmp_path):
    from PIL import Image
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[..., 2] = 255                                           # red in BGR
    assert P.to_gray(rgb).shape == (20, 30) and P.to_gray(rgb)[0, 0] == cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)[0, 0]
    rgba = np.zeros((20, 30, 4), np.uint8)                      # fully transparent -> white
    assert P.to_gray(rgba)[0, 0] == 255
    im = Image.new("RGBA", (30, 20), (0, 0, 0, 0))
    assert P.to_gray(im)[0, 0] == 255
    path = tmp_path / "p.png"
    Image.new("L", (30, 20), 77).save(path)
    assert P.to_gray(path)[5, 5] == 77 and P.to_gray(str(path)).shape == (20, 30)


class _Det:
    def __call__(self, gray):
        _, w = gray.shape
        return [(np.float32([[10, 60], [w - 10, 60], [w - 10, 90], [10, 90]]), 0.9),
                (np.float32([[10, 10], [w - 10, 10], [w - 10, 40], [10, 40]]), 0.8)]


class _Reader:
    def read_scored(self, crops, modality="print", rotate=None):
        return [{"text": f"line{i} {c.shape[1]}", "confidence": 0.5, "scores": {}, "reread": False} for i, c in enumerate(crops)]


def _reader():
    r = object.__new__(P.PageReader)
    r.detector, r.reader = _Det(), _Reader()
    return r


def test_page_reader_order_and_region():
    img = np.full((200, 400), 255, np.uint8)
    pg = _reader().read(img)
    assert [x["order"] for x in pg.lines] == [0, 1] and pg.lines[0]["polygon"][0] == [10.0, 10.0]   # top line first
    assert pg.width == 400 and pg.height == 200 and pg.source == "ocr"
    sub = _reader().read(img, region=(100, 50, 300, 150))
    assert sub.lines[0]["polygon"][0] == [110.0, 60.0]          # boxes in page coordinates
    with pytest.raises(ValueError):
        _reader().read(img, region=(500, 500, 600, 600))


def test_read_pdf_text_layer_or_image(tmp_path, monkeypatch):
    pdfium = pytest.importorskip("pypdfium2")
    from PIL import Image
    path = tmp_path / "doc.pdf"
    Image.new("RGB", (300, 200), "white").save(path, "PDF", resolution=72)
    pages = _reader().read_pdf(path, dpi=72)                    # no text layer: read from the image
    assert len(pages) == 1 and pages[0].source == "ocr" and pages[0].page_number == 1 and len(pages[0].lines) == 2
    khmer = _lines((0, 0, 100, 20, "ក្រសួងអប់រំ"))
    monkeypatch.setattr(P, "pdf_text_lines", lambda pg, scale: (khmer, False))
    pg = _reader().read_pdf(path)[0]
    assert pg.source == "pdf_text" and pg.lines == khmer
    monkeypatch.setattr(P, "pdf_text_lines", lambda pg, scale: (_lines((0, 0, 100, 20, "RksYg")), True))
    pg = _reader().read_pdf(path)[0]                            # legacy font: read the image instead
    assert pg.source == "ocr" and pg.legacy_font_suspect
    assert _reader().read_pdf(path, text_layer="always")[0].source == "pdf_text"
    assert pdfium is not None


def test_pdf_text_lines_from_a_real_text_layer(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = tmp_path / "latin.pdf"
    c = canvas.Canvas(str(path), pagesize=(400, 300))
    c.setFont("Helvetica", 14)
    c.drawString(50, 250, "RksYgsuxaPibal nig RbB½n§ " * 2)
    c.drawString(50, 200, "eyIgxJMRbCaCatiEx μr")
    c.save()
    pdf = pdfium.PdfDocument(str(path))
    lines, legacy = P.pdf_text_lines(pdf[0], 2.0)
    pdf.close()
    assert legacy and len(lines) == 2 and lines[0]["text"].startswith("RksYg")
    x0, y0 = lines[0]["polygon"][0]
    assert 95 < x0 < 105 and 70 < y0 < 110                     # 50 pt from the left, near the top, at 2x


def test_cli_writes_each_format(tmp_path, monkeypatch, capsys):
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("L", (400, 200), 255).save(img)
    monkeypatch.setattr(P.PageReader, "__init__", lambda self, *a, **k: (setattr(self, "detector", _Det()),
                                                                          setattr(self, "reader", _Reader()))[0])
    cli_main([str(img)])
    assert capsys.readouterr().out.startswith("line0")
    cli_main([str(img), "--format", "json", "--out", str(tmp_path / "out.json")])
    assert json.loads((tmp_path / "out.json").read_text())["page"]["width"] == 400
    cli_main([str(img), str(img), "--format", "md", "--out", str(tmp_path / "dir")])
    assert (tmp_path / "dir" / "a.md").read_text().startswith("line0")


def test_package_exports():
    assert nary.read_page is P.read_page and nary.PageReader is P.PageReader
    with pytest.raises(AttributeError):
        nary.not_a_thing  # noqa: B018


def _quad(x0, y0, x1, y1):
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_merge_markers_joins_a_marker_to_its_line_only():
    found = [(_quad(100, 100, 130, 130), 0.9),             # ① on its own, left of its line
             (_quad(140, 98, 900, 132), 0.95),             # the line
             (_quad(100, 200, 900, 232), 0.95),            # an ordinary line
             (_quad(100, 300, 130, 330), 0.9),             # a lone number with nothing beside it
             (_quad(500, 300, 900, 330), 0.95)]            # far to the right: a table cell, not joined
    out = P.merge_markers(found)
    assert len(out) == 4
    rects = sorted(tuple(round(v) for v in P._rect(q)) for q, _ in out)
    assert (100, 98, 900, 132) in rects                    # marker + line became one box
    assert (100, 300, 130, 330) in rects and (500, 300, 900, 330) in rects


def test_merge_markers_chains_split_marker_pieces():
    found = [(_quad(100, 100, 120, 130), 0.9), (_quad(122, 104, 134, 126), 0.5), (_quad(140, 98, 900, 132), 0.95)]
    out = P.merge_markers(found)
    assert len(out) == 1 and tuple(round(v) for v in P._rect(out[0][0])) == (100, 98, 900, 132)


def test_junk_lines():
    assert P.is_junk("tb", 0.0) and P.is_junk("  ", 0.9) and P.is_junk("", 0.9)
    assert not P.is_junk("tb", 0.4)                        # unsure but plausible: kept
    assert not P.is_junk("1", 0.0) and not P.is_junk("៣", 0.0) and not P.is_junk("ជា", 0.0)   # numbers, short words
    assert P.is_junk(".Iw", 0.02)
    assert not P.is_junk("ក្រសួងមហាផ្ទៃ", 0.01)              # long text: kept even when unsure


def test_drop_red_keeps_black_text_under_a_stamp():
    rgb = np.full((60, 60, 3), 255, np.uint8)
    rgb[:, 20:40] = (210, 40, 50)                          # red stamp band
    rgb[25:35, :] = (20, 20, 20)                           # black text line crossing it
    out = P.drop_red(rgb)
    assert (out[5, 30] == 255).all()                       # red removed
    assert (out[30, 30] == 20).all() and (out[30, 5] == 20).all()   # black text kept, also inside the stamp
    gray = P.to_gray(rgb[:, :, ::-1].copy(), red="drop")    # BGR array like OpenCV
    assert gray[5, 30] == 255 and gray[30, 30] < 40
    assert P.to_gray(rgb[:, :, ::-1].copy())[5, 30] < 150  # default keeps red ink


def test_reader_dense_threshold_per_modality():
    from nary.infer import DENSE, Reader
    r = Reader.__new__(Reader)
    r.dense = DENSE
    assert r.dense_for("print") == 0.75 and r.dense_for("scene") == 0.6 and r.dense_for("handwriting") == 0.6
    r.dense = 0.5
    assert r.dense_for("scene") == 0.5


def test_reader_dir_downloads_only_int8(monkeypatch, tmp_path):
    asked = []

    def fake_fetch(repo, required, optional=()):
        asked.append((tuple(required), tuple(optional)))
        have = {"nary.json", "vocab.json", "model.int8.onnx", "model.onnx"}
        return [tmp_path / f for f in list(required) + [f for f in optional if f in have]]

    monkeypatch.setattr(P, "_fetch", fake_fetch)
    assert P.reader_dir() == tmp_path
    assert asked == [(("nary.json", "vocab.json"), ("model.int8.onnx",))]   # no model.onnx
    asked.clear()
    P.reader_dir(int8=False)
    assert ("model.onnx",) in [r for r, _ in asked]


def test_auto_red_removes_stamps_but_keeps_red_text_lines():
    rgb = np.full((400, 400, 3), 255, np.uint8)
    rgb[50:70, 20:380] = (210, 40, 50)                     # a red heading: wide and thin
    yy, xx = np.mgrid[:400, :400]
    rgb[np.abs(np.hypot(yy - 250, xx - 250) - 80) < 6] = (210, 40, 50)   # a round stamp
    out = P.drop_red(rgb, only_stamps=True)
    assert (out[60, 200] != 255).any()                     # heading kept
    assert (out[250, 170] == 255).all()                    # stamp ring removed
    assert (P.drop_red(rgb)[60, 200] == 255).all()         # red="drop" removes both


def test_junk_speck_at_the_edge():
    assert P.is_junk("…", 0.99, at_edge=True)
    assert P.is_junk("- -", 0.99, at_edge=True)
    assert not P.is_junk("…", 0.99)
    assert not P.is_junk("ក…", 0.99, at_edge=True)
    assert not P.is_junk("12", 0.99, at_edge=True)


def test_auto_modality_and_rotation_keep_the_confident_read():
    from nary.infer import Reader

    def fake_read(self, gray, modality, batch):
        # wide crops read well; scene reads better than print
        return [{"text": f"{modality}{g.shape[1] > g.shape[0]}", "scores": {}, "reread": False,
                 "confidence": (0.5 if g.shape[1] > g.shape[0] else 0.2) + (0.2 if modality == "scene" else 0.0)}
                for g in gray]

    r = object.__new__(Reader)
    r._read = fake_read.__get__(r)
    tall = np.full((200, 40), 255, np.uint8)
    wide = np.full((40, 200), 255, np.uint8)
    out = r.read_scored([wide, tall], "auto", rotate=1.2)
    assert out[0]["text"] == "sceneTrue" and out[0]["modality"] == "scene" and out[0]["rotation"] == 0
    assert out[1]["text"] == "sceneTrue" and out[1]["rotation"] in (90, 270)
    out = r.read_scored([tall], "print")                 # no rotate: read as given
    assert out[0]["rotation"] == 0 and out[0]["modality"] == "print"


def test_photo_modalities_use_the_photo_detector(monkeypatch):
    calls = []

    class _D:
        def __init__(self, name):
            self.name = name

        def __call__(self, gray):
            calls.append(self.name)
            return []

    r = object.__new__(P.PageReader)
    r.detector, r.reader, r.red = _D("doc"), _Reader(), None
    r._photo, r._photo_detector, r._repo = "hub", None, P.REPO
    r._make = lambda path: _D(f"photo:{Path(path).name}")
    monkeypatch.setattr(P, "photo_detector_path", lambda repo: Path("/x/detector_photo/detect.onnx"))
    img = np.full((60, 200), 255, np.uint8)
    for m in ("print", "scene", "auto", "handwriting"):
        r.read(img, m)
    assert calls == ["doc", "photo:detect.onnx", "photo:detect.onnx", "doc"]
    # a repo without a photo detector falls back to the document detector
    calls.clear()
    r._photo_detector = None
    monkeypatch.setattr(P, "photo_detector_path", lambda repo: None)
    r.read(img, "scene")
    assert calls == ["doc"]
    # an explicit detector without a photo detector is used for every modality
    calls.clear()
    r._photo, r._photo_detector = None, None
    r.read(img, "scene")
    assert calls == ["doc"]


def test_no_photo_detector_from_the_hub_by_default():
    assert P.PHOTO_FROM_HUB is False


def test_drop_marks_removes_pieces_of_a_line_and_keeps_real_text():
    def ln(x0, y0, x1, y1, text, conf=0.95):
        return {"polygon": np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), "text": text, "confidence": conf}
    big = ln(0, 100, 900, 260, "ការគ្រប់គ្រងសំរាមនៅ")
    kept = lambda *small: [x["text"] for x in P.drop_marks([big, *small])][1:]  # noqa: E731
    assert kept(ln(560, 110, 600, 135, "0", 0.99)) == []             # the ring of a vowel sign, inside the box
    assert kept(ln(560, 70, 600, 95, "o", 0.9)) == []                # ... or touching its top edge
    assert kept(ln(560, 110, 600, 135, "5", 0.4)) == []              # an unsure 1-2 character read
    assert kept(ln(560, 110, 600, 135, "5", 0.9)) == ["5"]           # a sure one stays
    assert kept(ln(300, 110, 420, 150, "បាន", 0.3)) == ["បាន"]       # a word stays (a box over several rows)
    assert kept(ln(560, 20, 600, 45, "0", 0.9)) == ["0"]             # further away
    assert kept(ln(950, 150, 1000, 200, "0", 0.9)) == ["0"]          # beside the line (a table cell)
    latin = [ln(0, 100, 900, 260, "NatureFRESH"), ln(560, 110, 600, 135, "0", 0.9)]
    assert len(P.drop_marks(latin)) == 2                             # only on Khmer lines
