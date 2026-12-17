import json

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
    def read_scored(self, crops, modality="print"):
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
