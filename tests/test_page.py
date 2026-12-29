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
    pg = _reader().read_pdf(path)[0]                            # hidden text that is not on the page
    assert pg.source == "ocr" and pg.text_layer == "broken" and pg.lines != khmer
    pg = _reader().read_pdf(path, text_layer="always")[0]
    assert pg.source == "pdf_text" and pg.lines == khmer
    monkeypatch.setattr(P, "pdf_text_lines", lambda pg, scale: (_lines((0, 0, 100, 20, "RksYg")), True))
    pg = _reader().read_pdf(path)[0]                            # legacy font: read the image instead
    assert pg.source == "ocr" and pg.legacy_font_suspect
    assert _reader().read_pdf(path, text_layer="always")[0].source == "pdf_text"
    assert pdfium is not None


def _typed(*rows):
    """Characters and boxes as a PDF gives them: each row of text at 10 px a letter."""
    chars, boxes = [], []
    for k, t in enumerate(rows):
        for i, c in enumerate(t + "\n"):
            chars.append(c)
            boxes.append([10 * i, 40 * k + 5, 10 * i + 8, 40 * k + 25] if not c.isspace() else [0, 0, 0, 0])
    return chars, np.array(boxes, np.float32)


def test_pdf_text_is_used_only_where_it_agrees_with_the_page():
    read = ["សិស្សវិទ្យាល័យ", "ក្រសួងអប់រំ", "Ministry of Education", "Phnom Penh, 2O26"]
    lines = [dict(x, confidence=0.95 if k < 3 else 0.6) for k, x in enumerate(_lines(*[(0, 40 * k, 400, 40 * k + 30, t) for k, t in enumerate(read)]))]
    good = ["សិស្សវិទ្យាល័យ", "ក្រសួងអប់រំ", "Ministry of Education", "Phnom Penh, 2026"]
    lines.append(dict(lines[2], id=4, order=4, polygon=[[0, 160], [400, 160], [400, 190], [0, 190]], text="Annual report"))
    out, how = P.exact_text(lines, *_typed(*good, "Annual report"))
    assert how == "used" and [x["text"] for x in out] == good + ["Annual report"] and all(x["confidence"] is None for x in out)
    broken = ["សិសសវិទយាល័យ", "ករ្សងួអបរំ់"] + good[2:] + ["Annual report"]           # letters lost and moved: Khmer is read
    out, how = P.exact_text(lines, *_typed(*broken))
    assert how == "partly" and [x["text"] for x in out] == read[:2] + good[2:] + ["Annual report"]
    assert P.exact_text(lines, [], np.zeros((0, 4), np.float32)) == (lines, "broken")


def test_two_boxes_that_share_a_piece_of_text():
    lines = _lines((0, 0, 100, 20, "Invoice date"), (80, 0, 200, 20, "te :25-10"), (0, 40, 40, 60, "Pr"), (15, 40, 120, 60, "Price off"),
                   (0, 80, 50, 100, "Total"), (45, 80, 120, 100, "$2.59"),
                   (0, 120, 100, 140, "Dance A"), (86, 120, 300, 140, "Apsara show"))
    drop, again = P.doubled(lines)
    assert drop == {2} and list(again) == [1, 6] and again[6][1].tolist() == [86, 120] and again[1][0].tolist() == [100, 0] and again[1][1].tolist() == [200, 0]


def test_a_text_region_without_a_line_is_read():
    lines = _lines((0, 0, 100, 20, "Waiting no"))
    region = lambda label, box, ids=(): {"label": label, "box": box, "lines": list(ids)}            # noqa: E731
    got = P.silent(lines, [region("paragraph", [0, 0, 100, 20], [0]), region("title", [30, 40, 80, 90]), region("figure", [0, 100, 50, 150]),
                           region("title", [0, 2, 60, 18])])
    assert [q.tolist() for q in got] == [[[30, 40], [80, 40], [80, 90], [30, 90]]]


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


def test_save_images_and_split_a_line_over_two_cells(tmp_path):
    from nary.page import read_parts, save_images
    img = np.zeros((200, 300, 3), np.uint8)
    img[20:80, 30:120] = (10, 20, 200)
    regs = [{"id": 0, "order": 0, "label": "figure", "box": [30, 20, 120, 80]},
            {"id": 1, "order": 1, "label": "picture", "box": [150, -5, 320, 90], "background": False},
            {"id": 2, "order": 2, "label": "figure", "box": [0, 0, 50, 50], "background": True},
            {"id": 3, "order": 3, "label": "table", "box": [0, 0, 50, 50]}]
    assert save_images(img, regs, tmp_path / "images", "doc") == 2
    assert regs[0]["image"] == "images/doc.figure-1.png" and regs[1]["image"] == "images/doc.picture-1.png"
    assert "image" not in regs[2] and "image" not in regs[3]
    import cv2
    back = cv2.imread(str(tmp_path / "images/doc.figure-1.png"))
    assert back.shape == (60, 90, 3) and back[5, 5].tolist() == [10, 20, 200]

    class Two:
        def read_scored(self, crops, modality, **kw):
            assert len(crops) == 2
            return [{"text": t, "confidence": 0.9} for t in ("01", "name")]
    lines = [{"id": 0, "order": 0, "polygon": [[0, 0], [100, 0], [100, 20], [0, 20]], "text": "01 name", "confidence": 0.5},
             {"id": 1, "order": 1, "polygon": [[0, 30], [100, 30], [100, 50], [0, 50]], "text": "next", "confidence": 0.5}]
    out = read_parts(Two(), np.full((60, 120), 255, np.uint8), lines, {0: [(0.0, 0.3), (0.35, 1.0)]})
    assert [x["text"] for x in out] == ["01", "name", "next"] and [x["id"] for x in out] == [0, 1, 2]
    assert out[1]["polygon"][0] == [35.0, 0.0]


def test_a_pale_broken_round_stamp_is_lifted_and_the_text_under_it_stays():
    rgb = np.full((900, 700, 3), 250, np.uint8)
    yy, xx = np.mgrid[:900, :700]
    d, turn = np.hypot(yy - 600, xx - 400), np.arctan2(yy - 600, xx - 400)
    ring = (np.abs(d - 70) < 3) & (np.sin(9 * turn) < 0.8)                  # gaps all around: no single shape
    rgb[ring | ((np.abs(d - 30) < 4) & (np.sin(5 * turn) < 0.5))] = (240, 170, 175)
    rgb[595:606, 250:560] = (40, 38, 40)                                   # a black text line through it
    rgb[100:112, 60:640] = (215, 40, 50)                                   # a red heading
    out = P.drop_red(rgb, only_stamps=True)
    assert len(P.round_stamps(rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1:].max(2), rgb[:, :, 0].astype(np.int16))) == 1
    assert out[ring & (np.abs(yy - 600) > 12)].min() > 225                  # the ink is paper now
    assert out[600, 300:500].max() < 80 and (out[105, 300] == (215, 40, 50)).all()
    assert P.drop_red(np.full((300, 300, 3), 255, np.uint8), only_stamps=True).min() == 255


def test_read_missed_goes_between_its_neighbours():
    def ln(k, x):
        return {"id": k, "order": k, "polygon": [[x, 0], [x + 40, 0], [x + 40, 20], [x, 20]], "text": "abc"[k], "confidence": 0.9}

    class R:
        def read_scored(self, crops, modality, **kw):
            return [{"text": "7", "confidence": 0.99}, {"text": "8", "confidence": 0.2}]
    q = [np.float32([[x, 0], [x + 30, 0], [x + 30, 20], [x, 20]]) for x in (110, 300)]
    out = P.read_missed(R(), np.full((40, 400), 255, np.uint8), [ln(0, 0), ln(1, 50), ln(2, 200)], q)
    assert [x["text"] for x in out] == ["a", "b", "7", "c"] and [x["id"] for x in out] == [0, 1, 2, 3]
