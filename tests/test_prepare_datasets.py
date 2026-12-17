import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("prepare_datasets", ROOT / "scripts/prepare_datasets.py")
pd = importlib.util.module_from_spec(spec)
sys.modules["prepare_datasets"] = pd
spec.loader.exec_module(pd)


def _png(im: Image.Image, fmt="PNG", **kw) -> bytes:
    b = io.BytesIO(); im.save(b, fmt, **kw); return b.getvalue()


def _dark(im: Image.Image) -> float:
    """Share of dark pixels."""
    return float((np.asarray(im.convert("L")) < 128).mean())


@pytest.fixture(autouse=True)
def worker(tmp_path):
    pd.W.clear()
    pd.W.update({"leak": pd.LeakIndex([]), "allowed": set(pd.default_fallback()),
                 "ctx": {"splits": {"khmerst": {"00000": "train", "00001": "test"}, "thareah": {"train/1.jpg": "train"},
                                    "soyvitou_hw": {"trainset-00000": "val"}, "wild_khmer": {"train-00001": "val"}},
                         "textbook_val": {"vinheasamathG12#0"}}})


@pytest.mark.parametrize("label, expected", [
    ("$B$ : «គេចាប់បានប៊ូលទាំងបីមានលេខចែកមិនដាច់នឹង 5 »", "B : «គេចាប់បានប៊ូលទាំងបីមានលេខចែកមិនដាច់នឹង 5 »"),
    ("ឆ្លាស់ដែលមានតង់ស្យុងផ្តល់ $250V$ ។ ពេលគេភ្ជាប់រេស៊ីស្តង់", "ឆ្លាស់ដែលមានតង់ស្យុងផ្តល់ 250V ។ ពេលគេភ្ជាប់រេស៊ីស្តង់"),
    ("$F(0, 5)$", "F(0, 5)"),
    ("I. គណនាលីមីត", "I. គណនាលីមីត"),
])
def test_simple_latex_is_unwrapped(label, expected):
    assert pd.textbook_label(label) == (expected, None)


@pytest.mark.parametrize("label, reason", [
    ("$\\mathbb{N}$: សំណុំចំនួនគត់ធម្មជាតិ", "LaTeX: complex formula"),
    ("ឃ. $\\lim_{x \\to 1} \\frac{1}{(1 - x)^2}$ តាង $z = 1 - x$", "LaTeX: complex formula"),
    ("គេបាន $x^2 + 1$", "LaTeX: complex formula"),
    ("$a_n$ ជាស្វីត", "LaTeX: complex formula"),
    ("តម្លៃ $5 ដុល្លារ", "LaTeX: unbalanced $"),
    ("\\frac12 នៃចំនួន", "LaTeX: command outside $...$"),
])
def test_complex_latex_is_dropped(label, reason):
    assert pd.textbook_label(label) == (None, reason)


@pytest.mark.parametrize("image_id, page", [
    ("page_0109_line_004.png", "page_0109"),
    ("vinheasamathG12-000798.png", "vinheasamathG12#31"),
    ("conti-infi_intergral-421.png", "conti-infi_intergral#16"),
    ("khmer_math_g10_p1_00001", "khmer_math_g10_p1#0"),
])
def test_textbook_page(image_id, page):
    assert pd.textbook_page(image_id) == page


def test_textbook_lines_use_the_val_pages():
    row = {"image": {"path": "vinheasamathG12-000003.png", "bytes": _png(Image.new("RGB", (200, 40), "white"))},
           "label": "$B$ : ក"}
    (ln,) = pd.textbook_lines("image.path", "label")(row, {}, pd.W["ctx"])
    assert (ln.split, ln.text, ln.drop) == ("val", "B : ក", None)


def test_math_textbook_copy_of_a_text_book_line_is_dropped():
    pic = Image.new("RGB", (200, 40), "white"); ImageDraw.Draw(pic).rectangle((10, 10, 150, 30), fill="black")
    in_text_book, in_math = _png(pic), _png(pic, compress_level=1)
    assert in_text_book != in_math
    ctx = {**pd.W["ctx"], "text_book_lines": {("probab-vector100.png", pd.pixel_hash(pd.open_image(in_text_book)))}}
    row = {"image": {"path": "probab-vector100.png", "bytes": in_math}, "label": "នៅក្នុងំហុំសំណាក"}
    (ln,) = pd.textbook_lines("image.path", "label")(row, {}, ctx)
    assert ln.drop == "corrected copy in khmer-text-book"
    other = {"image": {"path": "probab-vector100.png", "bytes": _png(Image.new("RGB", (201, 40), "white"))}, "label": "ក"}
    assert pd.textbook_lines("image.path", "label")(other, {}, ctx)[0].drop is None


def test_math_v2_lines_ids_latex_and_text_book_copies():
    pic = _png(Image.new("RGB", (200, 40), "white"))
    meta = {"file": "data/train-00003-of-00015.parquet", "row": 7}
    ctx = {**pd.W["ctx"], "text_book_texts": {pd.normalize("លីមីតនៃអនុគមន៍")}}
    row = {"image": {"path": "crop_000036.png", "bytes": pic}, "label": "$B$ : ក"}
    (ln,) = pd.math_v2_lines(row, meta, ctx)
    assert ln.id == "train-00003-of-00015/crop_000036.png"
    assert (ln.text, ln.drop) == ("B : ក", None) and ln.split in ("train", "val")
    hard = {"image": {"path": "crop_000037.png", "bytes": pic}, "label": "$\\lim_{x \\to 0} f(x)$ ក"}
    assert pd.math_v2_lines(hard, meta, ctx)[0].drop == "LaTeX: complex formula"
    copy = {"image": {"path": "crop_000038.png", "bytes": pic}, "label": "លីមីតនៃអនុគមន៍"}
    assert pd.math_v2_lines(copy, meta, ctx)[0].drop == "same text in khmer-text-book"


def test_math_v2_named_lines_follow_the_textbook_val_pages():
    pic = _png(Image.new("RGB", (60, 20), "white"))
    meta = {"file": "data/train-00000-of-00015.parquet", "row": 0}
    ctx = {**pd.W["ctx"], "textbook_val": {"vinheasamathG12#0"}}
    row = {"image": {"path": "vinheasamathG12-000003.png", "bytes": pic}, "label": "ក"}
    assert pd.math_v2_lines(row, meta, ctx)[0].split == "val"
    row = {"image": {"path": "vinheasamathG12-000103.png", "bytes": pic}, "label": "ក"}
    assert pd.math_v2_lines(row, meta, ctx)[0].split == "train"


def test_math_v2_crop_names_val_split_is_stable_and_about_two_percent():
    pic = _png(Image.new("RGB", (60, 20), "white"))
    meta = {"file": "data/train-00000-of-00015.parquet", "row": 0}
    splits = [pd.math_v2_lines({"image": {"path": f"crop_{i:06d}.png", "bytes": pic}, "label": "ក"}, meta, pd.W["ctx"])[0].split
              for i in range(3000)]
    again = [pd.math_v2_lines({"image": {"path": f"crop_{i:06d}.png", "bytes": pic}, "label": "ក"}, meta, pd.W["ctx"])[0].split
             for i in range(3000)]
    assert splits == again and 0.01 < splits.count("val") / 3000 < 0.03


def test_math_v2_is_registered_with_its_rules():
    src = pd.SOURCES["math_textbook_v2"]
    assert src.modality == "print" and src.cap_copies == 20 and src.text_leak
    assert src.ctx is pd.text_book_texts and "krotreaksmey/khmer-math-textbook_v2" in pd.REV


def test_wild_box_is_top_left_bottom_right_on_a_0_1000_scale():
    x0, y0, x1, y1 = pd.wild_box([568, 96, 913, 973], 967, 475)
    assert (round(x0), round(y0), round(x1), round(y1)) == (93, 270, 941, 434)


def _photo_with_text_block():
    """Upright 600 x 300 photo, dark block at x 100-400, y 50-100."""
    im = Image.new("RGB", (600, 300), "white")
    ImageDraw.Draw(im).rectangle((100, 50, 400, 100), fill="black")
    return im


def test_wild_khmer_crops_the_box():
    row = {"image": {"bytes": _png(_photo_with_text_block())},
           "text": json.dumps({"regions": [{"bbox_2d": [167, 167, 333, 667], "label": "ផ្ទះ"}]})}
    (ln,) = pd.wild_khmer_lines(row, {"part": "train", "row": 0}, pd.W["ctx"])
    assert ln.id == "train-00000:0" and ln.split == "train" and ln.text == "ផ្ទះ"
    assert _dark(ln.image) > 0.6


def test_wild_khmer_boxes_sit_on_the_rotated_photo_scaled_by_the_stored_size():
    upright = Image.new("RGB", (600, 300), "white")
    ImageDraw.Draw(upright).rectangle((50, 50, 200, 100), fill="black")
    stored = upright.rotate(90, expand=True)
    exif = Image.Exif(); exif[274] = 6
    box = [83, 167, 167, 667]
    row = {"image": {"bytes": _png(stored, "JPEG", exif=exif.tobytes(), quality=95)},
           "text": json.dumps({"regions": [{"bbox_2d": box, "label": "ផ្ទះ"}]})}
    (ln,) = pd.wild_khmer_lines(row, {"part": "train", "row": 1}, pd.W["ctx"])
    assert ln.split == "val"
    assert ln.image.width > ln.image.height and _dark(ln.image) > 0.6
    x0, y0, x1, y1 = pd.wild_box(box, 600, 300)
    assert _dark(upright.crop((int(x0), int(y0), int(x1), int(y1)))) < 0.1


def _tilted_page():
    im = Image.new("RGB", (800, 600), "white")
    quad = [(100, 100), (500, 140), (496, 180), (96, 140)]
    ImageDraw.Draw(im).polygon(quad, fill="black")
    return im, quad


def test_order_quad_any_start_point():
    _, quad = _tilted_page()
    for k in range(4):
        q = pd.order_quad(np.float32(quad[k:] + quad[:k]))
        assert tuple(q[0]) == (100, 100) and tuple(q[2]) == (496, 180)
    diamond = np.float32([(50, 0), (100, 50), (50, 100), (0, 50)])
    assert len({tuple(p) for p in pd.order_quad(diamond)}) == 4


def test_newspaper_shapes():
    page, quad = _tilted_page()
    lm = {"imageWidth": 800, "imageHeight": 600, "shapes": [
        {"points": quad, "attributes": {"text_content": "ព័ត៌មាន​ជាតិ"}, "description": ""},
        {"points": quad, "attributes": {}, "description": "ដោយ សុខ សុភា"},
        {"points": quad, "attributes": {}, "description": ""}]}
    row = {"config_id": "config_03", "image": {"bytes": _png(page)}, "labelme_annotations": json.dumps(lm)}
    a, b, c = pd.newspaper_lines(row, {"row": 7}, pd.W["ctx"])
    assert a.text == "ព័ត៌មាន​ជាតិ" and b.text == "ដោយ សុខ សុភា" and c.drop == "no text in shape"
    assert a.id == "config_03:7:0"
    w, h = a.image.size
    assert 390 < w < 440 and 40 < h < 60
    assert _dark(a.image.crop((10, 8, w - 10, h - 8))) > 0.9


def test_khmerst_polygons_and_locked_photos():
    page, quad = _tilted_page()
    row = {"image": {"bytes": _png(page)}, "annotations": {"polygons": [sum(map(list, quad), [])], "texts": ["ហាង"]}}
    (ln,) = pd.khmerst_lines(row, {"base": 0, "row": 0}, pd.W["ctx"])
    assert (ln.id, ln.split, ln.text) == ("00000:0", "train", "ហាង") and _dark(ln.image) > 0.5
    (t,) = pd.khmerst_lines(row, {"base": 0, "row": 1}, pd.W["ctx"])
    assert t.split == "test" and t.image is None
    assert pd.finish(t)["drop"] == "locked test split"


def test_handwriting_ids_follow_the_split_files():
    img = _png(Image.new("RGB", (120, 40), "white"))
    (t,) = pd.thareah_lines({"file_name": "1.jpg", "text": "ក", "bytes": img}, {"part": "train"}, pd.W["ctx"])
    (s,) = pd.soyvitou_hw_lines({"image": {"bytes": img}, "text": "ខ"}, {"file": "trainset.parquet", "row": 0}, pd.W["ctx"])
    (u,) = pd.soyvitou_hw_lines({"image": {"bytes": img}, "text": "ខ"}, {"file": "testset.parquet", "row": 3}, pd.W["ctx"])
    assert (t.id, t.split, s.id, s.split, u.split) == ("train/1.jpg", "train", "trainset-00000", "val", "missing")


def _line(text, size=(300, 40), **kw):
    return pd.Line("x", text, image=Image.new("RGB", size, "white"), **kw)


@pytest.mark.parametrize("line, drop", [
    (_line("ក\nខ"), "multi-line label"),
    (_line(" ​ "), "empty label"),
    (_line("ក 你"), "characters outside vocab"),
    (_line("ក", size=(2000, 40)), "wider than 1600 px at 48 px high"),
    (_line("ក", split="val", drop="vertical text"), "vertical text"),
])
def test_finish_drops(line, drop):
    assert pd.finish(line)["drop"] == drop


def test_finish_normalizes_and_encodes():
    r = pd.finish(_line("ស្រ្តី​  ABC", size=(200, 40)))
    assert r["text"] == "ស្ត្រី ABC" and r["width"] == 240
    assert Image.open(io.BytesIO(r["webp"])).size == (240, 48)


def test_finish_drops_leaks(tmp_path):
    from leak_filter import build_index
    (tmp_path / "images").mkdir()
    im = Image.new("RGB", (300, 40), "white"); ImageDraw.Draw(im).rectangle((20, 10, 200, 30), fill="black")
    im.save(tmp_path / "images/t.png")
    (tmp_path / "labels.jsonl").write_text(json.dumps({"key": "t", "image": "images/t.png", "text": "ព្រះរាជាណាចក្រកម្ពុជា"}) + "\n")
    build_index(tmp_path / "labels.jsonl", tmp_path / "t_hashes.tsv")
    pd.W["leak"] = pd.LeakIndex([tmp_path / "t_hashes.tsv"])
    assert pd.finish(pd.Line("a", "ផ្សេង", image=im))["drop"] == "leak (dhash)"
    assert pd.finish(_line("ព្រះរាជាណាចក្រកម្ពុជា"))["drop"] == "leak (text)"
    assert "drop" not in pd.finish(_line("ផ្សេងទៀត"))
    assert "drop" not in pd.finish(_line("ព្រះរាជាណាចក្រកម្ពុជា"), text_leak=False)
    assert pd.finish(pd.Line("a", "ផ្សេង", image=im), text_leak=False)["drop"] == "leak (dhash)"
    assert not pd.SOURCES["nary_synth"].text_leak and pd.SOURCES["khmerst"].text_leak and pd.SOURCES["text_book"].text_leak


def _fake_source(n_rows=30, texts=None):
    img = _png(Image.new("RGB", (100, 30), "white"))
    rows = [{"image": {"bytes": img, "path": f"r{i}"}, "text": (texts or (lambda i: f"ក{i}"))(i)} for i in range(n_rows)]
    chunks = [pd.Chunk("mem", 10, meta={"start": 10 * k, "rows": rows[10 * k:10 * k + 10]}) for k in range(n_rows // 10)]
    return pd.Source("test/fake", "print", lambda: chunks, pd.line_rows("text"), read=lambda ch, cols: ch.meta["rows"])


def _shard_texts(folder: Path) -> list[str]:
    out = []
    for p in sorted(folder.glob("train-*.tar")):
        with tarfile.open(p) as tf:
            out += [json.loads(tf.extractfile(m).read())["text"] for m in tf if m.name.endswith(".json")]
    return out


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    (tmp_path / "idx").mkdir()
    (tmp_path / "idx/khob_hashes.tsv").write_text("key\tsha1\tdhash16\ttext_clean\n")
    monkeypatch.setattr(pd, "leak_paths", lambda: [tmp_path / "idx/khob_hashes.tsv"])
    monkeypatch.setattr(pd, "SHARD_LINES", 8)
    return tmp_path


def test_run_writes_shards_report_and_contact_sheet(monkeypatch, fake_run):
    monkeypatch.setitem(pd.SOURCES, "fake", _fake_source())
    st = pd.run("fake", fake_run / "out", workers=0)
    folder = fake_run / "out/fake"
    assert st["done"] and st["lines_out"]["train"] == 30 and _shard_texts(folder) == [f"ក{i}" for i in range(30)]
    with tarfile.open(folder / "train-000000.tar") as tf:
        j = json.loads(tf.extractfile("fake_000000000_0000.json").read())
    assert j == {"key": "fake_000000000_0000", "text": "ក0", "source": "test/fake", "id": "r0", "modality": "print",
                 "split": "train", "width": 160, "clusters": 2}
    assert json.loads((folder / "report.json").read_text())["lines_in"] == 30
    assert (folder / "contact_sheet.html").read_text().count("<tr>") == 30


def test_copies_of_a_text_are_capped(monkeypatch, fake_run):
    src = _fake_source(texts=lambda i: "ដដែល" if i % 3 else f"ក{i}")
    src.cap_copies = 5
    monkeypatch.setitem(pd.SOURCES, "fake", src)
    st = pd.run("fake", fake_run / "out", workers=0)
    assert st["lines_out"]["train"] == 10 + 5 and st["dropped"] == {"text seen 5 times already": 15}


def test_a_stopped_run_resumes_to_the_same_shards(monkeypatch, fake_run):
    monkeypatch.setitem(pd.SOURCES, "fake", _fake_source())
    pd.run("fake", fake_run / "whole", workers=0)
    real, calls = pd.write_shard, []

    def crash_on_third(path, samples):
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt
        real(path, samples)
    monkeypatch.setattr(pd, "write_shard", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        pd.run("fake", fake_run / "resumed", workers=0)
    monkeypatch.setattr(pd, "write_shard", real)
    st = pd.run("fake", fake_run / "resumed", workers=0)
    assert st["lines_in"] == 30 and _shard_texts(fake_run / "resumed/fake") == _shard_texts(fake_run / "whole/fake")


class _Api:
    def __init__(self, private=None):
        self.private, self.created = private, []

    def repo_info(self, repo, repo_type):
        from huggingface_hub.utils import RepositoryNotFoundError
        if self.private is None:
            err = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
            Exception.__init__(err, "missing")
            raise err
        return type("Info", (), {"private": self.private})()

    def create_repo(self, repo, repo_type, private):
        self.created.append((repo, private)); self.private = private


def test_push_refuses_a_public_repo():
    with pytest.raises(SystemExit, match="not private"):
        pd.ensure_private(_Api(private=False))


def test_push_creates_a_private_repo_when_missing():
    api = _Api(private=None)
    pd.ensure_private(api)
    assert api.created == [(pd.PUSH_REPO, True)]


def test_pushed_state_lists_nothing_unpushed(monkeypatch, fake_run):
    """A new runtime resumes from the state on the Hub; it must not try to upload shards it lacks."""
    monkeypatch.setitem(pd.SOURCES, "fake", _fake_source())
    monkeypatch.setattr(pd, "PUSH_EVERY", 2)
    pushed = []
    monkeypatch.setattr(pd, "ensure_private", lambda api, repo=pd.PUSH_REPO: None)
    monkeypatch.setattr(pd, "push", lambda api, name, files: pushed.append(
        ([f.name for f in files], json.loads((fake_run / "out/fake/state.json").read_text())["unpushed"])))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: object())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    pd.run("fake", fake_run / "out", do_push=True, workers=0)
    assert all(unpushed == [] for _, unpushed in pushed)
    names = [n for files, _ in pushed for n in files if n.endswith(".tar")]
    assert sorted(names) == sorted(p.name for p in (fake_run / "out/fake").glob("*.tar"))
    assert "contact_sheet.html" in pushed[-1][0]


def test_math_textbook_is_excluded_with_a_reason():
    assert "math_textbook" not in pd.SOURCES and "30%" in pd.EXCLUDED["math_textbook"]


def test_text_book_identical_text_cap():
    assert pd.SOURCES["text_book"].cap_copies == 20


def test_faded_newspaper_pages_are_dropped():
    assert pd.FADED.search("config_4696_dark_moul_extreme_heavy_tilt_col2")
    assert pd.FADED.search("config_4709_dark_khmer_extreme_heavy_tilt_col2")
    assert not pd.FADED.search("config_4705_vintage_kantumruy_extreme_flat_col2")
    assert not pd.FADED.search("config_4711_poster_bokor_light_heavy_tilt_col2")


def test_stable_val_is_fixed_and_about_the_right_share():
    keys = [str(i) for i in range(100_000)]
    share = sum(pd.stable_val(k, 2) for k in keys) / len(keys)
    assert 0.0015 < share < 0.0025
    assert [pd.stable_val(k, 2) for k in keys[:500]] == [pd.stable_val(k, 2) for k in keys[:500]]


def test_nary_leaders_source():
    import prepare_datasets as pd
    s = pd.SOURCES["nary_leaders"]
    assert s.repo == "Nary-ocr/nary-leaders" and s.text_leak is False and s.no_push is None
