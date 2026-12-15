import importlib.util
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

spec = importlib.util.spec_from_file_location("leak_filter", Path(__file__).resolve().parents[1] / "scripts/leak_filter.py")
lf = importlib.util.module_from_spec(spec); spec.loader.exec_module(lf)


def _line():
    im = Image.new("L", (300, 48), 255)
    ImageDraw.Draw(im).rectangle((20, 15, 260, 30), fill=0)
    ImageDraw.Draw(im).rectangle((60, 8, 90, 40), fill=60)
    return im


def test_recropped_copy_is_close_and_a_different_line_is_far():
    a = _line()
    b = ImageOps.expand(a, border=3, fill=255)
    c = Image.new("L", (300, 48), 255); ImageDraw.Draw(c).ellipse((100, 5, 140, 45), fill=0)
    d = lambda x, y: bin(lf.dhash(x) ^ lf.dhash(y)).count("1")
    assert d(a, b) <= 10 < d(a, c)


def test_index_without_text_still_matches_images(tmp_path):
    im = _line()
    h = f"{lf.dhash(im):064x}"
    (tmp_path / "a_hashes.tsv").write_text(f"key\tsha1\tdhash16\nk1\tabc\t{h}\n", encoding="utf-8")
    idx = lf.LeakIndex([tmp_path / "a_hashes.tsv"])
    assert idx.txt == {} and idx.check(image=im) is not None


def test_private_hash_file_replaces_the_public_one(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from nary.hashes import hash_files
    (tmp_path / "splits").mkdir(); (tmp_path / "data/splits_private").mkdir(parents=True)
    for name in ("a_hashes.tsv", "b_hashes.tsv"):
        (tmp_path / "splits" / name).write_text("key\n")
    (tmp_path / "data/splits_private/b_hashes.tsv").write_text("key\n")
    assert hash_files(tmp_path / "splits") == [tmp_path / "splits/a_hashes.tsv", tmp_path / "data/splits_private/b_hashes.tsv"]
