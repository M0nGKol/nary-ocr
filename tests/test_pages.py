import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predict_pages
import prepare_pages

from nary import pages


def box(x, y, w=200, h=40):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def page(lines, **kw):
    out = {"key": "p", "set": "s", "partial": False, "ordered": True, "lines": []}
    out.update(kw)
    for i, (x, y, t) in enumerate(lines):
        out["lines"].append({"polygon": box(x, y), "text": t, "order": i})
    return out


GT = page([(0, 0, "ក ខ"), (0, 100, "គ ឃ"), (0, 200, "ង ច")])


def test_poly_iou():
    assert pages.poly_iou(box(0, 0), box(0, 0)) == 1.0
    assert pages.poly_iou(box(0, 0), box(500, 0)) == 0.0
    assert abs(pages.poly_iou(box(0, 0), box(100, 0)) - 1 / 3) < 1e-6


def test_perfect_page():
    s = pages.score_page(GT, GT)
    assert s["ordered_edits"] == 0 and s["tp"] == 3
    assert pages.summarize([s])["order_agreement"] == 1.0


def test_missing_page_counts_every_character():
    s = pages.summarize([pages.score_page(GT, None)])
    assert s["recall"] == 0 and s["page_cer_ordered"] == 1.0


def test_swap_and_extra_line():
    pred = page([(0, 100, "គ ឃ"), (0, 0, "ក ខ"), (0, 200, "ង ច"), (0, 400, "ឆ")])
    s = pages.summarize([pages.score_page(GT, pred)])
    assert s["recall"] == 1.0 and abs(s["precision"] - 0.75) < 1e-6
    assert s["line_cer"] == 0.0 and s["page_cer_unordered"] > 0
    assert s["page_cer_ordered"] > s["page_cer_unordered"]
    assert s["order_agreement"] < 1.0


def test_partial_page_ignores_extras_and_order():
    gt = page([(0, 0, "ក ខ")], partial=True, ordered=False)
    pred = page([(0, 0, "ក ខ"), (0, 300, "ឆ")])
    s = pages.summarize([pages.score_page(gt, pred)])
    assert s["precision"] == 1.0 and s["page_cer_unordered"] == 0.0
    assert s["page_cer_ordered"] is None


def test_ignore_lines_are_neither_missed_nor_extra():
    gt = page([(0, 0, "ក ខ"), (0, 100, "")])
    gt["lines"][1]["ignore"] = True
    for pred in (page([(0, 0, "ក ខ")]), page([(0, 0, "ក ខ"), (0, 100, "x")])):
        s = pages.summarize([pages.score_page(gt, pred)])
        assert s["recall"] == 1.0 and s["precision"] == 1.0 and s["page_cer_unordered"] == 0.0


def test_leaders_collapse():
    assert pages._norm("ចម្លើយ៖ " + "." * 60, "collapse") == "ចម្លើយ៖ …"
    assert pages._norm("ក ... ខ", "collapse") == "ក ... ខ"
    assert pages._norm("១.៥ គ.ម", "collapse") == pages._norm("១.៥ គ.ម")
    gt = page([(0, 0, "ចម្លើយ៖ " + "." * 60)])
    pred = page([(0, 0, "ចម្លើយ៖ " + "." * 40)])
    keep = pages.summarize([pages.score_page(gt, pred)])
    flat = pages.summarize([pages.score_page(gt, pred, "collapse")])
    assert keep["line_cer"] > 0.2 and flat["line_cer"] == 0.0


def test_evaluate_by_field(tmp_path):
    a, b = dict(GT, key="a", layout="x"), dict(GT, key="b", layout="y")
    (tmp_path / "gt.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n", encoding="utf-8")
    (tmp_path / "pr.jsonl").write_text(json.dumps(a) + "\n", encoding="utf-8")
    out = pages.evaluate(tmp_path / "gt.jsonl", tmp_path / "pr.jsonl", "layout")
    assert out["missing_pages"] == 1
    assert out["by_layout"]["x"]["page_cer_ordered"] == 0.0
    assert out["by_layout"]["y"]["page_cer_ordered"] == 1.0
    assert "layout=x" in pages.table(out)


def test_prepare_rendered(tmp_path, monkeypatch):
    src = tmp_path / "dev"
    (src / "images").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "page_00000.jpg"), np.full((300, 200), 255, np.uint8))
    row = {"key": "page_00000", "image": "images/page_00000.jpg", "width": 200, "height": 300,
           "layout": "form", "style": "scan",
           "lines": [{"polygon": box(10, 10, 100, 30), "text": "ក", "order": 0, "role": "body"}]}
    (src / "labels.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = prepare_pages.rendered(src)
    assert len(out) == 1
    p = out[0]
    assert p["key"].startswith("rendered-") and p["layout"] == "form" and p["style"] == "scan"
    assert p["ordered"] and not p["partial"] and (prepare_pages.ROOT / p["image"]).is_file()
    assert p["lines"][0]["text"] == "ក"


def test_straighten_keeps_text_upright():
    img = np.full((200, 400), 255, np.uint8)
    cv2.rectangle(img, (50, 80), (350, 120), 0, -1)
    crop = predict_pages.straighten(img, box(40, 70, 320, 60))
    assert crop is not None and crop.shape[1] > crop.shape[0]
    assert crop.mean() < 200


def test_clean_transcript_and_math():
    t = "# ចំណងជើង\n**ក** ខ\n<table><tr><th>ឆ្នាំ</th><th>សិស្ស</th></tr><tr><td>2020</td><td>383</td></tr></table>\nឈ្មោះ៖ ________"
    assert prepare_pages.clean_transcript(t) == "ចំណងជើង\nក ខ\nឆ្នាំ សិស្ស\n2020 383\nឈ្មោះ៖ ________"
    assert prepare_pages.has_math(r"ផ្ទៃ \( a^2 \)") and not prepare_pages.has_math("ក ខ")


def test_text_only_scoring():
    gt = {"key": "e", "set": "khmeredudoc_dev", "text_only": True, "text": "កខគ ឃង\nចឆជ", "lines": []}
    pred = {"key": "e", "lines": [{"text": "កខគ", "order": 0}, {"text": "ឃង ចឆជ", "order": 1}]}
    s = pages.summarize([pages.score_page(gt, pred)])
    assert s["page_cer_ordered"] == 0.0 and s["precision"] is None and s["line_cer"] is None
    swapped = {"key": "e", "lines": [{"text": "កខគ", "order": 1}, {"text": "ឃង ចឆជ", "order": 0}]}
    assert pages.summarize([pages.score_page(gt, swapped)])["page_cer_ordered"] > 0.5
    assert pages.summarize([pages.score_page(gt, None)])["page_cer_ordered"] == 1.0


def test_khmeredudoc_sets(tmp_path, monkeypatch):
    import io

    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (30, 40), 255).save(buf, format="JPEG")
    img = {"bytes": buf.getvalue(), "path": "x.jpg"}
    files = {}
    def rows(n, books):
        return [{"image": img, "text": f"ទំព័រ {i} ការអប់រំបណ្តុះបណ្តាលសិស្ស", "book_id": books[i % len(books)],
                 "page": i, "label_source": "gemini", "content_type": None} for i in range(n)]
    val = rows(6, ["b1", "b1", "b2", "b3"])
    val[3]["text"] = r"ផ្ទៃ \( a^2 \) ក្រឡាផ្ទៃនៃការេ ការអប់រំ"    # maths: left out of dev
    for name, data in {"data/validation-00000-of-00004.parquet": val,
                       "data/test_setA-00000-of-00001.parquet": rows(2, ["a"]),
                       "data/test_setB-00000-of-00001.parquet": rows(3, [""])}.items():
        path = tmp_path / name.replace("/", "_")
        pq.write_table(pa.Table.from_pylist(data), path)
        files[name] = str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, fname, **k: files[fname])
    real = prepare_pages.mismatch_keys()
    assert "edudoc-dev-00068" in real and all(k.startswith("edudoc-dev-") for k in real)
    monkeypatch.setattr(prepare_pages, "mismatch_keys", lambda: {"edudoc-dev-00000", "edudoc-dev-00002"})
    sets = prepare_pages.khmeredudoc(dev_pages=10, out_root=tmp_path / "out")
    dev = sets["khmeredudoc_dev"]
    assert len(dev) == 2 and len({p["book_id"] for p in dev}) == 2 and not any(p["math"] for p in dev)
    assert len(sets["khmeredudoc_test_a"]) == 2 and len(sets["khmeredudoc_test_b"]) == 3
    p = dev[0]
    assert p["text_only"] and p["lines"] == [] and (prepare_pages.ROOT / p["image"]).is_file()
    assert p["key"].startswith("edudoc-dev-") and p["width"] == 30
    assert {q["key"]: q["mismatch"] for q in dev} == {q["key"]: q["key"] in {"edudoc-dev-00000", "edudoc-dev-00002"} for q in dev}
    assert "mismatch" not in sets["khmeredudoc_test_a"][0]


def _shape(x0, y0, x1, y1, text, order):
    return {"points": np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), "text": text, "order": order}


def test_merge_words_into_lines_with_article_spaces():
    # two rows of word boxes in a two-column page, plus one word in the right column on row 1
    words = [_shape(10, 10, 60, 40, "អ្នក\u200bស្រី", 0), _shape(70, 12, 110, 40, "ឡេង", 1), _shape(118, 10, 170, 40, "ដាវី", 2),
             _shape(240, 10, 290, 40, "ក្រចេះ", 3),                                   # across the gutter: own line
             _shape(10, 60, 80, 90, "អនុ", 4), _shape(85, 60, 160, 90, "ប្រធាន", 5)]
    body = "អ្នកស្រី ឡេង ដាវី ក្រចេះ\nអនុប្រធាន"
    assert prepare_pages.word_boxes(words)
    lines, merged = prepare_pages.merge_words(words, body, width=300, columns=2)
    assert [x["text"] for x in lines] == ["អ្នកស្រី ឡេង ដាវី", "ក្រចេះ", "អនុប្រធាន"]
    assert merged == 5 and [x["order"] for x in lines] == [0, 1, 2]
    poly = np.float32(lines[0]["polygon"])
    assert poly.shape == (4, 2) and poly[:, 0].min() <= 10.5 and poly[:, 0].max() >= 169.5
    assert poly[0].sum() == min(poly.sum(1))                                        # starts top-left
    # not in the article: the words are joined without spaces
    lines, _ = prepare_pages.merge_words(words[4:], "", width=300, columns=1)
    assert lines[0]["text"] == "អនុប្រធាន"


def test_line_boxes_are_not_merged():
    lines = [_shape(10, 10, 300, 40, "បន្ទាត់ទីមួយ", 0), _shape(320, 10, 600, 40, "បន្ទាត់ទីពីរ", 1)]
    assert not prepare_pages.word_boxes(lines)
    out, merged = prepare_pages.merge_words(lines, "", width=620, columns=2)
    assert merged == 0 and len(out) == 2


def test_newspaper_and_khmerst_pages(tmp_path):
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGBA", (400, 200), (255, 255, 255, 255)).save(buf, format="PNG")
    lm = {"imageWidth": 200, "imageHeight": 100, "shapes": [
        {"points": [[5, 5], [100, 5], [100, 20], [5, 20]], "attributes": {"reading_order": 2, "text_content": "ខ"}},
        {"points": [[5, 30], [100, 30], [100, 45], [5, 45]], "attributes": {"reading_order": 1, "text_content": "ក"}}]}
    row = {"config_id": "config_1_book_noto_light_slight_tilt_col2", "image": {"bytes": buf.getvalue()},
           "labelme_annotations": json.dumps(lm), "column_count": 2, "style": "book", "article_body": "ក ខ"}
    p = prepare_pages.newspaper_page(row, 7, tmp_path)
    assert p["key"] == "newspaper-0007" and p["set"] == "newspaper_dev" and not p["ordered"]
    assert p["effect"] == "slight_tilt" and p["columns"] == 2 and (prepare_pages.ROOT / p["image"]).is_file()
    assert [x["text"] for x in p["lines"]] == ["ក", "ខ"]                              # by reading_order
    assert p["lines"][0]["polygon"][0] == [10.0, 60.0]                                 # scaled to the image
    assert prepare_pages.stable_val("config_9:3", 1000) and not prepare_pages.stable_val("config_9:3", 0)
    buf = io.BytesIO()
    Image.new("L", (50, 40), 128).save(buf, format="JPEG")
    st = {"image": {"bytes": buf.getvalue()},
          "annotations": {"polygons": [[1, 1, 30, 1, 30, 10, 1, 10], [2, 20, 20, 20, 20, 30, 2, 30]], "texts": ["ហាង", "###"]}}
    q = prepare_pages.khmerst_page(st, "00042", tmp_path)
    assert q["key"] == "khmerst-00042" and q["partial"] and not q["ordered"] and q["modality"] == "scene"
    assert [x["ignore"] for x in q["lines"]] == [False, True] and q["lines"][0]["polygon"][0] == [1.0, 1.0]
    s = pages.score_page(q, {"lines": [{"polygon": q["lines"][0]["polygon"], "text": "ហាង", "order": 0}]})
    assert s["tp"] == 1 and s["matched_edits"] == 0
