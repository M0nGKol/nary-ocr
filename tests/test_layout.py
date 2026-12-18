import io
import json

import numpy as np
from PIL import Image

from nary import layout as L


def test_doclaynet_mapping_covers_all_classes_and_known_labels():
    assert sorted(L.DOCLAYNET) == list(range(1, 12))
    assert all(lab in L.LABELS for _, lab in L.DOCLAYNET.values())


def test_convert_restores_page_shape(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("prep", Path(__file__).parents[1] / "scripts" / "prepare_layout.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    sq = np.full((1025, 1025, 3), 255, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(sq).save(buf, format="PNG")
    row = {"image": {"bytes": buf.getvalue()}, "bboxes": [[100, 200, 400, 50], [0, 0, 0.5, 3]], "category_id": [10, 9],
           "metadata": {"original_width": 600.0, "original_height": 800.0, "page_hash": "ab" * 20, "doc_category": "manuals"}}
    key, page, rec = prep.convert(row, "validation", 1024)
    assert page.shape == (1024, 768) and (rec["width"], rec["height"]) == (768, 1024)
    assert len(rec["regions"]) == 1 and rec["regions"][0]["label"] == "paragraph"      # the 0.5 px box is dropped
    x0, y0 = rec["regions"][0]["polygon"][0]
    assert abs(x0 - 100 * 768 / 1025) < 0.2 and abs(y0 - 200 * 1024 / 1025) < 0.2


def test_load_layout_resolves_relative_images(tmp_path):
    p = tmp_path / "layout.jsonl"
    p.write_text(json.dumps({"key": "a", "image": "images/a.jpg", "regions": []}) + "\n", encoding="utf-8")
    assert L.load_layout(p)["a"]["image"] == str(tmp_path / "images" / "a.jpg")
