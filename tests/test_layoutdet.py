import json

import cv2
import numpy as np
import pytest
import torch

from nary.layout import LABELS, rect
from nary.layoutdet.dataset import LABEL_ID, LayoutDataset, collate, load_pages, weighted_sampler
from nary.layoutdet.metrics import LayoutScore, table
from nary.layoutdet.model import STRIDE, ExportWrapper, LayoutDetector
from nary.layoutdet.targets import box_iou, decode, make_targets, page_boxes
from nary.layoutdet.train import focal_loss, layout_loss


def _boxes():
    return np.array([[40, 32, 360, 96], [40, 120, 600, 400], [420, 440, 520, 500]], np.float32), np.array([0, 2, 14])


def test_targets_decode_round_trip():
    boxes, ids = _boxes()
    t = make_targets(boxes, ids, 512, 640, len(LABELS))
    assert t["heat"].shape == (len(LABELS), 512 // STRIDE, 640 // STRIDE)
    assert t["mask"].sum() == 3 and t["heat"].max() == 1.0
    found = decode(t["heat"], t["size"], t["offset"], thresh=0.99)
    assert sorted(f[1] for f in found) == sorted(ids.tolist())
    for b, lab, _ in found:
        assert box_iou(b[None], boxes[ids == lab])[0, 0] > 0.97


def test_decode_scale_and_nms():
    boxes, ids = _boxes()
    t = make_targets(boxes * 0.5, ids, 256, 320, len(LABELS))
    found = decode(t["heat"], t["size"], t["offset"], thresh=0.99, scale=0.5)
    assert len(found) == 3 and all(box_iou(b[None], boxes[ids == lab])[0, 0] > 0.95 for b, lab, _ in found)
    # the same box twice on two labels: NMS keeps the better one only
    heat = np.zeros((len(LABELS), 20, 20), np.float32)
    heat[0, 10, 10], heat[2, 10, 10] = 0.9, 0.6
    size = np.full((2, 20, 20), np.log(8), np.float32)
    found = decode(heat, size, np.zeros((2, 20, 20), np.float32), thresh=0.3)
    assert [(f[1], round(f[2], 1)) for f in found] == [(0, 0.9)]


def test_page_boxes_skips_unknown_and_tiny():
    regs = [{"label": "paragraph", "polygon": rect(0, 0, 100, 50)}, {"label": "nope", "polygon": rect(0, 0, 9, 9)},
            {"label": "stamp", "polygon": rect(5, 5, 7, 30)}]
    b, i = page_boxes(regs, LABEL_ID, 0.5)
    assert b.tolist() == [[0, 0, 50, 25]] and i.tolist() == [LABEL_ID["paragraph"]]


def test_layout_score():
    boxes, ids = _boxes()
    sc = LayoutScore(LABELS)
    pred = [(boxes[0], 0, 0.9), (boxes[1] + 2, 2, 0.8), (boxes[1], 2, 0.4), (np.array([0, 0, 10, 10.]), 14, 0.5)]
    sc.add(pred, boxes, ids)
    s = sc.summary()
    assert s["title"]["ap50"] == 1.0 and s["paragraph"]["ap50"] == 1.0 and s["paragraph"]["extra"] == 1
    assert s["stamp"]["ap50"] == 0.0 and s["stamp"]["extra"] == 1
    assert abs(s["_all"]["map50"] - 2 / 3) < 1e-6 and s["_all"]["recall"] == 2 / 3
    assert "| **all** |" in table(s)


@pytest.mark.parametrize("size", ["tiny", "small"])
def test_model_shapes_and_export_wrapper(size):
    m = LayoutDetector(size).eval()
    with torch.inference_mode():
        out = m(torch.full((2, 1, 256, 192), 200.0))
        heat, sz, off = ExportWrapper(m)(torch.full((1, 1, 256, 192), 200.0))
    assert out["heat_logits"].shape == (2, len(LABELS), 64, 48) and out["size"].shape == (2, 2, 64, 48)
    assert heat.min() >= 0 and heat.max() <= 1 and off.min() >= 0 and off.max() <= 1 and sz.shape[1] == 2


def test_loss_finite_and_lower_for_right_heat():
    boxes, ids = _boxes()
    t = {k: torch.from_numpy(v)[None] for k, v in make_targets(boxes, ids, 512, 640, len(LABELS)).items()}
    pred = {"heat_logits": torch.full_like(t["heat"], -2.19), "size": torch.zeros_like(t["size"]),
            "offset": torch.full_like(t["offset"], 0.5)}
    parts = layout_loss(pred, t)
    assert all(torch.isfinite(v) for v in parts.values())
    # a perfect heat map scores a much lower focal loss than the starting one
    good = focal_loss(torch.logit(t["heat"].clamp(1e-4, 1 - 1e-4)), t["heat"])
    assert good < focal_loss(pred["heat_logits"], t["heat"]) / 10


def _write_pages(tmp_path, n=3):
    (tmp_path / "images").mkdir()
    with open(tmp_path / "layout.jsonl", "w") as f:
        for k in range(n):
            img = np.full((400 + 40 * k, 300), 230, np.uint8)
            cv2.rectangle(img, (30, 40), (270, 90), 20, -1)
            cv2.imwrite(str(tmp_path / f"images/p{k}.jpg"), img)
            f.write(json.dumps({"key": f"p{k}", "image": f"images/p{k}.jpg", "width": 300, "height": 400 + 40 * k,
                                "regions": [{"id": 0, "label": "title", "polygon": rect(30, 40, 270, 90)}],
                                "items": [{"label": "stamp", "polygon": rect(200, 300, 260, 360)}]}) + "\n")
    return tmp_path / "layout.jsonl"


def test_dataset_and_collate(tmp_path):
    pages = load_pages(_write_pages(tmp_path), "rendered")
    ds = LayoutDataset(pages, train=True, long_side=(256, 320))
    batch = collate([ds[0], ds[1], ds[2]])
    B, _, H, W = batch["image"].shape
    assert B == 3 and H % 32 == 0 and W % 32 == 0
    assert batch["heat"].shape == (3, len(LABELS), H // 4, W // 4) and batch["mask"].sum() == 6
    assert [len(b) for b in batch["boxes"]] == [2, 2, 2]
    val = LayoutDataset(pages, train=False, val_long_side=320)[1]
    assert "heat" not in val and max(val["image"].shape) <= 320 + 31


def test_weighted_sampler_shares():
    pages = [{"source": "a"}] * 10 + [{"source": "b"}] * 90
    idx = list(weighted_sampler(pages, {"a": 0.5, "b": 0.5}, 4000, seed=0))
    share_a = np.mean([pages[i]["source"] == "a" for i in idx])
    assert 0.45 < share_a < 0.55


def test_rendered_conversion(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("layout_data", Path(__file__).parents[1] / "scripts/layout_data.py")
    ld = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ld)
    src = tmp_path / "render"
    (src / "images").mkdir(parents=True)
    cv2.imwrite(str(src / "images/page_00000.png"), np.full((2000, 1400), 240, np.uint8))
    row = {"key": "page_00000", "image": "images/page_00000.png", "layout": "official", "width": 1400, "height": 2000,
           "lines": [{"polygon": rect(100, 100, 900, 160), "text": "ក", "role": "title"}],
           "regions": [{"id": 0, "label": "title", "order": 0, "polygon": rect(100, 100, 900, 160), "lines": [0]},
                       {"id": 1, "label": "weird", "order": 1, "polygon": rect(0, 0, 10, 10)}],
           "items": [{"label": "stamp", "polygon": rect(1000, 1600, 1300, 1900)}]}
    (src / "labels.jsonl").write_text(json.dumps(row) + "\n")
    rep = ld.rendered(src, tmp_path / "out" / "train", long_side=1000)
    assert rep["pages"] == 1 and rep["regions"] == {"title": 1, "stamp": 1} and rep["skipped"] == {"label weird": 1}
    page = next(iter(load_pages(tmp_path / "out/train/layout.jsonl", "rendered")))
    assert page["height"] == 1000 and page["regions"][0]["polygon"][0] == [50.0, 50.0]
    assert cv2.imread(page["image"], cv2.IMREAD_GRAYSCALE).shape == (1000, 700)
    ld.pack(tmp_path / "out", tmp_path / "tars")
    assert [p.name for p in (tmp_path / "tars").iterdir()] == ["train-000.tar"]


def test_fix_receipt_makes_one_table_and_no_formula():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("layout_data", Path(__file__).parents[1] / "scripts/layout_data.py")
    ld = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ld)
    texts = ["ហាង", "ទូរស័ព្ទ៖ 089", "Iced Latte", "x1 9,000៛", "បាយ", "x3 24,000៛", "សរុប", "33,000៛ ($8.05)",
             "អត្រាប្តូរប្រាក់ 1$ = 4,100៛", "សូមអរគុណ"]
    lines = [{"text": t} for t in texts]
    regs = [{"id": 0, "label": "header", "polygon": rect(0, 0, 100, 10), "lines": [0]},
            {"id": 1, "label": "paragraph", "polygon": rect(0, 10, 100, 20), "lines": [1]},
            {"id": 2, "label": "paragraph", "polygon": rect(0, 20, 100, 30), "lines": [2, 3]},
            {"id": 3, "label": "paragraph", "polygon": rect(0, 30, 100, 40), "lines": [4, 5]},
            {"id": 4, "label": "paragraph", "polygon": rect(0, 40, 100, 50), "lines": [6, 7]},
            {"id": 5, "label": "formula", "polygon": rect(0, 50, 100, 60), "lines": [8]},
            {"id": 6, "label": "paragraph", "polygon": rect(0, 60, 100, 70), "lines": [9]}]
    out, changes = ld.fix_receipt(regs, lines)
    assert [r["label"] for r in out] == ["header", "paragraph", "table", "paragraph", "paragraph"]
    table = out[2]
    assert table["lines"] == [2, 3, 4, 5, 6, 7] and table["rows"] == [[2, 3], [4, 5], [6, 7]]
    assert table["polygon"][0] == [0, 20] and table["polygon"][2] == [100, 50]
    assert changes == 4 and [r["id"] for r in out] == list(range(5))
    assert ld.fix_receipt(out, lines)[1] == 0          # a second run changes nothing


def test_labelme_import(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("layout_data", Path(__file__).parents[1] / "scripts/layout_data.py")
    ld = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ld)
    src = tmp_path / "dev"
    src.mkdir()
    cv2.imwrite(str(src / "receipt-001.jpg"), np.full((2000, 1000), 230, np.uint8))
    shapes = [{"label": "header", "points": [[100, 50], [900, 150]], "shape_type": "rectangle", "group_id": None},
              {"label": "form_key", "points": [[100, 200], [400, 250]], "shape_type": "rectangle", "group_id": 1},
              {"label": "form_value", "points": [[500, 200], [900, 250]], "shape_type": "rectangle", "group_id": 1},
              {"label": "table", "points": [[100, 300], [900, 900]], "shape_type": "rectangle", "group_id": None},
              {"label": "price", "points": [[0, 0], [10, 10]], "shape_type": "rectangle", "group_id": None}]
    (src / "receipt-001.json").write_text(json.dumps({"imagePath": "receipt-001.jpg", "shapes": shapes}))
    (src / "receipt-001.table1.csv").write_text("a,b\n1,2\n")
    rep = ld.labelme(src, tmp_path / "out" / "dev")
    assert rep["pages"] == 1 and rep["regions"] == {"header": 1, "form_key": 1, "form_value": 1, "table": 1}
    assert rep["problems"] == ["receipt-001.json: unknown label 'price'"]
    page = json.loads((tmp_path / "out/dev/layout.jsonl").read_text().splitlines()[0])
    assert page["height"] == 1024 and page["layout"] == "receipt"
    assert [r["order"] for r in page["regions"]] == [0, 1, 2, 3]
    assert page["fields"] == [{"group": 1, "form_key": 1, "form_value": 2}]
    assert page["regions"][3]["table_truth"]["format"] == "csv"


def _checker_page():
    """A white page with one black box: easy to find again after any warp."""
    img = np.full((1000, 700), 255, np.uint8)
    cv2.rectangle(img, (150, 300), (550, 500), 0, -1)
    return img, np.array([[150, 300, 550, 500]], np.float32), np.array([LABEL_ID["table"]])


def test_photo_boxes_follow_the_page(monkeypatch):
    import random

    from nary.layoutdet import photo as Ph
    monkeypatch.setattr(Ph, "background", lambda w, h, rng: np.full((h, w), 200, np.uint8))
    monkeypatch.setattr(Ph, "light", lambda img, rng, strength=1.0: img)
    monkeypatch.setattr(Ph, "camera", lambda img, rng: img)
    monkeypatch.setattr(Ph, "folds", lambda img, rng: img)
    monkeypatch.setattr(Ph, "fade", lambda img, rng: img)
    for seed in range(40):
        img, boxes, ids = _checker_page()
        out, b, i = (Ph.photo if seed % 4 else Ph.scan)(img, boxes, ids, 800, random.Random(seed))
        assert max(out.shape) == 800 and out.dtype == np.uint8
        n, _, st, _ = cv2.connectedComponentsWithStats((out < 45).astype(np.uint8))
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = st[k, :4]
        seen = np.array([[x, y, x + w, y + h]], np.float32)
        assert len(b) == 1 and i.tolist() == ids.tolist() and box_iou(b, seen)[0, 0] > 0.9, seed


def test_photo_drops_boxes_that_left_the_picture():
    from nary.layoutdet.photo import _move_boxes
    M = np.float32([[1, 0, -100], [0, 1, 0], [0, 0, 1]])
    b, i = _move_boxes(np.float32([[0, 0, 120, 50], [60, 0, 260, 50], [150, 10, 250, 60]]), np.array([0, 1, 2]), M, None, 300, 200, 100)
    assert i.tolist() == [1, 2] and b[0].tolist() == [0, 0, 160, 50]


def test_dataset_photo_share_and_no_repeats(tmp_path):
    pages = load_pages(_write_pages(tmp_path), "rendered")
    ds = LayoutDataset(pages, train=True, long_side=(256, 320), photo_share={"rendered": 1.0})
    a, b = ds[0], ds[0]
    assert a["image"].shape != b["image"].shape or (a["image"] != b["image"]).any()   # a new picture every time
    assert "heat" in a and a["scale"] == 1.0 and len(a["boxes"]) <= 2
    pages[0]["style"] = "photo"                                                       # already a photo: light changes only
    assert ds[0]["scale"] != 1.0
    val = LayoutDataset(pages, train=False, val_long_side=320, photo_share={"rendered": 1.0}, scan_share=1.0)
    assert (val[1]["image"] == val[1]["image"]).all() and val[1]["scale"] < 1.0       # validation is never changed


def test_twin_label_is_not_punished():
    boxes, pic, fig = np.float32([[100, 100, 300, 260]]), LABEL_ID["picture"], LABEL_ID["figure"]
    plain = make_targets(boxes, np.array([pic]), 512, 512, len(LABELS))
    twin = make_targets(boxes, np.array([pic]), 512, 512, len(LABELS), {pic: fig})
    assert plain["heat"][fig].max() == 0 and 0.99 < twin["heat"][fig].max() < 1
    assert (plain["heat"][pic] == twin["heat"][pic]).all() and twin["heat"].max() == 1 and (twin["heat"] == 1).sum() == 1
    # a detector that says "figure" there pays almost nothing with the twin, a lot without it
    logits = torch.full((1, len(LABELS), 128, 128), -6.0)
    logits[0, fig, 45, 50] = 6.0
    cost = [focal_loss(logits, torch.from_numpy(x["heat"])[None]).item() for x in (plain, twin)]
    assert cost[0] - cost[1] > 5


def test_skip_layouts():
    from omegaconf import OmegaConf

    from nary.layoutdet import train as TR
    old, TR.load_pages = TR.load_pages, lambda path, name: [{"layout": "form"}, {"layout": "letter2"}]
    try:
        cfg = OmegaConf.create({"data_root": "/", "data": {"max_pages": None, "val_pages_per_source": 9, "sources": [
            {"name": "a", "train": __file__, "val": __file__, "weight": 1, "skip_layouts": ["form"]},
            {"name": "b", "val": __file__, "weight": 0}]}})
        assert TR.build_pages(cfg, "train") == [{"layout": "letter2"}]
        assert len(TR.build_pages(cfg, "val")) == 4
    finally:
        TR.load_pages = old
