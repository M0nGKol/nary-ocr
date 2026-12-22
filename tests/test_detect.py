import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from nary.detect import geometry, postprocess
from nary.detect.dataset import DetectDataset, collate_train, resize_pad
from nary.detect.data import Page
from nary.detect.model import ExportWrapper, LineDetector
from nary.detect.targets import make_targets
from nary.detect.train import db_loss

ROOT = Path(__file__).resolve().parents[1]


def rect(x, y, w, h):
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def test_shrink_and_grow_are_inverse():
    r = rect(10, 10, 300, 30)
    core = geometry.shrink(r)
    assert np.allclose(core, rect(19, 19, 282, 12), atol=1e-4)
    back = geometry.order_quad(geometry.grow_rect(cv2.minAreaRect(core)))
    assert np.allclose(back, r, atol=1e-3)


def test_offset_collapses_and_keeps_winding():
    r = rect(0, 0, 100, 10)
    assert geometry.offset(r, -6) is None
    assert np.allclose(geometry.offset(r[::-1], 2)[::-1], rect(-2, -2, 104, 14), atol=1e-4)


def test_targets():
    t = make_targets(100, 200, [rect(20, 20, 150, 20), rect(20, 70, 50, 2)])
    assert t["prob"][30, 100] == 1 and t["prob"][21, 100] == 0 and t["prob"][5, 5] == 0
    assert t["prob_mask"][71, 40] == 0 and t["prob_mask"][30, 100] == 1   # too thin: ignored
    assert abs(t["thresh"][20, 100] - 0.7) < 0.05 and t["thresh"][5, 5] == 0.3
    assert t["thresh_mask"][17, 100] == 1 and t["thresh_mask"][5, 5] == 0


def test_box_edge_trim():
    prob = np.zeros((100, 200), np.float32)
    cv2.fillPoly(prob, [geometry.shrink(rect(40, 30, 120, 30)).round().astype(np.int32)], 0.9)
    loose = postprocess.boxes(prob, edge=0)[0][0]
    tight = postprocess.boxes(prob, edge=2.0)[0][0]
    assert np.allclose(tight[0] - loose[0], [2, 2], atol=0.01) and np.allclose(loose[2] - tight[2], [2, 2], atol=0.01)


def test_second_pass_for_small_print(monkeypatch):
    from nary.detect import infer
    det = infer.Detector.__new__(infer.Detector)
    det.long_side, det.second_pass, det.post = 1024, True, dict(infer.POST)
    page = np.full((1500, 3000), 255, np.uint8)
    for y in range(200, 1300, 30):          # dense small print (words) on the right half
        for x in range(1600, 2900, 40):
            page[y:y + 8, x:x + 28] = 0
    calls = []
    def detect(gray, long_side=None):
        calls.append(long_side)
        if long_side:                        # the larger pass finds the small lines
            return [(rect(1600, y - 2, 1300, 12), 0.9) for y in range(200, 1300, 30)]
        return [(rect(100, 100, 1200, 60), 0.9)]   # the first pass finds only a heading
    monkeypatch.setattr(det, "detect", detect)
    found = det(page)
    assert calls == [None, 2048] and det.last_passes == 2 and len(found) == 1 + len(range(200, 1300, 30))
    assert infer.missed_ink(page, [q for q, _ in found]) < 0.05
    calls.clear()
    assert len(det(page[:800, :1000])) == 1 and calls == [None]   # small page: never a second pass


def test_boxes_from_probability_map():
    prob = np.zeros((200, 400), np.float32)
    for r in (rect(40, 30, 300, 30), rect(40, 100, 200, 20)):
        core = geometry.shrink(r).round().astype(np.int32)
        cv2.fillPoly(prob, [core], 0.9)
    found = postprocess.boxes(prob, edge=0)
    assert len(found) == 2
    got = sorted(found, key=lambda f: f[0][0, 1])
    assert np.abs(got[0][0] - rect(40, 30, 300, 30)).max() < 2.5
    assert got[0][1] > 0.85


def test_reading_order_columns_and_titles():
    title = rect(0, 0, 460, 20)
    left = [rect(0, 40 + 30 * i, 200, 20) for i in range(3)]
    right = [rect(260, 40 + 30 * i, 200, 20) for i in range(3)]
    polys = [right[1], left[2], title, right[0], left[0], right[2], left[1]]
    order = postprocess.reading_order(polys)
    names = ["r1", "l2", "t", "r0", "l0", "r2", "l1"]
    assert [names[i] for i in order] == ["t", "l0", "l1", "l2", "r0", "r1", "r2"]


def test_reading_order_tables_and_label_value_rows():
    cells = {(r, c): rect(20 + 120 * c, 40 + 30 * r, 40, 20) for r in range(3) for c in range(3)}
    keys = list(cells)[::-1]
    order = postprocess.reading_order([cells[k] for k in keys])
    assert [keys[i] for i in order] == sorted(cells)          # row by row, cells left to right
    form = [rect(0, 0, 120, 20), rect(300, 0, 110, 20), rect(0, 30, 160, 20), rect(0, 60, 600, 20)]
    assert postprocess.reading_order(form) == [0, 1, 2, 3]    # "ភេទ៖ ប្រុស   សញ្ជាតិ៖ ខ្មែរ" on one row


def test_reading_order_right_margin_block_and_skew():
    # left header block of two lines, a date against the right margin: left block, then the date
    head = [rect(0, 0, 150, 20), rect(0, 30, 120, 20), rect(500, 2, 200, 20), rect(0, 90, 700, 20)]
    assert postprocess.reading_order(head) == [0, 1, 2, 3]
    # the same two-column page turned by 3 degrees still reads column by column
    t = np.radians(3)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    left = [rect(0, 40 + 30 * i, 200, 20) @ R.T for i in range(4)]
    right = [rect(260, 40 + 30 * i, 200, 20) @ R.T for i in range(4)]
    assert postprocess.reading_order(right + left) == [4, 5, 6, 7, 0, 1, 2, 3]



def test_reading_order_headers_with_blocks_side_by_side():
    # official letter: ministry and number | lunar date and date (right-aligned, wider): left block
    # first; receipt rows of the same shape (amounts narrower than items) stay row by row
    letter = [rect(0, 0, 90, 25), rect(0, 32, 160, 20), rect(330, 0, 330, 24), rect(415, 26, 245, 30)]
    assert postprocess.reading_order(letter[::-1]) == [3, 2, 1, 0]
    receipt = [rect(0, 0, 200, 25), rect(0, 32, 220, 25), rect(560, 0, 100, 25), rect(540, 32, 120, 25)]
    assert postprocess.reading_order(receipt) == [0, 2, 1, 3]
    # exam header: school, subject | duration, score; the student's name below: name after the score
    exam = [rect(0, 0, 260, 40), rect(0, 42, 190, 39), rect(810, 41, 170, 24), rect(896, 81, 86, 33),
            rect(3, 128, 413, 32), rect(0, 190, 980, 40)]
    assert postprocess.reading_order(exam) == [0, 1, 2, 3, 4, 5]
    # closing block: places to receive (3 lines) | one signature line: the list stays together
    close = [rect(0, 0, 84, 25), rect(1, 32, 87, 20), rect(0, 55, 129, 25), rect(551, 26, 114, 26)]
    assert postprocess.reading_order(close) == [0, 1, 2, 3]

def test_model_loss_and_export(tmp_path):
    m = LineDetector("tiny")
    x = torch.rand(2, 1, 128, 96) * 255
    out = m(x / 127.5 - 1)
    assert out["prob_logits"].shape == (2, 1, 128, 96) and out["thresh"].shape == (2, 1, 128, 96)
    t = [make_targets(128, 96, [rect(10, 10, 70, 16)]) for _ in range(2)]
    batch = {k: torch.from_numpy(np.stack([d[k] for d in t]))[:, None] for k in t[0]}
    loss = db_loss(out, batch)
    loss["loss"].backward()
    assert torch.isfinite(loss["loss"])
    net = ExportWrapper(m.eval()).eval()
    torch.onnx.export(net, (x[:1],), str(tmp_path / "d.onnx"), input_names=["image"], output_names=["prob"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "prob": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    y = torch.rand(1, 1, 160, 224) * 255
    got = ort.InferenceSession(str(tmp_path / "d.onnx")).run(None, {"image": y.numpy()})[0]
    with torch.inference_mode():
        assert np.abs(net.eval()(y).numpy() - got).max() < 1e-4


def test_dataset_items(tmp_path):
    img = np.full((400, 300), 230, np.uint8)
    cv2.rectangle(img, (30, 50), (270, 70), 20, -1)
    cv2.imwrite(str(tmp_path / "p.png"), img)
    page = Page("s/p", tmp_path / "p.png", 300, 400, [rect(25, 45, 250, 30)], "s")
    ds = DetectDataset([page] * 4, True, crop=256, long_side=(300, 500))
    b = collate_train([ds[i] for i in range(4)])
    assert b["image"].shape == (4, 1, 256, 256) and b["prob"].shape == (4, 1, 256, 256)
    assert b["image"].dtype == torch.uint8
    v = DetectDataset([page], False, val_long_side=256)[0]
    assert v["image"].shape == (1, 256, 256) and abs(v["scale"] - 256 / 400) < 1e-6
    out, s = resize_pad(img, 200, square=False)
    assert out.shape == (224, 160) and abs(s - 0.5) < 1e-9


def test_train_smoke(tmp_path):
    (tmp_path / "pages" / "images").mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    for i in range(6):
        img = np.full((320, 240), 235, np.uint8)
        lines = []
        for k in range(5):
            y = 30 + 50 * k
            img[y:y + 18, 20:200] = rng.integers(0, 90, (18, 180))
            lines.append({"polygon": rect(18, y - 2, 184, 22).tolist()})
        cv2.imwrite(str(tmp_path / "pages" / "images" / f"{i}.png"), img)
        rows.append({"key": str(i), "image": f"images/{i}.png", "width": 240, "height": 320,
                     "split": "val" if i == 0 else "train", "lines": lines})
    (tmp_path / "pages" / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cmd = [sys.executable, "-m", "nary.detect.train", "trainer=cpu", "model.size=tiny",
           f"data.sources=[{{name: t, path: {tmp_path / 'pages'}, weight: 1}}]", "data.workers=0",
           "data.batch_size=2", "data.crop=128", "data.long_side=[200,300]", "data.val_long_side=256",
           "schedule.max_steps=4", "eval.every_n_steps=4", f"checkpoint.dir={tmp_path / 'ck'}",
           f"log_dir={tmp_path / 'logs'}", f"hydra.run.dir={tmp_path / 'hydra'}", "print_every_n_steps=2"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "[val at step 4]" in r.stdout
    assert (tmp_path / "ck" / "detect_small" / "last.ckpt").exists()
    from nary.detect.infer import Detector, export
    path = export(str(tmp_path / "ck" / "detect_small" / "last.ckpt"), tmp_path / "onnx")
    det = Detector(str(path), long_side=256)
    assert isinstance(det(np.full((320, 240), 235, np.uint8)), list)


def test_line_split_by_the_second_pass_is_kept_whole():
    from nary.detect.infer import merge_passes
    whole = np.float32([[100, 100], [900, 100], [900, 140], [100, 140]])
    left = np.float32([[105, 101], [450, 101], [450, 139], [105, 139]])
    right = np.float32([[430, 101], [895, 101], [895, 139], [430, 139]])
    small = np.float32([[300, 300], [500, 300], [500, 320], [300, 320]])
    out = merge_passes([(left, .9), (right, .9), (small, .9)], [(whole, .8)])
    assert len(out) == 2 and any(np.array_equal(q, whole) for q, _ in out)      # whole kept, halves gone
    inner = np.float32([[110, 102], [880, 102], [880, 138], [110, 138]])          # one bigger second-pass box
    out = merge_passes([(inner, .9)], [(whole, .8)])
    assert len(out) == 1 and np.array_equal(out[0][0], inner)                   # old rule: first-pass box dropped


def test_targets_partial_page_and_ignore_boxes():
    from nary.detect.targets import make_targets
    line = np.float32([[100, 100], [400, 100], [400, 140], [100, 140]])
    far = np.float32([[100, 400], [400, 400], [400, 440], [100, 440]])      # unboxed text elsewhere
    t = make_targets(600, 600, [line])
    assert t["prob_mask"][420, 250] == 1                                    # full page: taught as background
    t = make_targets(600, 600, [line], partial=True)
    assert t["prob_mask"][420, 250] == 0 and t["prob"][120, 250] == 1     # partial: not looked at
    assert t["prob_mask"][120, 250] == 1 and t["prob_mask"][145, 250] == 1  # near the line: still learned
    t = make_targets(600, 600, [line], ignore=[far])
    assert t["prob_mask"][420, 250] == 0 and t["thresh_mask"][420, 250] == 0


def test_partial_rows_load_with_ignore(tmp_path):
    import json
    from nary.detect.data import load_folder
    row = {"key": "p1", "image": "images/p1.jpg", "width": 100, "height": 100, "partial": True, "split": "train",
           "lines": [{"polygon": [[1, 1], [50, 1], [50, 10], [1, 10]], "text": "ក"},
                     {"polygon": [[1, 20], [50, 20], [50, 30], [1, 30]], "text": "###", "ignore": True}]}
    (tmp_path / "labels.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (page,) = load_folder(tmp_path)
    assert page.partial and len(page.polygons) == 1 and len(page.ignore) == 1


def test_rot90_turns_photo_crops():
    import random
    from nary.detect.dataset import train_matrix
    poly = [np.float32([[100, 200], [500, 200], [500, 240], [100, 240]])]
    turned = 0
    for seed in range(40):
        M = train_matrix(800, 600, poly, 640, (800, 800), random.Random(seed), rot90=1.0)
        q = cv2.perspectiveTransform(poly[0].reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
        turned += np.ptp(q[:, 1]) > np.ptp(q[:, 0])        # the wide line is now tall
    assert turned == 40
    M = train_matrix(800, 600, poly, 640, (800, 800), random.Random(0), rot90=0.0)
    q = cv2.perspectiveTransform(poly[0].reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
    assert np.ptp(q[:, 0]) > np.ptp(q[:, 1])


def test_pseudo_boxes_only_away_from_labels():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("pseudo_detect", Path(__file__).parents[1] / "scripts" / "pseudo_detect.py")
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    gray = np.full((400, 600), 255, np.uint8)
    labelled = [[[50, 50], [300, 50], [300, 90], [50, 90]]]
    found = [(np.float32([[60, 52], [290, 52], [290, 88], [60, 88]]), 0.95),     # on the label
             (np.float32([[50, 200], [400, 200], [400, 240], [50, 240]]), 0.9),  # away: added
             (np.float32([[50, 300], [400, 300], [400, 340], [50, 340]]), 0.5)]  # not confident
    out = ps.new_lines(gray, labelled, found)
    assert len(out) == 1 and out[0]["pseudo"] and not out[0]["ignore"] and out[0]["polygon"][0] == [50.0, 200.0]
