import random

import numpy as np

from nary.detect.augment import bend, leaders


def page():
    img = np.full((400, 600), 230, np.uint8)
    polys = []
    for r in range(5):
        for x0, x1 in ((40, 200), (330, 360), (400, 470), (500, 570)):
            y = 60 + 60 * r
            img[y:y + 24, x0:x1] = 40
            polys.append(np.float32([[x0, y], [x1, y], [x1, y + 24], [x0, y + 24]]))
    return img, polys


def test_leaders_draw_outside_the_texts_only():
    img, polys = page()
    out = leaders(img, polys, random.Random(3), share=1.0)
    assert out.shape == img.shape and (out != img).any()
    for p in polys:                                           # the middle of every text is untouched
        x0, y0, x1, y1 = int(p[0, 0]), int(p[0, 1]), int(p[2, 0]), int(p[2, 1])
        assert (out[y0 + 4:y1 - 6, x0 + 2:x1 - 2] == img[y0 + 4:y1 - 6, x0 + 2:x1 - 2]).all()


def test_leaders_need_rows_of_cells():
    img = np.full((100, 300), 230, np.uint8)
    one = [np.float32([[20, 20], [280, 20], [280, 44], [20, 44]])]
    assert leaders(img, one, random.Random(1)) is img


def test_bend_moves_the_boxes_with_the_ink():
    img, polys = page()
    out, moved = bend(img, polys, random.Random(5), most=0.05)
    assert len(moved) == len(polys) and max(np.abs(m - p).max() for m, p in zip(moved, polys)) > 2
    for m in moved:                                           # the ink is still inside its box
        c = m.mean(0)
        assert out[int(round(c[1])), int(round(c[0]))] < 120


def test_dataset_takes_both(tmp_path):
    import cv2
    import pytest
    pytest.importorskip("torch")
    from nary.detect.data import Page
    from nary.detect.dataset import DetectDataset, collate_train
    img, polys = page()
    cv2.imwrite(str(tmp_path / "p.png"), img)
    p = Page("s/p", tmp_path / "p.png", 600, 400, polys, "s")
    ds = DetectDataset([p] * 4, True, crop=256, long_side=(300, 500), leaders=1.0, bend=1.0)
    b = collate_train([ds[i] for i in range(4)])
    assert b["image"].shape == (4, 1, 256, 256) and float(b["prob"].max()) > 0      # the texts are still labelled
