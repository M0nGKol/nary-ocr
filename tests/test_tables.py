"""nary.tables: text lines and drawn lines -> table cells."""
import cv2
import numpy as np
import pytest

from nary.tables import cells, cuts, missed, short


def line(i, x0, y0, x1, y1, text):
    return {"id": i, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": text, "order": i}


def grid_page(turn: float = 0.0):
    """Three columns; the second row's first cell holds two lines, the last row's label spans two columns."""
    img = np.full((460, 700), 245, np.uint8)
    ys, xs = [40, 100, 200, 260], [40, 240, 440, 660]
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), 30, 2)
    for k, x in enumerate(xs):
        cv2.line(img, (x, ys[0]), (x, ys[2] if k == 1 else ys[-1]), 30, 2)
    lines = [line(0, 60, 58, 130, 82, "Item"), line(1, 260, 58, 320, 82, "Qty"), line(2, 460, 58, 560, 82, "Amount"),
             line(3, 60, 112, 200, 136, "Iced tea"), line(4, 60, 160, 180, 184, "less ice"),
             line(5, 260, 138, 280, 162, "2"), line(6, 580, 138, 640, 162, "$3.00"),
             line(7, 300, 218, 420, 242, "Total"), line(8, 580, 218, 640, 242, "$3.00")]
    for x in lines:
        (a, b), _, (c, d), _ = x["polygon"]
        cv2.rectangle(img, (a + 3, b + 5), (c - 3, d - 5), 60, -1)
    box = [30, 30, 670, 270]
    if turn:
        M = cv2.getRotationMatrix2D((350, 230), turn, 1)
        img = cv2.warpAffine(img, M, (700, 460), borderValue=245)
        for x in lines:
            x["polygon"] = (np.array(x["polygon"]) @ M[:, :2].T + M[:, 2]).tolist()
    return img, lines, box


@pytest.mark.parametrize("turn", [0, 2.5, -2.5])
def test_drawn_grid_with_a_merged_cell_and_wrapped_text(turn):
    img, lines, box = grid_page(turn)
    got = {(c["row"], c["col"], c["rowspan"], c["colspan"]): c["lines"] for c in cells(lines, box, img)}
    assert got == {(0, 0, 1, 1): [0], (0, 1, 1, 1): [1], (0, 2, 1, 1): [2],
                   (1, 0, 1, 1): [3, 4], (1, 1, 1, 1): [5], (1, 2, 1, 1): [6],
                   (2, 0, 1, 2): [7], (2, 2, 1, 1): [8]}


def test_columns_from_gaps_and_an_inset_line_joins_its_item():
    lines = [line(0, 10, 0, 60, 20, "Item"), line(1, 200, 0, 240, 20, "Qty"), line(2, 300, 0, 360, 20, "Price"),
             line(3, 10, 40, 120, 60, "Noodles"), line(4, 215, 40, 225, 60, "1"), line(5, 310, 40, 360, 60, "$2"),
             line(6, 30, 70, 120, 90, "Size: XL"),
             line(7, 10, 100, 120, 120, "Coffee"), line(8, 215, 100, 225, 120, "3"), line(9, 310, 100, 360, 120, "$4"),
             line(10, 10, 130, 90, 150, "Total"), line(11, 310, 130, 360, 150, "$6")]
    got = [(c["row"], c["col"], c["colspan"], c["lines"]) for c in cells(lines)]
    assert (1, 0, 1, [3, 6]) in got and (2, 1, 1, [8]) in got and (3, 0, 2, [10]) in got and (3, 2, 1, [11]) in got


def test_heading_over_several_columns():
    lines = [line(0, 10, 15, 40, 35, "No"), line(1, 100, 15, 160, 35, "Name"), line(2, 260, 0, 380, 20, "Scores"),
             line(3, 220, 32, 280, 52, "Khmer"), line(4, 340, 32, 420, 52, "English")]
    for r in range(3):
        y = 70 + 30 * r
        lines += [line(5 + 4 * r, 10, y, 25, y + 20, str(r + 1)), line(6 + 4 * r, 100, y, 170, y + 20, "Dara"),
                  line(7 + 4 * r, 230, y, 260, y + 20, "90"), line(8 + 4 * r, 360, y, 390, y + 20, "80")]
    got = {tuple(c["lines"]): (c["row"], c["col"], c["rowspan"], c["colspan"]) for c in cells(lines)}
    assert got[(0,)] == (0, 0, 2, 1) and got[(2,)] == (0, 2, 1, 2) and got[(4,)] == (1, 3, 1, 1) and got[(5,)] == (2, 0, 1, 1)


def test_cuts_a_text_box_that_runs_over_a_drawn_line():
    img, lines, box = grid_page()
    whole = line(9, 60, 118, 300, 142, "Iced tea 2")
    got = cuts([x for x in lines if x["id"] not in (3, 5)] + [whole], box, img)
    assert list(got) == [9] and len(got[9]) == 2
    (a, b), (c, d) = got[9]
    assert a < 0.02 and 0.68 < b < 0.76 and 0.74 < c < 0.82 and d > 0.98


def test_no_text_no_cells():
    assert cells([]) == [] and cells([line(0, 0, 0, 10, 10, "  ")]) == []
    assert [c["lines"] for c in cells([line(0, 0, 0, 10, 10, "x")])] == [[0]]


def test_place_of_the_text_in_its_cell():
    img, lines, box = grid_page()
    got = {tuple(c["lines"]): c for c in cells(lines, box, img)}
    assert "align" not in got[(3, 4)] and "breaks" not in got[(3, 4)] and got[(6,)]["align"] == got[(7,)]["align"] == got[(8,)]["align"] == "right"
    lines[5] = line(5, 330, 138, 350, 162, "2")            # Qty in the middle of its column
    lines[3] = line(3, 60, 112, 120, 136, "Cola")          # short, and the next word had room beside it
    lines[4] = line(4, 60, 160, 100, 184, "ice")
    got = {tuple(c["lines"]): c for c in cells(lines, box, img)}
    assert got[(5,)]["align"] == "center" and got[(3, 4)]["breaks"] == [3] and "valign" not in got[(5,)]
    up = [x if x["id"] != 5 else line(5, 330, 104, 350, 128, "2") for x in lines]
    assert {tuple(c["lines"]): c for c in cells(up, box, img)}[(5,)]["valign"] == "top"


def test_a_short_box_grows_and_a_missed_cell_is_found():
    img, lines, box = grid_page()
    lines[8] = line(8, 580, 218, 615, 242, "$3.0")        # the text goes on to 640
    got = short(lines, box, img)
    assert list(got) == [8] and got[8][0][0] == 0 and 1.5 < got[8][0][1] < 1.85
    assert missed(lines, box, img) == []
    left = missed([x for x in lines if x["id"] != 5], box, img)       # "2" was never detected
    assert len(left) == 1 and 255 < left[0][:, 0].min() < 266 and 274 < left[0][:, 0].max() < 286


def test_a_table_box_moves_to_the_drawn_grid():
    from nary.tables import snap
    img = np.full((800, 900), 255, np.uint8)
    for y in range(100, 701, 100):
        cv2.line(img, (100, y), (800, y), 0, 2)
    for x in range(100, 801, 175):
        cv2.line(img, (x, 100), (x, 700), 0, 2)
    regs = [{"label": "table", "score": 0.9, "box": [150, 190, 790, 760]}, {"label": "heading", "score": 0.5, "box": [120, 120, 260, 180]},
            {"label": "stamp", "score": 0.9, "box": [600, 500, 780, 680]}, {"label": "title", "score": 0.9, "box": [200, 20, 600, 60]}]
    out = snap(regs, img)
    table = next(r for r in out if r["label"] == "table")
    assert max(abs(a - b) for a, b in zip(table["box"], [100, 100, 800, 700])) <= 6
    assert sorted(r["label"] for r in out) == ["stamp", "table", "title"]       # the heading was a cell
    assert snap(regs, np.full((800, 900), 255, np.uint8)) == regs                 # no grid: nothing moves
