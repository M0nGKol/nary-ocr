"""The rows and columns of a table without drawn lines must not change when the photo changes a little:
turned, on curled paper, with a box drawn too tall or too wide, or with two cells found as one box."""
import numpy as np

from nary import tables as T

ROWS = [("ABC", "1", "10,000", "0%", "10,000"), ("Water", "1", "1,500", "0%", "1,500"),
        ("Orange juice", "2", "3,500", "0%", "7,000"), ("Soup set", "1", "64,000", "0%", "64,000"),
        ("Rice", "3", "2,000", "0%", "6,000"), ("Tea", "2", "1,000", "0%", "2,000")]
X = [(40, None), (420, 440), (480, 570), (610, 650), (690, 780)]      # left and right of each column (names: by their length)


def table(pitch=48.0, high=30.0):
    quads, texts, where = [], [], []
    for r, row in enumerate(ROWS):
        for c, t in enumerate(row):
            x0, x1 = X[c]
            x1 = x1 or x0 + 14 * len(t)
            x0 = x0 if c == 0 else x1 - 12 * len(t)            # numbers stand against the right side of their column
            y = 100 + r * pitch
            quads.append(np.float32([[x0, y], [x1, y], [x1, y + high], [x0, y + high]]))
            texts.append(t)
            where.append((r, c))
    return quads, texts, where


def grid(quads, texts):
    lines = [{"id": i, "polygon": q.tolist(), "text": t} for i, (q, t) in enumerate(zip(quads, texts))]
    return {i: (c["row"], c["col"]) for c in T.cells(lines) for i in c["lines"]}


def same(quads, texts, where, skip=()):
    got = grid(quads, texts)
    return all(got.get(i) == w for i, w in enumerate(where) if i not in skip)


def test_plain():
    assert same(*table())


def test_turned_two_degrees():
    quads, texts, where = table()
    a = np.radians(2.0)
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    assert same([(q - 400) @ R.T + 400 for q in quads], texts, where)


def test_curled_paper():
    quads, texts, where = table()
    bent = [q + np.c_[np.zeros(4), 40 * ((q[:, 0] - 410) / 370) ** 2].astype(np.float32) for q in quads]
    assert same(bent, texts, where)                           # the row ends hang more than one text height


def test_boxes_drawn_too_tall_do_not_join_rows():
    quads, texts, where = table()
    for i in (1, 5, 8, 11, 16):                               # a dotted line or the next row's marks taken in
        quads[i][2:, 1] += 24
    assert same(quads, texts, where)


def test_one_box_over_two_cells_keeps_the_columns():
    quads, texts, where = table()
    a, b = where.index((2, 1)), where.index((2, 2))           # "2 3,500" found as one box
    quads[a] = np.float32([quads[a][0], quads[b][1], quads[b][2], quads[a][3]])
    texts[a] = "2 3,500"
    keep = [i for i in range(len(quads)) if i != b]
    got = grid([quads[i] for i in keep], [texts[i] for i in keep])
    want = [where[i] for i in keep]
    assert all(got[n] == w for n, w in enumerate(want) if keep[n] != a)
    assert max(c for _, c in got.values()) == 4               # still five columns


def test_one_box_drawn_too_wide_keeps_the_columns():
    quads, texts, where = table()
    i = where.index((0, 3))
    quads[i][[1, 2], 0] += 45                                 # "0%" reaches into the amounts
    assert same(quads, texts, where, skip=(i,))


def test_a_faded_amount_in_two_pieces_is_no_new_column():
    quads, texts, where = table()
    i = where.index((1, 4))
    q = quads[i]
    left = np.float32([q[0], [q[0, 0] + 30, q[0, 1]], [q[0, 0] + 30, q[2, 1]], q[3]])
    right = np.float32([[q[0, 0] + 38, q[0, 1]], q[1], q[2], [q[0, 0] + 38, q[2, 1]]])
    quads[i], texts[i] = left, "1"
    quads.append(right)
    texts.append("500")
    got = grid(quads, texts)
    assert got[len(quads) - 1] == got[i] == (1, 4)
    assert all(got[n] == w for n, w in enumerate(where))


def test_cells_of_several_lines_stay_one_row():
    # a number beside two columns of three lines each: texts stand above each other in two places, but no box is too
    # tall, so the row is not divided (the tall-box repair must not touch wrapped cells)
    boxes = [(40, 40, 60, 68)]
    for x, down in ((100, 0), (420, 17)):                     # the second column's lines stand half a line lower
        boxes += [(x, down + 34 * k, x + 260, down + 28 + 34 * k) for k in range(3)]
    boxes += [(40, 200, 60, 228), (100, 200, 360, 228), (420, 200, 680, 228)]
    assert [sorted(b) for b in T._bands(boxes)] == [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9]]
