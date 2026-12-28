import cv2
import numpy as np

from nary.forms import cuts, fill, pairs
from nary.page import around_dark, read_parts
from nary.structure import attach, blocks, main_cluster, markdown


def line(i, x0, y0, x1, y1, text, conf=0.99):
    return {"id": i, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": text, "confidence": conf, "order": i}


def region(label, x0, y0, x1, y1, score=0.9):
    return {"label": label, "score": score, "box": [x0, y0, x1, y1]}


def page(*words, w=600, h=120):
    img = np.full((h, w), 255, np.uint8)
    for x, y, t in words:
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
    return img


def test_a_line_over_a_field_and_its_answer_is_cut_in_the_space_between_them():
    img = page((20, 60, "Name"), (160, 60, "Sok"))
    ln = [line(0, 15, 35, 220, 70, "Name Sok")]
    regs = [region("form_key", 15, 35, 100, 70), region("form_value", 150, 35, 220, 70)]
    (a, b), (c, d) = cuts(ln, regs, img)[0]
    assert a == 0.0 and d == 1.0
    assert 95 < 15 + 205 * b < 160 and 95 < 15 + 205 * c < 160           # between the two words
    assert cuts(ln, [region("paragraph", 15, 35, 220, 70)], img) == {}    # no form regions: nothing to cut


def test_an_answer_the_layout_detector_missed_is_cut_off_too_but_empty_space_is_not():
    regs = [region("form_key", 15, 35, 100, 70)]
    assert len(cuts([line(0, 15, 35, 220, 70, "Name Sok")], regs, page((20, 60, "Name"), (160, 60, "Sok")))[0]) == 2
    assert cuts([line(0, 15, 35, 220, 70, "Name")], regs, page((20, 60, "Name"))) == {}


def test_a_word_or_a_sentence_with_blanks_is_never_cut():
    img = page((20, 60, "WWWWWWWWWW"))
    regs = [region("form_key", 15, 35, 110, 70), region("form_value", 112, 35, 260, 70)]
    img[40:62, 20:255] = 0                                                  # one solid word: no free space
    assert cuts([line(0, 15, 35, 260, 70, "WWWWWWWWWW")], regs, img) == {}
    img = page((20, 60, "day"), (160, 60, "month"))
    assert cuts([line(0, 15, 35, 260, 70, "day\u2026 month\u2026 year\u2026")], regs, img) == {}


def test_answers_go_to_the_field_on_their_left_and_an_empty_field_stays_empty():
    lines = [line(0, 10, 10, 90, 30, "Name"), line(1, 300, 10, 340, 30, "Sex"), line(2, 350, 10, 400, 30, "M"),
             line(3, 10, 50, 90, 70, "Born"), line(4, 100, 50, 200, 70, "\u2026 1998 \u2026")]
    regs = [region("form_key", 10, 10, 90, 30), region("form_key", 300, 10, 340, 30), region("form_value", 350, 10, 400, 30),
            region("form_key", 10, 50, 90, 70), region("form_value", 100, 50, 200, 70)]
    regs, lines = attach(lines, regs)
    by = {r["id"]: r for r in regs}
    assert {tuple(by[k]["box"][:2]): [by[v]["box"][0] for v in vs] for k, vs in pairs(regs).items()} == {(300, 10): [350], (10, 50): [100]}
    assert markdown(lines, regs) == "**Name**\n\n**Sex** M\n\n**Born** 1998"
    q = [b["pairs"][0] for b in blocks(lines, regs)]
    assert q[0]["value_lines"] == [] and q[2]["value_lines"] == [4]


def test_text_beside_a_lonely_field_becomes_its_answer():
    lines = [line(0, 10, 10, 90, 30, "Name"), line(1, 120, 10, 200, 30, "Sok"), line(2, 120, 80, 200, 100, "far below")]
    regs, lines = attach(lines, [region("form_key", 10, 10, 90, 30)])
    extra = fill(lines, regs)
    assert [(e["label"], e["box"]) for e in extra] == [("form_value", [120.0, 10.0, 200.0, 30.0])]


class Reader:
    def __init__(self, *texts):
        self.texts = list(texts)

    def read_scored(self, crops, modality):
        return [{"text": self.texts.pop(0), "confidence": 0.95, "clusters": []} for _ in crops]


def test_a_cut_that_loses_text_is_taken_back():
    img, ln = page((20, 60, "Name"), (160, 60, "Sok")), [line(0, 15, 35, 220, 70, "Name Sok")]
    parts = {0: [(0.0, 0.5), (0.5, 1.0)]}
    assert [x["text"] for x in read_parts(Reader("Name", "Sok"), img, ln, parts, keep=0.6)] == ["Name", "Sok"]
    assert [x["text"] for x in read_parts(Reader("N", ""), img, ln, parts, keep=0.6)] == ["Name Sok"]


def test_a_letterhead_far_from_the_table_is_part_of_the_document():
    regs = [dict(region("table", 0, 500, 600, 900), id=0), dict(region("header", 200, 10, 400, 40), id=1),
            dict(region("title", 200, 60, 400, 90, 0.4), id=2), dict(region("picture", 900, 10, 940, 50, 0.38), id=3)]
    assert main_cluster(regs, 40) == [0, 1, 2]                              # not the lone doubtful box


def test_keys_around_a_photographed_page_are_background():
    img = np.full((300, 600), 40, np.uint8)
    img[:, 100:400] = 230
    assert around_dark(img, [[450, 100, 480, 130], [150, 200, 180, 230]], [[120, 20, 380, 50]]) == [True, False]
