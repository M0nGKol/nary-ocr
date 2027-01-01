"""The fields of a page (nary.extract): values, names, whole documents; formulas in the page output."""
import numpy as np
import pytest

from nary import page as P
from nary.extract import _KEYS, amount, extract, find_date, find_time, match, phone, value_of
from nary.structure import blocks, markdown


@pytest.mark.parametrize("text, cur, value", [
    ("$១,៤១៨.០០", None, 1418), ("USD 4.40", None, 4.4), ("51.000៛", None, 51000), ("$1.814.65", None, 1814.65), ("51.000", "KHR", 51000),
    ("$1.99612", None, 1996.12), ("$2,07 7.95", None, 2077.95), ("212 55", "USD", 212.55), ("4,950៛ 59,450៛", None, 4950), ("(10%) 5,100", None, 5100),
    ("144,118 ៛", None, 144118), ("no number", None, None)])
def test_amounts(text, cur, value):
    assert amount(text, cur) == value


@pytest.mark.parametrize("text, value", [
    ("ថ្ងៃទី១៤ ខែវិច្ឆិកា ឆ្នាំ២០២៥", "2025-11-14"), ("ថ្ងៃទី២២ ខែមករាឆ្នាំ២០២៥", "2025-01-22"), ("25-May-2020", "2020-05-25"), ("October 5, 2020", "2020-10-05"),
    ("៣១-០៨-២០២៤", "2024-08-31"), ("2022-09-04", "2022-09-04"), ("ថ្ងៃទី៣ ខែមីនា ព.ស.២៥៦៤", "2021-03-03"), ("45/13/2020", None),
    ("ថ្ងៃទី>២ ខែមករា ឆ្នាំ២០២៥", None)])                          # a digit of the day was not read: no date, not a wrong one
def test_dates(text, value):
    got = find_date(text)
    assert (got and got[0]) == value


def test_other_values():
    assert find_time("06.05.2021 04:33 PM")[0] == "16:33"
    assert phone("Tel: ០២១ ៧៨៨ ៥៥៤") == "021788554" and phone("INV/2019/001512") is None
    assert value_of("sex", "☐ប្រុស ☑ស្រី") == "female" and value_of("sex", "ប្រុស") == "male" and value_of("sex", "☐ប្រុស ☐ស្រី") is None
    assert value_of("qty", "x2") == 2 and value_of("date_of_birth", "1|9|0|6|2|0|0|9") == "2009-06-19"


def test_names_of_fields():
    assert match("កាលបរិច្ឆេទ / Date:", _KEYS["receipt"])[0] == "date"
    assert match("អតិថិជន (Customer)", _KEYS["invoice"])[0] == "buyer_name"
    assert match("អាករុលើតម្លៃបន្ថែម (10%)", _KEYS["receipt"])[0] == "tax"          # one sign misread
    assert match("សម្គាល់", _KEYS["receipt"]) is None


def _page(rows, w=600, h=1000):
    """rows: (label, text or [cells], y). One region per row; a table takes consecutive "table" rows."""
    lines, regions = [], []

    def line(t, x0, y, x1, rid):
        lines.append({"id": len(lines), "polygon": [[x0, y], [x1, y], [x1, y + 20], [x0, y + 20]], "text": t, "confidence": 0.9, "unsure": [], "order": len(lines),
                      "region": rid, "background": False})
        return lines[-1]["id"]
    for label, t, y in rows:
        rid = len(regions)
        if label == "pair":
            a, b = t
            for lab, s, x0, x1 in (("form_key", a, 40, 200), ("form_value", b, 210, 560)):
                regions.append({"id": len(regions), "label": lab, "score": 0.9, "box": [x0, y, x1, y + 20], "order": len(regions), "lines": [line(s, x0, y, x1, len(regions))],
                                "background": False})
        elif label == "table":
            ids, cs = [], []
            for r, row in enumerate(t):
                for c, s in enumerate(row):
                    if s:
                        ids.append(line(s, 40 + 130 * c, y + 30 * r, 150 + 130 * c, rid))
                        cs.append({"row": r, "col": c, "rowspan": 1, "colspan": 1, "lines": [ids[-1]], "box": [40 + 130 * c, y + 30 * r, 150 + 130 * c, y + 30 * r + 20]})
            regions.append({"id": rid, "label": "table", "score": 0.9, "box": [40, y, 560, y + 30 * len(t)], "order": rid, "lines": ids, "background": False, "cells": cs})
        else:
            regions.append({"id": rid, "label": label, "score": 0.9, "box": [40, y, 560, y + 20], "order": rid, "lines": [line(t, 40, y, 560, rid)], "background": False})
    return P.Page(width=w, height=h, lines=lines, regions=regions)


def test_a_receipt():
    p = _page([("header", "ហាងកាហ្វេ ព្រះច័ន្ទ", 20), ("title", "បង្កាន់ដៃ", 60), ("pair", ("No:", "R803550"), 100), ("pair", ("Date:", "06.05.2021 04:33 PM"), 130),
               ("pair", ("Cashier:", "Dara"), 160),
               ("table", [["Description", "Qty", "Price", "Amount"], ["Iced Latte", "2", "$2.00", "$4.00"], ["Cake", "1", "$2.50", "$2.50"]], 200),
               ("pair", ("Subtotal", "$6.50"), 320), ("pair", ("Grand Total", "$6.50"), 350), ("pair", ("Wifi", "moon2021"), 400)])
    d = p.to_fields()
    f = {k: v["value"] for k, v in d["fields"].items()}
    assert d["doc_type"] == "receipt" and d["schema"] == "nary-fields-0.1"
    assert f["shop_name"] == "ហាងកាហ្វេ ព្រះច័ន្ទ" and f["receipt_no"] == "R803550" and f["date"] == "2021-05-06" and f["time"] == "16:33"
    assert f["total"] == 6.5 and f["currency"] == "USD" and f["cashier"] == "Dara" and "discount" not in f           # nothing is made up
    assert [{k: v["value"] for k, v in i.items()} for i in d["items"]] == [{"name": "Iced Latte", "qty": 2, "unit_price": 2, "amount": 4},
                                                                           {"name": "Cake", "qty": 1, "unit_price": 2.5, "amount": 2.5}]
    assert {"key": "Wifi", "value": "moon2021"}.items() <= d["other"][0].items()
    assert d["checks"] and all(c["ok"] for c in d["checks"])
    total = d["fields"]["total"]
    assert p.lines[total["lines"][0]]["text"] == "$6.50" and len(total["polygon"]) == 4


def test_a_wrong_sum_is_reported():
    d = extract(_page([("title", "RECEIPT", 20), ("pair", ("Subtotal", "$6.50"), 60), ("pair", ("VAT 10%", "$0.65"), 90), ("pair", ("Total", "$71.5"), 120)]), "receipt")
    assert [c["ok"] for c in d["checks"]] == [False]


def test_a_letter_and_an_unknown_page():
    d = extract(_page([("header", "ព្រះរាជាណាចក្រកម្ពុជា", 10), ("header", "ក្រសួងពាណិជ្ជកម្ម", 50), ("header", "លេខ ០៦០០ ព.ណ", 80), ("title", "សេចក្តីជូនដំណឹង", 130),
                       ("heading", "ស្តីពី", 160), ("title", "ថ្លៃលក់រាយប្រេងឥន្ធនៈ", 190), ("paragraph", "ក្រសួងសូមជូនដំណឹង", 300),
                       ("footer", "រាជធានីភ្នំពេញ ថ្ងៃទី១៦ ខែមីនា ឆ្នាំ២០២១", 600), ("footer", "រដ្ឋមន្ត្រី", 640), ("signature", "", 680), ("footer", "ចម និម្មល", 760)]))
    f = {k: v["value"] for k, v in d["fields"].items()}
    assert d["doc_type"] == "official_letter"
    assert f == {"issuer": "ក្រសួងពាណិជ្ជកម្ម", "ref_no": "០៦០០ ព.ណ", "date": "2021-03-16", "place": "រាជធានីភ្នំពេញ", "subject": "ថ្លៃលក់រាយប្រេងឥន្ធនៈ",
                 "signer_title": "រដ្ឋមន្ត្រី", "signer_name": "ចម និម្មល"}
    d = extract(_page([("paragraph", "មាន់មួយក្បាលរស់នៅក្នុងភូមិ", 20), ("pair", ("Room", "12B"), 60)]))
    assert d["doc_type"] == "other" and d["fields"] == {} and d["other"][0]["key"] == "Room"
    with pytest.raises(ValueError):
        extract(_page([("paragraph", "a", 20)]), "passport")


def test_formulas_go_into_the_page(monkeypatch):
    class Fake:
        def __init__(self, c):
            self.c = c

        def read(self, gray):
            assert gray.shape[0] >= 40
            return {"latex": r"\frac{1}{2}", "confidence": self.c}
    region = {"id": 0, "label": "formula", "score": 0.9, "box": [50, 50, 200, 90], "order": 0, "lines": [], "background": False}
    r = object.__new__(P.PageReader)
    r.formulas, r._threads = "somewhere", 0
    for c, key in ((0.9, "latex"), (0.6, "latex_unsure")):
        r._formula, q = Fake(c), dict(region)
        P.read_formulas(r, np.full((200, 300), 255, np.uint8), [q], [])
        assert q[key] == r"\frac{1}{2}" and q["latex_confidence"] == c
        assert markdown([], [q]) == ("$$\n\\frac{1}{2}\n$$" if key == "latex" else "")
    assert blocks([], [dict(region, latex="x")])[0]["kind"] == "formula"
    r._formula, q = Fake(0.8), dict(region, lines=[0])                               # Khmer in it: a surer read is needed
    P.read_formulas(r, np.full((200, 300), 255, np.uint8), [q], [{"id": 0, "text": "x² = 4 ឬ ២ × ៤ = ៨"}])
    assert "latex" not in q and "latex_unsure" in q
    r.formulas, r._formula, r._repo, q = True, None, "none", dict(region)           # the Hub has no formula reader: the page is read without
    monkeypatch.setattr(P, "formula_dir", lambda repo: None)
    P.read_formulas(r, np.full((200, 300), 255, np.uint8), [q], [])
    assert q == region and r.formulas is False
