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


def _slip_page(rows, w=600, h=1000, turn=0.0):
    """Text rows without any layout: [(text, x), ...] per row, 30 px apart; turn: a page held a little askew."""
    lines = []
    for r, cells in enumerate(rows):
        for t, x in cells:
            y, wide = 40 + 30 * r + turn * x, 9 * len(t) + 4
            lines.append({"id": len(lines), "polygon": [[x, y], [x + wide, y + turn * wide], [x + wide, y + 18 + turn * wide], [x, y + 18]], "text": t,
                          "confidence": 0.9, "unsure": [], "order": len(lines), "region": None, "background": False})
    return {"page": {"width": w, "height": h}, "lines": lines, "regions": []}


@pytest.mark.parametrize("turn", [0.0, 0.04])
def test_a_receipt_without_a_table(turn):
    d = extract(_slip_page([[("Moon Cafe", 200)], [("បេឡាករ", 40), ("Admin", 200)], [("Table: 10", 40)],
                            [("2 Iced Latte", 40), ("10,000", 480)], [("ទឹកសុទ្ធ", 40), ("1", 300), ("1,500", 380), ("1,500", 480)],
                            [("Fried Rice", 40)], [("2 x 4,000", 80), ("8,000", 480)],
                            [("សរុបចុងក្រោយ", 40), ("19,500៛", 480)], [("សរុបចុងក្រោយ", 40), ("4.88$", 480)], [("Cash", 40), ("20,000", 480)], [("Change", 40), ("500", 480)]], turn=turn), "receipt")
    assert [{k: v["value"] for k, v in i.items()} for i in d["items"]] == [
        {"name": "Iced Latte", "qty": 2, "amount": 10000}, {"name": "ទឹកសុទ្ធ", "qty": 1, "unit_price": 1500, "amount": 1500},
        {"name": "Fried Rice", "qty": 2, "unit_price": 4000, "amount": 8000}]
    f = {k: v["value"] for k, v in d["fields"].items()}
    assert f["cashier"] == "Admin" and f["total"] == 19500 and f["total_usd"] == 4.88 and f["received"] == 20000 and f["change"] == 500
    assert all(c["ok"] for c in d["checks"])


def test_your_own_fields():
    p = _page([("pair", ("បន្ទប់លេខ", "12B"), 40), ("pair", ("Monthly rent:", "$250.00"), 80), ("pair", ("ថ្ងៃចាប់ផ្តើម", "០១/០២/២០២៧"), 120)])
    d = p.to_fields(schema={"fields": {"room": {"names": ["បន្ទប់លេខ", "Room"]}, "rent": {"names": ["Monthly rent"], "type": "number"},
                                       "start": {"names": ["ថ្ងៃចាប់ផ្តើម"], "type": "date"}, "deposit": {"type": "number"}}})
    assert {k: v and v["value"] for k, v in d["fields"].items()} == {"room": "12B", "rent": 250, "start": "2027-02-01", "deposit": None}
    assert d["missing"] == ["deposit"] and d["fields"]["rent"]["lines"] == [3]
    for bad in ({}, {"fields": {"a": {"type": "colour"}}}, {"fields": {"1": {}}}):
        with pytest.raises(ValueError):
            p.to_fields(schema=bad)


def test_broken_prices_and_rows_over_a_dotted_rule_are_read_again():
    import cv2

    class Reader:
        def __init__(self, *out):
            self.out = list(out)

        def read_scored(self, crops, modality="print", **k):
            return [{"text": t, "confidence": c, "clusters": []} for t, c in (self.out.pop(0) for _ in crops)]

    def ln(i, t, c, x0, x1, y=40):
        return {"id": i, "polygon": [[x0, y], [x1, y], [x1, y + 20], [x0, y + 20]], "text": t, "confidence": c, "unsure": [], "order": i}
    g = np.full((120, 600), 255, np.uint8)
    got = P.whole_prices(Reader(("15,000", 0.9)), g, [ln(0, "Tea", 0.9, 20, 80), ln(1, "15,", 0.8, 400, 430), ln(2, "៛", 0.1, 20, 30, 80)])
    assert [x["text"] for x in got] == ["Tea", "15,000", "៛"]
    assert P.whole_prices(Reader(("15 pages", 0.9)), g, [ln(0, "15,", 0.8, 400, 430)])[0]["text"] == "15,"          # no whole price: as it was
    for x in range(20, 580, 7):
        cv2.circle(g, (x, 62), 1, 0, -1)
    for x in (40, 200, 400):
        cv2.putText(g, "1500", (x, 55), 0, 0.6, 0, 2)
    row = ln(0, "f0", 0.001, 20, 580, 36)
    row["polygon"] = [[20, 36], [580, 36], [580, 66], [20, 66]]
    got = P.unstick(Reader(("1", 0.9), ("1,500", 0.9), ("1,500", 0.9)), g, [row])
    assert [x["text"] for x in got] == ["1", "1,500", "1,500"] and [x["id"] for x in got] == [0, 1, 2]
    got = P.unstick(Reader(("ទឹក", 0.9), ("ស្អាត", 0.9), ("ណាស់", 0.9)), g, [row])                                 # words, not numbers: left alone
    assert [x["text"] for x in got] == ["f0"]


def test_amounts_without_a_readable_name_are_named_by_the_sums_only():
    rows = [[("Shop", 200)], [("Tea", 40), ("10.00", 480)], [("Cake", 40), ("5.00", 480)], [("Subtotal", 40), ("515.00", 480)], [("##", 40), ("1.50", 480)],
            [("Grand Total", 40), ("16.50", 480)], [("##", 40), ("20.00", 480)], [("Change", 40), ("3.50", 480)], [("##", 40), ("7.77", 480)]]
    f = extract(_slip_page(rows), "receipt")["fields"]
    assert {k: f[k]["value"] for k in ("subtotal", "tax", "total", "received", "change")} == {"subtotal": 15, "tax": 1.5, "total": 16.5, "received": 20, "change": 3.5}
    assert f["tax"]["by"] == "sums" and f["received"]["by"] == "sums" and "by" not in f["total"]
    assert 7.77 not in [v["value"] for v in f.values()]


def _values(d):
    return {k: v["value"] for k, v in d["fields"].items()}, [{k: v["value"] for k, v in i.items()} for i in d["items"]]


def test_price_discount_total_and_a_name_on_two_lines():
    f, items = _values(extract(_slip_page([[("Moon Cafe", 200)], [("Date", 40), ("26/10/2025 15:52", 200)], [("1x", 20), ("L - Fresh Mango", 60), ("$2.43", 300), ("$0.00", 380), ("$2.43", 480)],
                                           [("Cream", 60)], [("Less Sweet", 90)], [("Sub total", 40), ("$2.43", 480)], [("Total", 40), ("$2.43", 480)], [("៛10,000", 460)]]), "receipt"))
    assert items == [{"name": "L - Fresh Mango Cream", "qty": 1, "unit_price": 2.43, "amount": 2.43}]
    assert f["total"] == 2.43 and f["total_khr"] == 10000 and f["time"] == "15:52" and f["currency"] == "USD"


def test_an_electricity_bill_pays_the_sum_to_be_paid():
    f, items = _values(extract(_slip_page([[("INV/20250001", 400)], [("800700600", 40), ("2137", 160), ("2237", 240), ("100", 320), ("730", 400), ("73,000៛", 480)], [("សរុប", 300), ("73,000៛", 480)],
                                           [("ទឹកប្រាក់ត្រូវទូទាត់", 40), ("72,900៛", 480)]]), "invoice"))
    assert items == [{"qty": 100, "unit_price": 730, "amount": 73000}]
    assert f["total"] == 72900 and f["subtotal"] == 73000 and f["invoice_no"] == "INV/20250001" and f["currency"] == "KHR"


def test_what_is_no_value():
    assert value_of("invoice_no", "កដា") is None and value_of("email", "info example") is None and value_of("name_km", "ស្រី") is None
    assert value_of("shop_phone", "012 345 6/098765432") == "098765432"


def test_a_quantity_the_price_contradicts():
    p = _slip_page([[("Fried Pork", 40), ("x7", 300), ("$2.90", 380), ("$2.90", 480)], [("Total", 40), ("$2.90", 480)]])
    p["lines"][1]["confidence"] = 0.5
    d = extract(p, "receipt")
    assert d["items"][0]["qty"]["value"] == 1 and d["items"][0]["qty"]["by"] == "sums"
    p["lines"][1]["confidence"] = 0.99                        # surely read: it stays, and the check says so
    d = extract(p, "receipt")
    assert d["items"][0]["qty"]["value"] == 7 and not all(c["ok"] for c in d["checks"])


def test_totals_a_line_lower_than_their_names_and_whole_prices():
    f, items = _values(extract(_slip_page([[("Moon Shop", 200)], [("1face cream", 40), ("1", 300), ("5.99", 380), ("5.99", 480)], [("2 sun serum", 40), ("1", 300), ("10", 380)], [("10", 480)],
                                           [("Sub-Total ($)", 40)], [("Disc. (0%) ($)", 40), ("$ 15.99", 480)], [("Delivery fee ($) :", 40), ("$ 0", 480)], [("$0", 480)],
                                           [("Total ($)", 40), ("$ 15.99", 480)], [("Total (៛)", 40)], [("រ 65,559", 480)]]), "receipt"))
    assert items == [{"no": 1, "name": "face cream", "qty": 1, "unit_price": 5.99, "amount": 5.99}, {"no": 2, "name": "sun serum", "qty": 1, "unit_price": 10, "amount": 10}] \
        or [dict(i, no=str(i["no"])) for i in items] == [{"no": "1", "name": "face cream", "qty": 1, "unit_price": 5.99, "amount": 5.99}, {"no": "2", "name": "sun serum", "qty": 1, "unit_price": 10, "amount": 10}]
    assert f["subtotal"] == 15.99 and f["discount"] == 0 and f["total"] == 15.99 and f["total_khr"] == 65559


def test_balance_due_and_a_time_before_the_date():
    f, _ = _values(extract(_slip_page([[("RECEIPT", 40)], [("Clip", 40), ("1", 300), ("2.25", 380), ("2.25", 480)], [("Total Qty: 1", 40)], [("Balance Due $", 40), ("2.25", 480)],
                                       [("Balance Due KHR", 40), ("9,225", 480)], [("Opr :1042 Dara", 40)], [("Date:20:33 16Dec26", 40)]]), "receipt"))
    assert f["total"] == 2.25 and f["total_khr"] == 9225 and f["currency"] == "USD" and f["cashier"] == "1042 Dara"
    assert f["date"] == "2026-12-16" and f["time"] == "20:33"


def test_how_far_a_page_leans():
    def line(y, a, w=300, h=20):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        return [[x * c - v * s + 50, x * s + v * c + 50] for x, v in ((0, y), (w, y), (w, y + h), (0, y + h))]

    assert abs(P.tilt([line(40 * k, 11) for k in range(8)]) - 11) < 0.01 and abs(P.tilt([line(40 * k, -6) for k in range(8)]) + 6) < 0.01
    assert P.tilt([line(40 * k, 11) for k in range(3)]) == 0.0          # too few lines to say


def test_a_number_stuck_to_its_name_and_a_shop_beside_the_total():
    f, items = _values(extract(_slip_page([[("Moon Cafe", 200)], [("VAT TIN : E114-123456789", 40)], [("បេឡាករ", 40), ("លេខតុ", 300)], [("វិក្កយបត្រ$A01-26/012345", 300)],
                                           [("Iced Tea", 40), ("1", 300), ("5,000", 380), ("5,000", 480)], [("** MoonCafe **", 40), ("សរុប", 300), ("5,000៛", 480)], [("សរុបចុងក្រោយ", 300), ("5,000៛", 480)]]), "receipt"))
    assert f["receipt_no"] == "SA01-26/012345" and f["total"] == 5000 and "tax" not in f and "cashier" not in f
    assert [i["name"] for i in items] == ["Iced Tea"]


def test_the_height_of_the_text():
    q = [[[0, 40 * k], [200, 40 * k], [200, 40 * k + 11], [0, 40 * k + 11]] for k in range(8)]
    assert abs(P.text_height(q) - 11) < 0.01 and P.text_height(q[:3]) is None and P.text_height(q) < P.SMALL_TEXT
