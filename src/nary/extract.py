"""The facts of a page as JSON (preview): which field has which value, and where it stands on the page.

    page = PageReader(layout=True).read("receipt.jpg")
    page.to_fields()          # or extract(page), or: nary receipt.jpg --format fields

    {"schema": "nary-fields-0.1", "doc_type": "receipt",
     "fields": {"total": {"value": 4.4, "text": "USD 4.40", "lines": [17], "polygon": [...], "confidence": 0.98}, ...},
     "items": [{"name": {...}, "qty": {...}, "amount": {...}}, ...],
     "other": [{"key": "Customer", "value": "Walk-in", "lines": [9], ...}, ...], "checks": [...]}

Rules only, no model: the layout's fields, tables and headers, a list of the names each field has on Khmer and
English documents, and the shape of dates, amounts and phone numbers. Five kinds of document are known (receipt,
invoice, official_letter, application_form, certificate); any other page is "other" and still gives every
"name: value" it shows under `other`. A value is never made up: every one names the lines it was read from, and a
field that was not found is left out. Dates are YYYY-MM-DD, amounts plain numbers, phones digits only.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

from .structure import blocks as blocks_of
from .structure import line_box

SCHEMA = "nary-fields-0.1"
MONEY = ("subtotal", "discount", "tax", "total", "total_khr", "total_usd", "received", "change", "unit_price", "amount")
DATES = ("date", "due_date", "date_of_birth", "submit_date", "issue_date")
LISTS = ("references", "copies_to")
WHOLE = ("KHR", "whole")       # money without cents

_shop = {
    "receipt_no": ["លេខបង្កាន់ដៃ", "វិក័យបត្រ", "វិក្ក័យប័ត្រ", "លេខវិក័យបត្រ", "លេខវិក្កយបត្រ", "វិក្កយបត្រលេខ", "វិក្កយបត្រ", "invoice number", "invoice", "បង្កាន់ដៃលេខ", "receipt no", "receipt number", "ref", "ref #", "ref no", "bill id", "invoice no", "bill no", "no", "លេខ"],
    "date": ["កាលបរិច្ឆេទ", "ថ្ងៃខែឆ្នាំ", "ថ្ងៃខែ", "date", "ថ្ងៃទី", "date time", "ថ្ងៃវិក្កយបត្រ", "ថ្ងៃវិក័យបត្រ"],
    "time": ["ម៉ោង", "time"],
    "subtotal": ["សរុបរង", "សរុបដើម", "subtotal", "sub total"],
    "discount": ["បញ្ចុះតម្លៃ", "ចុះថ្លៃ", "បញ្ចុះថ្លៃ", "discount", "disc"],
    "tax": ["អាករលើតម្លៃបន្ថែម", "អាករ", "អតប", "vat", "tax", "ពន្ធ"],
    "total": ["សរុបរួម", "សរុបរួមពន្ធអាករ", "total vat included", "total including vat", "សរុបចុងក្រោយ", "ទឹកប្រាក់សរុបចុងក្រោយ", "ប្រាក់ត្រូវបង់", "ប្រាក់ត្រូវបង់លើកនេះ", "ទឹកប្រាក់ត្រូវបង់", "ទឹកប្រាក់ត្រូវបង់សរុប", "បំណុលសរុប", "សរុប", "សរុបទាំងអស់", "total", "grand total", "amount due", "total amount", "balance due", "ទឹកប្រាក់ត្រូវទូទាត់", "ទឹកប្រាក់សរុប"],
    "total_khr": ["សរុប រៀល", "grand riel", "សរុបរៀល", "សរុបជារៀល", "total khr", "total riel", "សរុប ៛"],
}
NAMES = {
    "receipt": {**_shop, "shop_phone": ["ទូរស័ព្ទ", "ទូរស័ព្ទលេខ", "លេខទូរស័ព្ទ", "tel", "phone", "hp", "telephone"],
                "shop_address": ["អាសយដ្ឋាន", "address"],
                "cashier": ["អ្នកគិតលុយ", "បេឡាករ", "អ្នកគិតប្រាក់", "អ្នកលក់", "cashier", "seller", "served by", "opr", "operator", "បុគ្គលិក"],
                "payment_method": ["ប្រភេទទូទាត់", "ទូទាត់តាម", "paid by", "payment method", "payment", "ការទូទាត់", "បង់តាម"],
                "received": ["ប្រាក់ទទួល", "ប្រាក់ទទួលដុល្លារ", "received", "cash received", "amount received", "tendered", "cash", "សាច់ប្រាក់"],
                "change": ["ប្រាក់អាប់", "change", "លុយអាប់"]},
    "invoice": {**{k: v for k, v in _shop.items() if k != "receipt_no"}, "invoice_no": _shop["receipt_no"] + ["invoice", "លេខ invoice"],
                "seller_phone": ["ទូរស័ព្ទ", "ទូរស័ព្ទលេខ", "លេខទូរស័ព្ទ", "tel", "phone", "hp", "telephone"],
                "seller_address": ["អាសយដ្ឋាន", "address"],
                "seller_tax_id": ["លេខអត្តសញ្ញាណកម្ម អតប", "vattin", "vatin", "vat tin", "tin", "លេខអត្តសញ្ញាណកម្មសារពើពន្ធ", "tax id"],
                "buyer_name": ["អតិថិជន", "អ្នកទិញ", "ជូនចំពោះ", "ឈ្មោះអតិថិជន", "customer", "billed to", "bill to", "to", "buyer", "customer name", "sold to"],
                "date": ["កាលបរិច្ឆេទ", "ថ្ងៃចេញវិក្កយបត្រ", "ថ្ងៃខែឆ្នាំ", "ថ្ងៃខែ", "invoice date", "date", "date of issue", "ថ្ងៃធ្វើវិក្កយបត្រ"],
                "due_date": ["ថ្ងៃត្រូវបង់ប្រាក់", "ថ្ងៃផុតកំណត់", "due date", "payment due", "pay before", "ថ្ងៃផុតកំណត់បង់ប្រាក់", "មេត្តាបង់ប្រាក់មុនថ្ងៃ", "បង់ប្រាក់មុនថ្ងៃ"],
                "payment_terms": ["លក្ខខណ្ឌទូទាត់", "terms", "payment terms", "ការទូទាត់", "លក្ខខណ្ឌបង់ប្រាក់"]},
    "official_letter": {"ref_no": ["លេខ", "ref no", "ref", "our ref", "reference no"],
                        "recipient": ["ជូន", "ជូនចំពោះ", "to", "attention", "សូមគោរពជូន", "គោរពជូន", "dear"],
                        "subject": ["កម្មវត្ថុ", "subject", "re"],
                        "references": ["យោង", "reference", "references"],
                        "attachments": ["ឯកសារភ្ជាប់", "ភ្ជាប់ជូន", "ភ្ជាប់មកជាមួយ", "attachment", "attachments", "enclosure", "encl", "ឧបសម្ព័ន្ធ"],
                        "copies_to": ["ចម្លងជូន", "កន្លែងទទួល", "cc", "copies to", "copy to"]},
    "application_form": {"form_no": ["លេខ", "form no", "no", "លេខពាក្យ", "លេខបែបបទ"],
                         "name_km": ["ឈ្មោះ", "នាមត្រកូល និងនាមខ្លួន", "គោត្តនាម និងនាម", "ឈ្មោះជាអក្សរខ្មែរ", "ខ្ញុំបាទនាងខ្ញុំឈ្មោះ", "name in khmer", "full name", "name"],
                         "name_latin": ["ជាអក្សរឡាតាំង", "អក្សរឡាតាំង", "in latin", "latin name", "name in latin", "ឈ្មោះជាអក្សរឡាតាំង"],
                         "sex": ["ភេទ", "sex", "gender"],
                         "date_of_birth": ["ថ្ងៃខែឆ្នាំកំណើត", "ថ្ងៃកំណើត", "date of birth", "dob", "កើតថ្ងៃទី", "កើតនៅថ្ងៃទី", "កើត"],
                         "place_of_birth": ["ទីកន្លែងកំណើត", "កន្លែងកំណើត", "place of birth"],
                         "nationality": ["សញ្ជាតិ", "nationality"],
                         "occupation": ["មុខរបរ", "មុខរបរបច្ចុប្បន្ន", "occupation", "profession"],
                         "education": ["កម្រិតសិក្សា", "កម្រិតវប្បធម៌", "education", "education level"],
                         "address": ["អាសយដ្ឋានបច្ចុប្បន្ន", "ទីលំនៅបច្ចុប្បន្ន", "អាសយដ្ឋាន", "ទីលំនៅ", "បច្ចុប្បន្នរស់នៅ", "រស់នៅ", "current address", "address"],
                         "phone": ["លេខទូរស័ព្ទ", "ទូរស័ព្ទ", "ទូរស័ព្ទលេខ", "phone", "tel", "telephone", "phone number"],
                         "email": ["អ៊ីមែល", "email", "e mail"],
                         "purpose": ["គោលបំណង", "មូលហេតុ", "គោលបំណងប្រើប្រាស់", "purpose", "purpose of use", "reason", "វគ្គដែលចង់រៀន", "course"],
                         "submit_date": ["កាលបរិច្ឆេទ", "ថ្ងៃដាក់ពាក្យ", "date of application", "date", "date submitted"]},
    "certificate": {"certificate_no": ["លេខ", "certificate no", "no", "serial no", "លេខវិញ្ញាបនបត្រ"],
                    "holder_name": ["គោត្តនាម និងនាម", "ឈ្មោះ", "នាមត្រកូល និងនាមខ្លួន", "name", "full name"],
                    "holder_name_latin": ["អក្សរឡាតាំង", "ជាអក្សរឡាតាំង", "in latin", "latin name"],
                    "sex": ["ភេទ", "sex", "gender"],
                    "date_of_birth": ["ថ្ងៃខែឆ្នាំកំណើត", "ថ្ងៃកំណើត", "កើត", "កើតថ្ងៃទី", "date of birth", "born on", "born"],
                    "program": ["វគ្គសិក្សា", "ជំនាញ", "course", "program", "major", "មុខវិជ្ជា"],
                    "result": ["លទ្ធផល", "និទ្ទេស", "result", "with the result", "grade", "ចំណាត់ថ្នាក់"],
                    "issue_date": ["ថ្ងៃចេញ", "issued on", "date of issue", "date"]},
}
PAYABLE = ("ទឹកប្រាក់ត្រូវទូទាត់", "ប្រាក់ត្រូវទូទាត់", "ទឹកប្រាក់ត្រូវបង់", "ទឹកប្រាក់ត្រូវបង់សរុប", "ប្រាក់ត្រូវបង់", "amount due", "amount to pay",
                            "total amount due", "total due", "សរុបរួមពន្ធអាករ", "total vat included", "total including vat")      # what is paid in the end
NAMES["receipt"]["total_khr"] = NAMES["invoice"]["total_khr"] = _shop["total_khr"]
COLUMNS = {
    "no": ["ល.រ", "no", "លរ", "#", "n"],
    "name": ["មុខទំនិញ", "បរិយាយ", "description", "item", "ទំនិញ", "ឈ្មោះទំនិញ", "product", "particulars", "សេវាកម្ម"],
    "qty": ["បរិមាណ", "ចំនួន", "qty", "quantity"],
    "unit": ["ឯកតា", "unit", "uom"],
    "unit_price": ["ថ្លៃឯកតា", "តម្លៃរាយ", "តម្លៃឯកតា", "តម្លៃ", "តំលៃ", "តំលៃឯកតា", "unit price", "price", "rate"],
    "amount": ["ចំនួនទឹកប្រាក់", "ថ្លៃទំនិញ", "សរុប", "ទឹកប្រាក់", "amount", "total"],
}
KINDS = {       # words that say what a page is: (in the title, anywhere)
    "receipt": (("បង្កាន់ដៃ", "receipt"), ("អ្នកគិតលុយ", "បេឡាករ", "cashier", "ប្រាក់អាប់", "ប្រាក់ទទួល", "paid by", "ប្រភេទទូទាត់", "ទូទាត់តាម", "សូមអរគុណ", "thank you", "អ្នកលក់", "seller", "tel", "receipt", "បង្កាន់ដៃ")),
    "invoice": (("វិក្កយបត្រ", "invoice"), ("អតិថិជន", "អ្នកទិញ", "customer", "billed to", "bill to", "due date", "ថ្ងៃត្រូវបង់", "ថ្ងៃផុតកំណត់", "vattin", "vatin", "លក្ខខណ្ឌទូទាត់", "ឯកតា")),
    "official_letter": (("ប្រកាស", "សេចក្តីជូនដំណឹង", "សេចក្តីណែនាំ", "សេចក្តីសម្រេច", "លិខិតអញ្ជើញ", "កម្មវត្ថុ", "subject", "អនុក្រឹត្យ", "notice"),
                        ("កម្មវត្ថុ", "ចម្លងជូន", "កន្លែងទទួល", "យោង", "subject", "ប្រការ", "បានឃើញ", "ឯកសារភ្ជាប់", "ភ្ជាប់ជូន", "dear", "attention:", "ref:", "re:", "sincerely", "regards", "copies to", "សូមទទួល", "យើងខ្ញុំ")),
    "application_form": (("ពាក្យសុំ", "ពាក្យស្នើ", "application", "request", "registration", "ទម្រង់", "បែបបទ", "ចុះឈ្មោះ"),
                         ("ទីកន្លែងកំណើត", "កន្លែងកំណើត", "ទីលំនៅបច្ចុប្បន្ន", "អាសយដ្ឋានបច្ចុប្បន្ន", "មុខរបរ", "កម្រិតសិក្សា", "កម្រិតវប្បធម៌", "ហត្ថលេខាសាមីខ្លួន", "អ្នកស្នើសុំ", "គោលបំណង", "occupation", "nationality")),
    "certificate": (("វិញ្ញាបនបត្រ", "សញ្ញាបត្រ", "លិខិតសរសើរ", "certificate", "diploma", "appreciation", "letter of praise", "លិខិតបញ្ជាក់", "ប័ណ្ណសរសើរ", "ប័ណ្ណ"),
                    ("បញ្ជាក់ថា", "certify", "presented to", "បានបញ្ចប់", "completed", "completion", "លទ្ធផល", "និទ្ទេស", "ផ្តល់ជូន", "ប្រគល់ជូន", "awarded")),
}
MONTHS = [("មករា", "january", "jan"), ("កុម្ភៈ", "february", "feb"), ("មីនា", "march", "mar"), ("មេសា", "april", "apr"), ("ឧសភា", "may", "may"),
          ("មិថុនា", "june", "jun"), ("កក្កដា", "july", "jul"), ("សីហា", "august", "aug"), ("កញ្ញា", "september", "sep"), ("តុលា", "october", "oct"),
          ("វិច្ឆិកា", "november", "nov"), ("ធ្នូ", "december", "dec")]
PAPERS = ("វិក្កយបត្រ", "បង្កាន់ដៃ", "invoice", "receipt", "commercial invoice", "tax invoice", "វិក្កយបត្រអាករ", "cash receipt", "official receipt", "bill")      # no shop's name
KINGDOM = re.compile("ព្រះរាជាណាចក្រ|ជាតិ\\s*សាសនា|kingdom\\s+of\\s+cambodia|nation\\s+religion", re.I)
PLACE = re.compile("ផ្ទះលេខ|ផ្លូវ|សង្កាត់|ខណ្ឌ|ភូមិ|ឃុំ|ស្រុក|ក្រុង|រាជធានី|ខេត្ត|មហាវិថី|\\bstreet\\b|\\bst\\.|sangkat|\\bkhan\\b|village|commune|district|province|\\bcity\\b|phnom\\s*penh", re.I)
LUNAR = re.compile("(?:កើត|រោច).*ខែ|ព\\.?\\s*ស|ពុទ្ធសករាជ")
CLOSING = re.compile("regards|sincerely|faithfully|yours|thank|អរគុណ|សូមទទួល|គោរពរាប់អាន", re.I)
SEP = "[:\uff1a\u17d6]"                                      # : and ៖
DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
PHONE = re.compile(r"(?<![A-Za-z\d-])\+?\(?\+?\d[\d\s().\-]{6,}\d")
WIDTH = re.compile("[\u200b-\u200d\u2060\ufeff]")


# --- values ------------------------------------------------------------------------------------------------------

def arabic(s: str) -> str:
    return s.translate(DIGITS)


def amount(text: str, cur: str | None = None) -> float | int | None:
    """"$១,៤១៨.០០" -> 1418. The first number that is not a percentage. Points, commas and spaces all group thousands
    on printed (and misread) pages, so the digits after the last one decide: three are a group, one or two are cents.
    `cur` is the page's currency: riel has no cents, and a dollar amount read without its point ("1.99612") has them."""
    s = re.sub(r"\(?\s*\d+(?:[.,]\d+)?\s*%\s*\)?", " ", arabic(text)).replace("l", "1") if re.search(r"\d", arabic(text)) else ""
    mine = currency(text)
    cur = mine[0] if mine else cur
    m = re.search(r"\d(?:[\d., ]*\d)?", s)
    if not m:
        return None
    parts = [p for p in re.split(r"[., ]+", m.group(0)) if p]
    last = parts[-1]
    if len(parts) == 1:
        return int(last)
    if len(last) == 1 and len(parts[-2]) == 3 and re.search(r" \d$", m.group(0)):       # "104,240 5": the sign, read as a digit
        return int("".join(parts[:-1]))
    dot = re.search(r"[., ]+(?=\d+$)", m.group(0)).group(0).strip() or " "
    if len(last) == 3 and (cur != "USD" or dot != "." or len(parts) > 2) and (cur in WHOLE or dot != "." or len(parts) > 2):
        return int("".join(parts))
    if cur in WHOLE and len(last) > 2:
        return int("".join(parts))
    if len(last) == 5 and cur not in WHOLE:
        return float("".join(parts)[:-2] + "." + last[3:])
    v = float("".join(parts[:-1]) + "." + last)
    return int(v) if v == int(v) else v


def currency(text: str) -> tuple[str, str] | None:
    for pat, code in ((r"\$|usd|ដុល្លារ|us\s*dollar", "USD"), (r"៛|khr|រៀល|riel", "KHR"), (r"฿|thb|បាត|baht", "THB")):
        m = re.search(pat, text, re.I)
        if m:
            return code, m.group(0)
    return None


def _month(s: str) -> int | None:
    s = s.strip(" .,").lower()
    if len(s) < 3:
        return None
    best = max(((SequenceMatcher(None, s, n).ratio(), k + 1) for k, m in enumerate(MONTHS) for n in m), default=(0, 0))
    return best[1] if best[0] >= 0.75 else None


def _ymd(y: int, m: int, d: int | None) -> str | None:
    if y < 100:
        y += 2000 if y < 60 else 1900
    if 2400 <= y <= 2700:                                     # Buddhist era; the new year is in April or May
        y -= 543 if m < 4 else 544
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and (d is None or 1 <= d <= 31)):
        return None
    return f"{y:04d}-{m:02d}" + (f"-{d:02d}" if d else "")


KH_DATE = re.compile(r"(?:ថ្ងៃ\s*(?:ទី)?\s*)?(?<![^\s\u1780-\u17ff\[(])(\d{1,2})\s*ខែ\s*([\u1780-\u17d3]+?|\d{1,2}(?!\d))\s*(?:ឆ្នាំ|ព\.?\s*ស\.?|គ\.?\s*ស\.?)?\s*(\d{4})")
EN_DATE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-./]*([A-Za-z]{3,9})\.?[\s\-,./]*(\d{4})")
US_DATE = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})")


def find_date(text: str) -> tuple[str, int, int] | None:
    """(YYYY-MM-DD, start, end) of the first date in the text. Numbers are day/month/year."""
    s = arabic(text)
    for pat, order in ((KH_DATE, "dmy"), (EN_DATE, "dmy"), (US_DATE, "mdy")):
        for m in pat.finditer(s):
            g = dict(zip(order, m.groups()))
            k = int(g["m"]) if g["m"].isdigit() else _month(g["m"])
            v = _ymd(int(g["y"]), k, int(g["d"])) if k else None
            if v:
                return v, m.start(), m.end()
    for m in re.finditer(r"(?<![\d:])(\d{1,2})[\s\-]?([A-Za-z]{3})[\s\-]?(\d{2})(?!\d)", s):
        k = next((i + 1 for i, n in enumerate(MONTHS) if m[2].lower() == n[2]), None)
        v = _ymd(int(m[3]), k, int(m[1])) if k else None
        if v:
            return v, m.start(), m.end()
    for m in re.finditer(r"(?<!\d)(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})(?!\d)", s):
        v = _ymd(int(m[1]), int(m[2]), int(m[3]))
        if v:
            return v, m.start(), m.end()
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4}|\d{2})(?!\d)", s):
        v = _ymd(int(m[3]), int(m[2]), int(m[1]))
        if v:
            return v, m.start(), m.end()
    return None


def find_time(text: str) -> tuple[str, int, int] | None:
    for m in re.finditer(r"(?<![\d:./-])([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)(?:\s*:\s*[0-5]\d)?\s*(am|pm|ព្រឹក|ល្ងាច|រសៀល)?(?![\d/]|\.\d)", arabic(text), re.I):
        h = int(m[1])
        if m[3] and m[3].lower() in ("pm", "ល្ងាច", "រសៀល") and h < 12:
            h += 12
        return f"{h:02d}:{m[2]}", m.start(), m.end()
    return None


def phone(text: str) -> str | None:
    for m in PHONE.finditer(arabic(text)):                    # the first that is whole: "012 345 6/098765432"
        d = re.sub(r"\D", "", m.group(0))
        if 8 <= len(d) <= 13 and re.match("0|855|18", d):
            return d
    return None


def value_of(name: str, text: str, cur: str | None = None):
    """The text of a field as a value: a date, a number, digits, or the text itself; None when it has no such value."""
    text = " ".join(WIDTH.sub("", text).split()).strip(" …")
    if name in DATES:
        d = find_date(text)
        n = re.sub(r"\D", "", arabic(text))                    # one digit in each box: "1|9|0|6|2|0|0|9"
        return d[0] if d else _ymd(int(n[4:]), int(n[2:4]), int(n[:2])) if len(n) == 8 else None
    if name == "time":
        t = find_time(text)
        return t[0] if t else None
    if name in MONEY:
        return amount(text, cur)
    if name == "qty":
        return amount(re.sub(r"(?i)^\s*[x×]|[x×]\s*$", "", text))
    if name.endswith("phone"):
        return phone(text) or phone(re.sub(r"[|/\[\]\s]+", "", text))
    if name == "sex":
        s = text.lower()
        opts = {k: re.search(r"([^\s\w\u1780-\u17ff]|\b[vx]\s?)?\s*(?:" + w + ")", s) for k, w in (("female", "ស្រី|female"), ("male", "ប្រុស|(?<!fe)male"))}
        if all(opts.values()):                                # both are printed: the ticked one, or nothing
            on = [k for k, m in opts.items() if m[1] and m[1].strip() in "☑☒✓✔✗✘vx■●"]
            off = [k for k, m in opts.items() if m[1] and m[1].strip() in "☐□○"]
            return on[0] if len(on) == 1 else next(k for k in opts if k not in off) if len(off) == 1 and not on else None
        return "female" if re.search("ស្រី|នារី|female|^f$", s) else "male" if re.search("ប្រុស|បុរស|male|^m$", s) else None
    text = text.strip(" :៖-–")
    if name in ("receipt_no", "invoice_no") and not re.search(r"\d", arabic(text)):
        return None
    if name == "email" and "@" not in text:
        return None
    if name == "name_km" and _key(text) in ("ស្រី", "ប្រុស", "male", "female"):       # the box beside the name
        return None
    return text if any(c.isalnum() for c in text) else None


# --- names of fields ---------------------------------------------------------------------------------------------

def _key(s: str) -> str:
    """A field name for comparing: lower case letters only, without spaces, digits and signs."""
    return re.sub(r"[^a-z\u1780-\u17d3៛#]|\u17c8\s*$", "", WIDTH.sub("", s).strip(" :៖").lower())      # a final ៈ stands for a colon


_KEYS = {t: {f: [_key(n) for n in ns] for f, ns in d.items()} for t, d in NAMES.items()}
_COLS = {f: [_key(n) for n in ns] for f, ns in COLUMNS.items()}


def _parts(key: str) -> list[str]:
    """The whole name, and each half of a two-language one ("ភេទ / Sex", "អតិថិជន (Customer)")."""
    whole = [key] + re.split(r"[()/|\n]", key) + re.findall(r"[\u1780-\u17d3\s]+|[A-Za-z#.\s]+", key)
    return [k for k in dict.fromkeys(_key(p) for p in whole) if k]


def match(key: str, names: dict[str, list[str]], least: float = 0.8) -> tuple[str, float] | None:
    """The field a printed name stands for: the same letters, or nearly (one or two misread)."""
    best = None
    if re.search("qty|quantity|ចំនួនទំនិញ|ចំនួនមុខ", key.lower()) and re.search("total|សរុប", key.lower()):       # how many pieces, no sum
        return None
    for p in _parts(key):
        for f, ns in names.items():
            for n in ns:
                if p == n:
                    s = 1.0 + 0.001 * len(n)
                elif min(len(p), len(n)) < 4:
                    continue
                else:
                    s = SequenceMatcher(None, p, n).ratio()
                    if p.startswith(n) and len(n) >= 0.6 * len(p):
                        s = max(s, 0.9)
                if s >= least and (best is None or s > best[1]):
                    best = (f, s)
    return best


def _splitter(names: list[str]) -> re.Pattern:
    """Finds "name:" inside a text line, for these names. Some receipts print ៈ for the colon."""
    ns = sorted({n for n in names if len(n) > 1}, key=len, reverse=True)
    return re.compile(r"(?:(?<=\s)|^)((?:" + "|".join(re.escape(n).replace("\\ ", r"\s*") for n in ns) + r")(?:\s*[(/][^:៖]{0,30})?)\s*(?:" + SEP + "|\u17c8(?=\\s))", re.I)


# --- the page ----------------------------------------------------------------------------------------------------

class _Doc:
    """The page as blocks, plus its "name: value" facts in reading order."""

    def __init__(self, page):
        d = page if isinstance(page, dict) else page.to_dict()
        self.size = (d["page"]["width"], d["page"]["height"]) if "page" in d else (d["width"], d["height"])
        self.lines = {x["id"]: x for x in d["lines"]}
        self.boxes = {i: line_box(x) for i, x in self.lines.items()}
        self.blocks = [b for b in blocks_of(d["lines"], d["regions"]) if b["kind"] != "image" or b["lines"]]
        for b in self.blocks:
            b["text"] = " ".join(x["text"] for x in b["lines"])
        self.text = "\n".join(b["text"] for b in self.blocks)
        c = [currency(x["text"])[0] for x in self.lines.values() if currency(x["text"]) and amount_like(x["text"])]
        self.cur = max(c, key=c.count) if c else None
        if self.cur is None:                                  # no sign on the page: prices like 23.000 are thousands
            t = [arabic(x["text"]) for x in self.lines.values() if amount_like(x["text"])]
            if sum(bool(re.search(r"\d[., ]{1,2}\d{3}\s*$", x)) for x in t) > sum(bool(re.search(r"[.,]\s?\d{2}\s*$", x)) for x in t):
                self.cur = "whole"

    def kind(self) -> tuple[str, float]:
        title = " ".join(b["text"] for b in self.blocks if b["kind"] in ("title", "heading")).lower()
        first = next((b["text"].lower() for b in self.blocks if b["kind"] == "title"), next((b["text"].lower() for b in self.blocks if b["kind"] == "heading"), ""))
        low = self.text.lower()
        score = {}
        for t, (head, body) in KINDS.items():
            score[t] = 4.0 * any(w in first for w in head) + 1.5 * any(w in title for w in head) + sum(w in low for w in body)
        if max(score["receipt"], score["invoice"]) >= 2.5 or any(b["kind"] == "table" for b in self.blocks) or re.search("សរុប|\\btotal\\b", low):
            # both have goods and a total; only an invoice names its buyer, a due date or a tax number, and is a full page
            nobody = lambda t: any(SequenceMatcher(None, _key(t), w).ratio() > 0.8 for w in ("generalcustomer", "walkin", "walkincustomer", "cashcustomer", "អតិថិជនទូទៅ"))      # noqa: E731
            names = [match(f["key"], _KEYS["invoice"], 0.85) for f in self.facts("invoice") if not nobody(f["value"])]
            n = len({m[0] for m in names if m} & {"buyer_name", "due_date", "payment_terms"}) + 0.5 * any(m and m[0] == "seller_tax_id" for m in names)
            m = len({m[0] for m in (match(f["key"], _KEYS["receipt"], 0.85) for f in self.facts("receipt")) if m} & {"cashier", "payment_method", "received", "change", "total_khr", "time"})
            goods = len({m[0] for m in names if m} & {"subtotal", "total", "tax", "discount", "invoice_no", "total_khr"})
            both = max(score["receipt"], score["invoice"]) + goods
            m += 1.5 * bool(re.search("បេឡាក|អ្នកគិតលុយ|cashier|walk.?in|wi-?fi|waiting\\s*n|លេខរង|general\\s+customer|អតិថិជនទូទៅ|លេខតុ|\\btable\\s*(?:no)?\\s*[:/]|to\\s*go", low))
            tie = 2.0 * n - 2.0 * m + (1.5 if self.size[0] > 0.62 * self.size[1] else -1.5) + 3.0 * (("receipt" in low or "បង្កាន់ដៃ" in low) * -1) - 2.0 * ("receipt" in title or "បង្កាន់ដៃ" in title)
            score["invoice" if tie > 0 else "receipt"], score["receipt" if tie > 0 else "invoice"] = both + 1 * bool(n or m), both - min(3.0, abs(tie))
        for t in score:
            if t not in ("receipt", "invoice"):
                score[t] += 0.5 * min(8, len({m[0] for m in (match(f["key"], _KEYS[t], 0.9) for f in self.facts(t)) if m} - {"date", "address", "phone", "sex"}))
        if any(b["kind"] in ("footer", "header") and re.search("កើត|រោច", b["text"]) and LUNAR.search(b["text"]) for b in self.blocks) and score["certificate"] < 4:
            score["official_letter"] += 1.5                                      # dated by the moon: an office's paper
        t = max(score, key=score.get)
        rest = max(v for k, v in score.items() if k != t)
        return (t, round(min(1.0, 0.5 + (score[t] - rest) / 8), 2)) if score[t] >= 2.5 else ("other", 0.0)

    def facts(self, doc_type: str, names: list[str] | None = None) -> list[dict]:
        """{key, value, lines, key_lines, confidence, block, at}: fields, "name: value" in running text, table rows
        with one name and one value."""
        names = names or [n for d in NAMES.get(doc_type, {}).values() for n in d]
        cut = _splitter(names) if names else None
        out: list[dict] = []

        def add(key, value, lines, k, key_lines=()):
            out.append({"key": " ".join(key.split()).strip(" :៖"), "value": " ".join(value.split()), "lines": list(lines), "key_lines": list(key_lines), "block": k})

        def split(text, lines, k, key=None, key_lines=()):
            """`text` may hold further "name:" parts."""
            at = [m for m in cut.finditer(text)] if cut else []
            if not at and key is None:
                m = re.match(rf"^\s*([^:\uff1a\u17d6]{{2,45}}?)\s*{SEP}\s*(.*)$", text)
                if m and not re.fullmatch(r"[\d\s០-៩.,/-]+", m[1]):
                    add(m[1], m[2], lines, k, lines)
                    return True
                return False
            head = text[: at[0].start()] if at else text
            if key is not None:
                add(key, head, lines, k, key_lines)
            elif head.strip(" -–•"):
                m = re.match(rf"^\s*([^:\uff1a\u17d6]{{2,45}}?)\s*{SEP}\s*(.*)$", head)
                add(m[1], m[2], lines, k, lines) if m else None
            for a, b in zip(at, at[1:] + [None]):
                add(a[1], text[a.end(): b.start() if b else None], lines, k, lines)
            return True

        for k, b in enumerate(self.blocks):
            if b["kind"] == "fields":
                for p in b["pairs"]:
                    vl = p.get("value_lines") or ([p["value_line"]] if p["value_line"] is not None else [])
                    split(p["value"], vl or p.get("key_lines") or [p["key_line"]], k, p["key"], p.get("key_lines") or [p["key_line"]])
            elif b["kind"] == "table":
                for r in b["grid"]:
                    c = [x for x in r if x["text"].strip()]
                    two = [x for x in c if doc_type in NAMES and x["text"].count("\n") == 1 and match(x["text"].split("\n")[0], _KEYS[doc_type], 0.8) and re.search(r"[\d០-៩]", x["text"].split("\n")[1])]
                    for x in two:                             # a cell with the name over the value
                        add(*x["text"].split("\n"), x["lines"][-1:], k, x["lines"][:1])
                    if two:
                        continue
                    if len(c) == 2 and not amount_like(c[0]["text"]):
                        first = c[0]["text"].split("\n")[0]
                        add(first, c[1]["text"], c[1]["lines"] or c[0]["lines"], k, c[0]["lines"])
                    elif len(c) == 1:
                        split(c[0]["text"].replace("\n", " "), c[0]["lines"], k)
            elif (doc_type == "official_letter" and len(b["lines"]) == 1 and k + 1 < len(self.blocks) and self.blocks[k + 1]["lines"] and b["kind"] != "footer"
                  and (re.fullmatch(f"\\s*ស្តីពី\\s*{SEP}?\\s*", b["text"]) or _key(b["text"]) in _KEYS[doc_type]["recipient"] + _KEYS[doc_type]["subject"])
                  or doc_type in NAMES and len(b["lines"]) == 1 and k + 1 < len(self.blocks) and self.blocks[k + 1].get("label") == "form_value" and self.blocks[k + 1]["lines"]
                  and _key(b["text"]) in [n for v in _KEYS[doc_type].values() for n in v]):
                nxt = self.blocks[k + 1]["lines"]             # "ជូនចំពោះ" alone; who it is stands under it
                add("កម្មវត្ថុ" if "ស្តីពី" in b["text"] else b["text"], " ".join(x["text"] for x in nxt), [x["id"] for x in nxt], k, [b["lines"][0]["id"]])
            else:
                last = None
                for x in b["lines"]:
                    if split(x["text"], [x["id"]], k):
                        last = out[-1] if out else None
                    elif last is not None and last["block"] == k and not find_date(x["text"]) and not (
                            re.search(r"\d{4,}$", arabic(last["value"])) or len(PLACE.findall(x["text"])) >= 2 and not PLACE.search(last["value"])):  # the value goes on in the next line
                        last["value"] = (last["value"] + "\n" + x["text"]).strip()
                        last["lines"].append(x["id"])
        for f in out:                                         # a value the layout saw as text of its own
            b, j = self.blocks[f["block"]], f["block"] + 1
            nxt = self.blocks[j] if j < len(self.blocks) else None
            if b["kind"] == "fields" and not any(c.isalnum() for c in f["value"]) and nxt is not None and nxt["kind"] == "paragraph" and len(nxt["lines"]) == 1 and not re.search(SEP, nxt["text"]):
                a, c = self.boxes.get((f["key_lines"] or [None])[0]), self.boxes[nxt["lines"][0]["id"]]
                if a and abs((a[1] + a[3]) - (c[1] + c[3])) < 1.6 * (a[3] - a[1]):
                    f["value"], f["lines"] = nxt["text"], [nxt["lines"][0]["id"]]
        for n, f in enumerate(out):                           # a date in three fields: day, month, year
            if re.search("ថ្ងៃ", f["key"]) and not find_date(f["value"]) and re.search(r"[\d០-៩]", f["value"]):
                more = [g for g in out[n + 1: n + 3] if re.search("^\\s*(?:ខែ|ឆ្នាំ)", g["key"])]
                t = "ថ្ងៃទី " + f["value"] + " " + " ".join(g["key"] + " " + g["value"] for g in more)
                if more and find_date(t):
                    f["value"], f["lines"] = t, f["lines"] + [i for g in more for i in g["lines"]]
        for f in out:                                         # a value that goes on in a region of its own
            b = self.blocks[f["block"]]
            nxt = self.blocks[f["block"] + 1] if f["block"] + 1 < len(self.blocks) else None
            if b["kind"] == "fields" and f["value"] and nxt is not None and nxt.get("label") == "form_value" and nxt["lines"] and not re.search(SEP, nxt["text"]):
                a, c = self.boxes[f["lines"][-1]], self.boxes[nxt["lines"][0]["id"]]
                if 0 < c[1] - a[1] < 2.2 * (a[3] - a[1]) and c[0] < a[2]:
                    f["value"] += " " + nxt["text"]
                    f["lines"] += [x["id"] for x in nxt["lines"]]
        for f in out:
            i = (f["key_lines"] or f["lines"] or [None])[0]
            f["at"] = self.boxes.get(i, (0, 0, 0, 0))
        return out

    def found(self, name: str, text: str, lines: list[int], value=None) -> dict | None:
        text = "\n".join(" ".join(t.split()) for t in WIDTH.sub("", text).strip().split("\n") if t.strip())
        if name.endswith("address"):                          # the phone number after it on the same line is no part of it
            text = re.split(r"(?i)\s(?:hotline|tel\b|phone|(?:លេខ)?ទូ\S{0,4}ព្ទ)", text)[0]
        v = value if value is not None else value_of(name, text.replace("\n", " "), self.cur)
        if v is None or v == []:
            return None
        bs = [self.boxes[i] for i in lines if i in self.boxes]
        x0, y0, x1, y1 = (float(f(b[i] for b in bs)) for i, f in enumerate((min, min, max, max))) if bs else (0.0,) * 4
        conf = [self.lines[i].get("confidence") for i in lines if i in self.lines and self.lines[i].get("confidence") is not None]
        return {"value": v, "text": text, "lines": list(dict.fromkeys(lines)), "confidence": round(min(conf), 4) if conf else None,
                "polygon": [[round(a, 1), round(c, 1)] for a, c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))] if bs else None}


def amount_like(s: str) -> bool:
    return bool(re.fullmatch(r"[\s\d.,$៛฿%x×\-()]+|[a-z]{2,3}[.\s]*\d[\s\d.,]*", arabic(s).strip().lower()))


def _items(doc: _Doc, doc_type: str) -> tuple[list[dict], set[int]]:
    """Rows of goods, from the table whose heading names at least two of the columns; and the rows' lines."""
    best = None
    for b in doc.blocks:
        if b["kind"] != "table" or not b["grid"]:
            continue
        for h, row in enumerate(b["grid"][:3]):
            cols: dict[int, tuple[str, float]] = {}
            both: dict[int, tuple[str, str]] = {}
            for j, c in enumerate(row):
                m = match(c["text"], _COLS, 0.75) if c["text"].strip() else None
                two = [match(w, _COLS, 0.85) for w in c["text"].split()] if 2 <= len(c["text"].split()) <= 3 else []
                if len(two) == 2 and all(two) and {two[0][0], two[1][0]} <= {"qty", "unit", "unit_price", "amount"} and two[0][0] != two[1][0]:
                    if c.get("colspan") == 2:                 # over two columns
                        cols[j], cols[j + 1] = two
                    else:
                        both[j] = (two[0][0], two[1][0])
                elif m:
                    cols[j] = m
            seen: dict[str, int] = {}
            for j, (f, s) in sorted(cols.items(), key=lambda t: -t[1][1]):
                seen.setdefault(f, j)
            for j, fs in both.items():
                for f in fs:
                    seen.setdefault(f, j)
            if "amount" not in seen and "unit_price" in seen and max(seen.values()) == seen["unit_price"]:
                seen["amount"] = seen.pop("unit_price")                         # one price column: what the row costs
            if "name" in seen and len(seen) >= 2 and (best is None or len(seen) > len(best[2])):
                best = (b, h, seen, both)
    out, used = [], set()
    if best is None:
        for b in doc.blocks if doc_type == "receipt" else ():
            rows = b["grid"] if b["kind"] == "table" else []
            for r, q in zip(rows, rows[1:]):
                a, c = [x for x in r if x["text"].strip()], [x for x in q if x["text"].strip()]
                m = re.match(r"^\s*([\d.,]+)\s*[^\w\s]?\s*[x×*★@]\s*(.+)$", arabic(" ".join(x["text"] for x in c[:-1]))) if len(c) >= 2 else None
                if len(a) == 1 and m and not amount_like(a[0]["text"]):
                    t = re.sub(rf"^\s*{len(out) + 1}\s*[.)]\s*", "", arabic(a[0]["text"])) if re.match(rf"^\s*{len(out) + 1}\s*[.)]", arabic(a[0]["text"])) else a[0]["text"]
                    ids = [i for x in c[:-1] for i in x["lines"]]
                    got = {"name": doc.found("name", t, a[0]["lines"]), "qty": doc.found("qty", m[1], ids), "unit_price": doc.found("unit_price", m[2], ids),
                           "amount": doc.found("amount", c[-1]["text"], c[-1]["lines"])}
                    out.append({k: v for k, v in got.items() if v})
                    used |= {i for v in out[-1].values() for i in v["lines"]}
        return out, used
    b, h, cols, both = best
    sums = {f: v for f, v in _KEYS[doc_type].items() if f in MONEY + ("payment_method",)}
    for row in b["grid"][h + 1:]:
        name = row[cols["name"]]
        if out and any(match(c["text"], sums, 0.95) for c in row if c["text"].strip()):
            break                                             # the totals start here
        texts = [c["text"] for c in row if c["text"].strip()]
        label = match(" ".join(texts[:1]), sums, 0.85) if texts else None
        numbers = sum(bool(row[j]["text"].strip()) for f, j in cols.items() if f in ("qty", "unit_price", "amount"))
        if not name["text"].strip() or not numbers or label:
            continue
        item = {}
        for f, j in cols.items():
            t = row[j]["text"].split("\n")[0] if f == "name" else row[j]["text"]
            if f == "name" and "no" not in cols:
                m = re.match(r"^\s*([\d០-៩]{1,2})[.)]?\s+(?=\D)", t)
                if m and len(out) + 1 == int(arabic(m[1])):
                    t = t[m.end():]
            ids = row[j]["lines"]
            if j in both and f in both[j]:                    # "1" and "1,500" in one cell: each to its own column
                part = [(doc.lines[i]["text"], [i]) for i in ids if i in doc.lines]
                if len(part) == 1:
                    part = [(w, ids) for w in part[0][0].split()]
                price = f in ("unit_price", "amount")
                part = [x for x in part if bool(MONEY_TEXT.fullmatch(arabic(x[0]).strip())) == price and re.search(r"[\d០-៩]", x[0])]
                if len(part) != 1:
                    continue
                t, ids = part[0]
            v = doc.found(f, t, ids)
            if v:
                item[f] = v
        if "name" in item and len(item) > 1:
            out.append(item)
            used |= {i for v in item.values() for i in v["lines"]}
    return out, used


MONEY_TEXT = re.compile(r"[-(]?\s*(?:[$៛฿]|\b[a-z]{2,3}(?![a-z])\.?)?\s*[-(]?\s*(?:\d{1,3}(?:\s?[.,]\s?\d{3})+(?:[.,]\s?\d{2})?|\d+[.,]\s?\d{2}|\d{1,3}(?:\s\d{3})+|\d+\s*[$៛฿]|(?<=\$)\d{1,3}\s\d{2}|(?<=\$)\d{1,3}[.,]\d|(?<=[$៛฿])\s*\d+|\d{2,5}00|0)\)?\s*[$៛฿]?", re.I)


MEASURE = re.compile(r"\s*(\d{1,4}(?:[.,]\s?\d{1,2})?)\s*(m3|m³|m2|m|kg|g|kwh|l|pcs?|%)\s*", re.I)       # "30. 0M3"
NO_GOODS = re.compile("ប្រាក់កក់|អត្រាប្តូរ|deposit|exchange|អំណាន", re.I)


def _rows(doc: _Doc) -> list[list[dict]]:
    """The page's text as rows, by where it stands (the page may be a little turned): [{text, id, x, money}], left to
    right. A price at the end of a text is a cell of its own."""
    ls = [x for x in doc.lines.values() if x["text"].strip() and not x.get("background")]
    q = {x["id"]: np.asarray(x["polygon"], float).reshape(-1, 2) for x in ls}
    turn = [np.arctan2(*(p[1] - p[0])[::-1]) for p in q.values() if len(p) == 4 and np.ptp(p[:, 0]) > 3 * np.ptp(p[:, 1])]
    t = float(np.median(turn)) if turn else 0.0
    spin = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    at = {i: p @ spin.T for i, p in q.items()}
    rows: list[dict] = []
    for x in sorted(ls, key=lambda x: at[x["id"]][:, 1].mean()):
        b = at[x["id"]]
        y, h, x0 = b[:, 1].mean(), np.ptp(b[:, 1]), b[:, 0].min()
        cells = [{"text": x["text"].strip(), "id": x["id"], "x": x0}]
        glued = re.fullmatch(r"(\$?\s?\d{1,4}\.\d{2})(\d{1,2}(?:\.\d)?\s?%)", arabic(x["text"]).strip())      # "$2.7563.6%": price and discount
        if glued:
            cells = [dict(cells[0], text=glued[1]), dict(cells[0], text=glued[2], x=(x0 + b[:, 0].max()) / 2)]
        m = re.match(r"^(.*[^\d\s.,$៛฿x×@].*?)\s+(" + MONEY_TEXT.pattern + r")$", arabic(x["text"].strip()), re.I)
        if m and not find_date(x["text"]):
            cells = [dict(cells[0], text=x["text"].strip()[: m.end(1)]), dict(cells[0], text=x["text"].strip()[m.start(2):], x=b[:, 0].max())]
        for r in rows[-3:]:
            if abs(y - r["y"]) < 0.5 * min(h, r["h"]):
                r["cells"] += cells
                r["y"], r["h"] = (r["y"] * r["n"] + y) / (r["n"] + 1), (r["h"] * r["n"] + h) / (r["n"] + 1)
                r["n"] += 1
                break
        else:
            rows.append({"y": y, "h": h, "n": 1, "cells": cells})
    for a, b in zip(rows, rows[1:]):                          # one row that the paper's bend tore apart: prices only, right of the rest
        if (abs(a["y"] - b["y"]) < 0.8 * min(a["h"], b["h"]) and a["cells"] and min(c["x"] for c in b["cells"]) > max(c["x"] for c in a["cells"])
                and all(MONEY_TEXT.fullmatch(arabic(c["text"]).strip()) for c in b["cells"])):
            b["cells"], a["cells"] = a["cells"] + b["cells"], []
    rows = [r for r in rows if r["cells"]]
    for r in rows:
        r["cells"].sort(key=lambda c: c["x"])
        for a, b in zip(r["cells"], r["cells"][1:]):          # "15," and "000": one price found as two texts
            if re.search(r"\d\s*[.,]\s*$", arabic(a["text"])) and re.fullmatch(r"\s*\d{3}(?:[.,]\d{2,3})?\s*", arabic(b["text"])):
                b["text"], b["x"], a["text"] = a["text"] + b["text"].strip(), a["x"], ""
        r["cells"] = [c for c in r["cells"] if c["text"]]
        for c in r["cells"]:
            if re.fullmatch(r"(?:រ|f|ƒ|i|ន)\s?(?:\d{1,3}(?:[,.]\d{3})+|\d{4,7})", arabic(c["text"])):
                c["text"] = "៛" + c["text"][1:].strip()
            c["money"] = bool(MONEY_TEXT.fullmatch(arabic(c["text"]).strip()))
        if sum(c["money"] for c in r["cells"]) > 1:           # a lone 0 beside a real price: a speck
            r["cells"] = [c for c in r["cells"] if arabic(c["text"]).strip() != "0"]
    return [r["cells"] for r in rows]


def _beside(doc: _Doc, names: dict[str, list[str]]) -> dict:
    """Who and when, on a receipt: the text right after its name in the same row, or "invoice SA01-26" in one text."""
    names = {k: v for k, v in names.items() if k in ("cashier", "receipt_no", "invoice_no", "payment_method")}
    got: dict[str, dict] = {}
    for cells in _rows(doc):
        for a, b in zip(cells, cells[1:] + [None]):
            m = match(a["text"], names, 0.8) if len(_key(a["text"])) >= 4 else None
            if m and b is not None and not match(b["text"], _KEYS["receipt"], 0.95) and re.search(r"[^\W_]", b["text"]):
                v = doc.found(m[0], b["text"], [b["id"]])
                if v:
                    got.setdefault(m[0], v)
                continue
            w = re.match(r"^\s*([^:៖]{3,25}?)\s*[:៖]\s*(\S.*)$", a["text"])
            m = match(w[1], {"cashier": names["cashier"]}, 0.9) if w and "cashier" in names else None
            if m:
                v = doc.found("cashier", w[2], [a["id"]])
                if v:
                    got.setdefault("cashier", v)
                continue
            w = re.match(r"^(\S{4,})\s+\$?(\S*\d\S{3,})$", a["text"].strip())
            m = match(w[1], names, 0.9) if w else None
            if m and m[0] in ("receipt_no", "invoice_no"):
                v = doc.found(m[0], w[2], [a["id"]])
                if v:
                    got.setdefault(m[0], v)
    return got


def _level(rows: list[list[dict]], sums: dict[str, list[str]]) -> list[list[dict]]:
    """On curved paper the amounts of the totals stand up to a line lower than their names. Where names that ask for an
    amount ("Sub-total ($)", "Total:") and amounts come out even but not row by row, they are paired in order."""
    def asks(c):
        return bool(re.search(r"[:៖]\s*$|\((?:\$|៛|usd|khr)\)\s*[:៖]?\s*$|\$\s*$", c["text"], re.I))

    out, i = [], 0
    while i < len(rows):
        j, names, money, torn = i, [], [], False
        while j < len(rows) and j - i < 8:
            n, m = [c for c in rows[j] if not c["money"] and re.search(r"[^\W\d_]{2,}", c["text"])], [c for c in rows[j] if c["money"]]
            if len(n) > 1 or len(m) > 1 or n and not asks(n[0]) or not n and not m or j == i and (m or not match(re.sub(r"\(.*?\)", "", n[0]["text"]), sums, 0.85)):
                break
            names, money, j = names + n, money + m, j + 1
            torn = torn or len(names) > 1 and len(names) > len(money)
            if len(names) == len(money):
                break
        if torn and names and len(names) == len(money):
            out += [[a, b] for a, b in zip(names, money)]
            i = j
        else:
            out.append(rows[i])
            i += 1
    return out


def _slip(doc: _Doc, names: dict[str, list[str]]) -> tuple[dict, list[dict], list[dict]]:
    """Totals and goods of a receipt without a drawn table: "name ... price" on one row, or the name on one row and
    "2 x 1.50   3.00" on the next. Goods end where the first total stands. Also the amounts under the goods whose name
    could not be read."""
    sums = {k: v for k, v in names.items() if k in MONEY or k == "payment_method"}
    totals: dict[str, dict] = {}
    items: list[dict] = []
    above = wait = None
    ended = False
    loose: list[dict] = []

    def put(item, k, text, ids):
        v = doc.found(k, text, ids)
        if v:
            item[k] = v

    page = _rows(doc)
    lone = {a[0]["id"]: b for a, b in zip(page, page[1:]) if a and len(b) == 1 and re.fullmatch(r"\d{1,3}", arabic(b[0]["text"]).strip()) and b[0]["x"] > a[-1]["x"]}
    for cells in _level(page, sums):
        money = [c for c in cells if c["money"] and not (phone(c["text"]) and not currency(c["text"]))]
        words = [c for c in cells if not c["money"] and re.search(r"[^\W\d_]{2,}", c["text"])]
        rest = [c for c in cells if not c["money"] and c not in words]
        label = " ".join(c["text"] for c in words)
        if wait and money and not words and wait not in totals:                # the amount stands under its name
            v = doc.found(wait, money[-1]["text"], [money[-1]["id"]])
            if v:
                totals[wait] = v
                wait, ended = None, ended or bool(items)
                continue
        wait = None
        m = match(re.sub(r"\(?\d+(?:[.,]\d+)?\s*%\)?", "", arabic(label)), sums, 0.85) if label else None
        if not m and len(words) > 1 and money:                # "** Moon Cafe **   សរុប   62,000"
            m = match(words[-1]["text"], {k: v for k, v in sums.items() if k in ("subtotal", "total", "discount")}, 0.95)
        if not m and items and money and 3 <= len(_key(label)) <= 6:          # "ASH", "OTAL": the start or end of the word is lost
            k = _key(label)
            m = next(((f, 0.85) for f in ("total", "received", "change", "subtotal") for n in sums.get(f, []) + (sums.get("payment_method", []) if f == "received" else [])
                      if len(n) <= len(k) + 2 and k in n), None)
        if m:
            name = "received" if m[0] == "payment_method" else m[0]
            if not money and len(cells) > 1 and re.fullmatch(r"\d{1,7}", arabic(cells[-1]["text"]).strip()):
                money = [cells[-1]]                           # "Change   500": beside such a name a plain number is an amount
            if money and name == "total":                     # the same total twice, in riel and in dollars
                c = currency(money[-1]["text"]) or currency(label)
                name = "total_khr" if c and c[0] == "KHR" and not currency(money[-1]["text"]) and doc.cur is None else "total_usd" if c and c[0] == "USD" and doc.cur == "KHR" else "total_khr" if c and c[0] == "KHR" and doc.cur == "USD" else name
            if money and name not in totals:
                v = doc.found(name, money[-1]["text"], [money[-1]["id"]])
                if v:
                    totals[name] = v
                    ended = ended or bool(items) or name in ("subtotal", "total")
            elif not money and m[1] >= 0.95:
                wait = name
            above = None
            continue
        if (ended or items and not words) and money:
            loose += [c for c in money]
        if ended:
            continue
        few = [c for c in cells if words and c not in words and re.fullmatch(r"\d{1,3}", arabic(c["text"]).strip()) and c["x"] > words[-1]["x"]]
        if not money and items and len(few) >= 2:             # "serum   1   10   10": whole prices, which the sums show
            q, u = int(arabic(few[0]["text"])), int(arabic(few[1]["text"]))
            last = few[2] if len(few) > 2 else next(iter(lone.get(cells[0]["id"], [])), None)
            if last is not None and 0 < q * u == int(arabic(last["text"])):
                item, t = {}, arabic(label)
                row = re.match(rf"^\s*({len(items) + 1})[.)]?\s*(?=[^\d\s])", t)
                if row:
                    put(item, "no", row[1], [words[0]["id"]])
                put(item, "name", label[row.end():] if row else label, [c["id"] for c in words])
                for k, c in (("qty", few[0]), ("unit_price", few[1]), ("amount", last)):
                    put(item, k, c["text"], [c["id"]])
                items.append(item)
                above = None
                continue
        if not money:
            number = sum(c.isdigit() for c in arabic(label)) > sum(c.isalpha() for c in label)        # "INV/20250001" names no goods
            above = words if words and not number and not re.search(SEP, label) and not find_date(label) and not phone(label) else None
            continue
        if find_date(" ".join(c["text"] for c in cells)) or re.search(SEP + r"\s*$", label):
            continue
        item: dict = {}
        times = re.search(r"(?<![\d.,])(\d{1,3})\s*(?:[x×*@★]|pcs?\b)|\b[x×]\s*(\d{1,3})(?![\d.,])", arabic(" ".join(c["text"] for c in rest + words)), re.I)
        title = words or above
        if title:
            text = " ".join(c["text"] for c in title)
            stuck = re.match(rf"^\s*({len(items) + 1})(?=[a-z\u1780-\u17b3])", arabic(text))      # "1cleanser"
            row = stuck or re.match(rf"^\s*({len(items) + 1})[.)]?\s+(?=[^\d\s])", arabic(text)) if any(re.fullmatch(r"\d{1,3}", arabic(c["text"]).strip()) for c in rest) or "no" in (items[-1] if items else {}) else stuck
            if row:
                put(item, "no", row[1], [title[0]["id"]])
                text = text[row.end():].strip()
            lead = re.match(r"^\s*(\d{1,2})\s*[x×]?\s+(?=[^\d\s])", arabic(text))
            put(item, "name", re.sub(r"\s*[x×@]\s*\d{1,3}\s*$", "", text[lead.end():] if lead else text), [c["id"] for c in title])
            few = [c for c in rest if re.fullmatch(r"\s*[x×]?\s*\d{1,3}\s*[x×]?\s*", arabic(c["text"]))]
            if few and words and few[0]["x"] < words[0]["x"] and re.fullmatch(rf"\s*{len(items) + 1}\s*", arabic(few[0]["text"])) and (len(few) > 1 or times):
                put(item, "no", few[0]["text"], [few[0]["id"]])                # the number of the row, left of the name
                few = few[1:]
            small = next((c for c in few if re.search("[x×]", c["text"])), few[0] if few else None)
            if small:
                put(item, "qty", small["text"], [small["id"]])
            elif times:
                put(item, "qty", times[1] or times[2], [(rest + words)[0]["id"]])
            elif lead:
                put(item, "qty", lead[1], [title[0]["id"]])
            each = re.search(r"\d\s*[x×*@★]\s*(" + MONEY_TEXT.pattern + r")\s*$", arabic(" ".join(c["text"] for c in rest)), re.I)
            if len(money) > 1:
                n, last = item["qty"]["value"] if "qty" in item else 1, amount(money[-1]["text"], doc.cur)
                each_ = [c for c in money[:-1] if last and abs(n * (amount(c["text"], doc.cur) or 0) - last) < 0.006]      # price, discount, total: the price is the one that fits
                one = each_[0] if each_ else money[0] if len(money) > 2 else money[-2]
                put(item, "unit_price", one["text"], [one["id"]])
            elif each:
                put(item, "unit_price", each[1], [rest[-1]["id"]])
            put(item, "amount", money[-1]["text"], [money[-1]["id"]])
            how = next((h for c in cells if not c["money"] and (h := MEASURE.fullmatch(arabic(c["text"])))), None)
            if how and "qty" not in item:
                ids = [c["id"] for c in cells if not c["money"] and MEASURE.fullmatch(arabic(c["text"]))][:1]
                put(item, "qty", how[1].replace(" ", ""), ids)
                put(item, "unit", how[2], ids)
            if "name" in item and "amount" in item and not NO_GOODS.search(item["name"]["text"]) and not phone(item["name"]["text"]):
                items.append(item)
        elif items and "qty" not in items[-1]:                # the quantity and the price stand under the name and its amount
            q = times or next((re.fullmatch(r"\s*(\d{1,3})()\s*", arabic(c["text"])) for c in rest if re.fullmatch(r"\s*\d{1,3}\s*", arabic(c["text"]))), None)
            if q:
                put(items[-1], "qty", q[1] or q[2], [cells[0]["id"]])
                put(items[-1], "unit_price", money[0]["text"], [money[0]["id"]])
        above = None
    return totals, items, [v for c in loose if (v := doc.found("amount", c["text"], [c["id"]])) and v["value"] > 0]


def _prove(out: dict, items: list[dict], loose: list[dict]) -> None:
    """Names an amount without a readable name when the sums leave no other choice: the goods add up to it, it is the
    total less tax, or the cash less the change. What was read with its name stays, but for a $ read as a 5 or an 8
    ("53.30" for $3.30), when the goods add up to the rest."""
    val = lambda k: out[k]["value"] if k in out and isinstance(out[k]["value"], (int, float)) else None       # noqa: E731
    same = lambda a, b: abs(a - b) <= max(0.006, 0.0005 * abs(b))                                             # noqa: E731
    sums = [i["amount"]["value"] for i in items if "amount" in i]
    goods = sum(sums) if items and len(sums) == len(items) else None
    spare = list(loose)
    for k in ("subtotal", "total"):
        t = arabic(out[k]["text"]).strip() if k in out else ""
        if goods and re.match(r"[58]\d", t) and not same(val(k), goods) and same(amount(t[1:]) or 0, goods):
            out[k] = dict(out[k], value=amount(t[1:]), by="sums")

    def take(name, want):
        got = next((v for v in spare if same(v["value"], want)), None) if name not in out and want else None
        if got:
            out[name] = dict(got, by="sums")
            spare.remove(got)
        return got is not None

    if val("total") and "total_khr" not in out:               # the same in riel, under the total in dollars
        k = next((v for v in spare if (currency(v["text"]) or ("KHR",))[0] == "KHR" and 3900 <= v["value"] / val("total") <= 4250 and v["value"] == int(v["value"])), None)
        if k and (currency(out["total"]["text"]) or ("USD",))[0] == "USD" and (val("total") < 1000 or currency(out["total"]["text"])):
            out["total_khr"] = dict(k, by="sums")
            spare.remove(k)
    if val("total") is None and val("received") is not None and val("change") is not None:
        take("total", val("received") - val("change"))
    if goods is not None and val("total") is None and val("subtotal") is None:
        fits = [v for v in spare if same(v["value"], goods)]
        pair = next(((t, v) for t in spare for v in spare if v is not t and same(goods + t["value"], v["value"]) and t["value"] < 0.25 * goods), None)
        if pair and fits:                                     # goods, tax, total
            for k, v in (("subtotal", fits[0]), ("tax", pair[0]), ("total", pair[1])):
                if k not in out:
                    out[k] = dict(v, by="sums")
                    spare = [x for x in spare if x is not v]
        elif fits:
            take("total", goods)
    if goods is not None and val("total") is not None and not same(goods, val("total")):
        take("subtotal", goods)
    if val("total") is not None and val("subtotal") is not None and "discount" not in out and val("total") > val("subtotal"):
        take("tax", val("total") - val("subtotal"))
    if val("total") is not None:
        if val("change") is not None:
            take("received", val("total") + val("change"))
        if val("received") is not None and val("received") > val("total"):
            take("change", val("received") - val("total"))
        if val("received") is None and val("change") is None:
            pair = [(a, b) for a in spare for b in spare if a is not b and a["value"] > b["value"] and same(a["value"] - b["value"], val("total"))]
            if len({(a["value"], b["value"]) for a, b in pair}) == 1:
                take("received", pair[0][0]["value"])
                take("change", pair[0][1]["value"])




def _lower(doc: _Doc, keys: list[str], fits) -> tuple[str, list[int]] | None:
    """The value to the right of a name, though printed up to a line lower or higher (bills with boxes): the nearest that
    `fits` and that no other text stands between."""
    mid = lambda b: (b[1] + b[3]) / 2                                             # noqa: E731
    for i, x in doc.lines.items():
        ps = [p for p in _parts(x["text"]) if len(p) >= 5]
        if not ps or max(SequenceMatcher(None, p, n).ratio() for p in ps for n in keys) < 0.9:
            continue
        a = doc.boxes[i]
        h = a[3] - a[1]
        near = [(abs(mid(doc.boxes[j]) - mid(a)), j) for j, y in doc.lines.items() if j != i and doc.boxes[j][0] > a[2] and abs(mid(doc.boxes[j]) - mid(a)) < 1.1 * h and fits(y["text"])]
        if near:
            j = min(near)[1]
            return doc.lines[j]["text"], [j]
    return None


def _payable(doc: _Doc, out: dict, facts: list[dict]) -> None:
    """A bill may show a sum called "total" and, further down, what has to be paid: the second is the total."""
    keys = [_key(n) for n in PAYABLE]
    hits = [(f["value"], f["lines"]) for f in facts if max(SequenceMatcher(None, p, n).ratio() for p in _parts(f["key"]) or [""] for n in keys) >= 0.9]
    for cells in _rows(doc):
        for a, b in zip(cells, cells[1:]):
            if b["money"] and not a["money"] and max(SequenceMatcher(None, p, n).ratio() for p in _parts(a["text"]) or [""] for n in keys) >= 0.9:
                hits.append((b["text"], [b["id"]]))
    low = _lower(doc, [n for n in keys if len(n) >= 8], lambda t: bool(MONEY_TEXT.fullmatch(arabic(t).strip())))
    for text, ids in hits + ([low] if low else []):
        v = doc.found("total", text, ids) if re.search(r"\d", arabic(text)) else None
        c = currency(text)
        if not v or not v["value"] or c and doc.cur in ("USD", "KHR") and c[0] != doc.cur:
            continue
        old = out.get("total")
        if old and (old["value"] != v["value"] or "discount" in out and not set(old["lines"]) & set(ids)):
            out.setdefault("subtotal", old)
        out["total"] = v
        return


def _meter(doc: _Doc, facts: list[dict]) -> list[dict]:
    """A bill for what was used: a row of numbers only, where one times the next is an amount on the page."""
    sums = {amount(x["text"], doc.cur): i for i, x in doc.lines.items() if amount_like(x["text"]) and amount(x["text"], doc.cur)}
    for cells in _rows(doc):
        nums = [c for c in cells if re.fullmatch(r"[\d.,\s]+[$៛฿]?", arabic(c["text"]).strip()) and re.search(r"\d", arabic(c["text"]))]
        for a, b in zip(nums, nums[1:]):
            q, p = amount(a["text"], doc.cur), amount(b["text"], doc.cur)
            if q and p and q > 1 and p > 1 and nums.index(b) >= 2 and round(q * p, 2) in sums:
                i = sums[round(q * p, 2)]
                return [{"qty": doc.found("qty", a["text"], [a["id"]], q), "unit_price": doc.found("unit_price", b["text"], [b["id"]]),
                         "amount": doc.found("amount", doc.lines[i]["text"], [i])}]
    return []


def _finish(doc: _Doc, items: list[dict], rows: list[dict], names: dict, paid: tuple = ()) -> None:
    """Goods from a table: what its columns did not give, from the same row of the page; a name that goes on in the
    next line; a quantity that the price and the amount contradict."""
    page = _rows(doc)
    at = {c["id"]: n for n, r in enumerate(page) for c in r}
    for it in items:
        twin = next((r for r in rows if r is not it and "amount" in r and "amount" in it and set(r["amount"]["lines"]) & set(it["amount"]["lines"])), None)
        for k in ("no", "qty", "unit_price") if twin else ():
            if k not in it and k in twin and twin[k]["lines"] != it.get("name", {}).get("lines"):
                it[k] = twin[k]
        if all(k in it for k in ("unit_price", "amount")) and it["unit_price"]["value"] and re.fullmatch(r"\$\s?\d{3,5}", arabic(it["amount"]["text"]).strip()) \
                and any(abs(it["amount"]["value"] / 100 - n * it["unit_price"]["value"]) < 0.006 for n in range(1, 21)):
            it["amount"] = dict(it["amount"], value=it["amount"]["value"] / 100, by="sums")       # "$240" for $2.40
        if all(k in it for k in ("qty", "unit_price", "amount")) and it["unit_price"]["value"] and it["qty"]["lines"] != it["amount"]["lines"]:
            n = it["amount"]["value"] / it["unit_price"]["value"]
            sure = min(it["unit_price"]["confidence"] or 0, it["amount"]["confidence"] or 0)
            stuck = str(it["qty"]["value"]).startswith(str(round(n)))         # "3" and a speck read as 32
            if it["qty"]["value"] != round(n) and abs(n - round(n)) < 0.002 and 1 <= n < 100 and ((it["qty"]["confidence"] or 0) < sure or stuck):
                it["qty"] = dict(it["qty"], value=int(round(n)), by="sums")
        if all(k in it for k in ("qty", "unit_price", "amount")) and it["qty"]["value"] == 1 and it["unit_price"]["value"] != it["amount"]["value"] and len(items) == 1 \
                and (it["unit_price"]["confidence"] or 0) <= (it["amount"]["confidence"] or 0) and it["amount"]["value"] in paid and it["unit_price"]["value"] not in paid:
            it["unit_price"] = dict(it["unit_price"], value=it["amount"]["value"], by="sums")
        if "unit_price" in it and "amount" in it:             # "1 8.99" read as 18.99: the quantity stands in front of the price
            t, a = arabic(it["unit_price"]["text"]).strip(), arabic(it["amount"]["text"]).strip()
            m = re.fullmatch(r"(\d{1,2})\s*" + re.escape(a), t) if it["amount"]["value"] else None
            if m and m[1] == "1" and ("qty" not in it or it["qty"]["lines"] == it.get("name", {}).get("lines") or "no" not in it):
                one = it["unit_price"]
                it["unit_price"] = dict(one, value=it["amount"]["value"], by="sums")
                it["qty"] = dict(one, value=1, text="1", by="sums")
        name = it.get("name")
        if not name:
            continue
        own = [i for i in name["lines"] if i in doc.lines and name["text"][-12:] in doc.lines[i]["text"]]
        if not own:
            continue
        for k in range(2):
            i = own[0] if k == 0 else name["lines"][-1]
            nxt = page[at[i] + 1] if i in at and at[i] + 1 < len(page) else []
            a = doc.boxes[i]
            if len(nxt) != 1 or nxt[0]["money"] or not re.search(r"[^\W\d_]{2,}", nxt[0]["text"]) or re.search(SEP, nxt[0]["text"]):
                break
            b, h, t = doc.boxes[nxt[0]["id"]], a[3] - a[1], nxt[0]["text"]
            if abs(b[0] - a[0]) > 0.6 * h or b[1] - a[3] > 0.8 * h or re.match(r"\s*[-–—•*+(\"]", t) or match(t, names, 0.85) or any(nxt[0]["id"] in v["lines"] for j in items for v in j.values()):
                break
            name = it["name"] = doc.found("name", name["text"] + " " + t, [n for n in name["lines"] if n != nxt[0]["id"]] + [nxt[0]["id"]])


def _heads(doc: _Doc) -> list[dict]:
    """Header blocks that name somebody: not the kingdom's lines, a number, a date or an address."""
    out = []
    for k, b in enumerate(doc.blocks):
        if b["kind"] != "header" or KINGDOM.search(b["text"]):
            continue
        ls = [x for x in b["lines"] if sum(c.isalnum() for c in x["text"]) > 2 and (x.get("confidence") is None or x["confidence"] >= 0.2) and not re.search(SEP, x["text"]) and not find_date(x["text"]) and not LUNAR.search(x["text"])
              and not re.match(r"^\s*(?:លេខ|no\b|ref)", x["text"], re.I) and not phone(x["text"]) and not re.match("\\s*(?:ទូរ?ស័ព្ទ|tel\\b|phone)", x["text"], re.I)]
        if ls:
            out.append({"k": k, "lines": ls})
    return out


def _joined(ls: list[dict]) -> tuple[str, list[int]]:
    return " ".join(x["text"] for x in ls), [x["id"] for x in ls]


def _put(out: dict, doc: _Doc, name: str, text: str, lines: list[int], value=None) -> None:
    if name not in out:
        v = doc.found(name, text, lines, value)
        if v:
            out[name] = v


def _shop(doc: _Doc, out: dict, who: str) -> None:
    """Name, address and phone of the shop or seller: the page's header and the text under it."""
    heads = _heads(doc)
    if heads:
        ls = heads[0]["lines"]
        nxt = heads[1] if len(heads) > 1 and heads[1]["k"] == heads[0]["k"] + 1 else None
        if nxt and len(ls) == 1 and len(nxt["lines"]) == 1 and bool(re.search("[\u1780-\u17ff]", ls[0]["text"])) != bool(re.search("[\u1780-\u17ff]", nxt["lines"][0]["text"])):
            ls = ls + nxt["lines"]
        _put(out, doc, f"{who}_name", *_joined(ls))
    else:
        for b in doc.blocks[:4]:
            if b["lines"] and b["kind"] not in ("fields", "table") and not PLACE.search(b["lines"][0]["text"]) and not re.search(SEP, b["lines"][0]["text"]) \
                    and sum(c.isalpha() for c in b["lines"][0]["text"]) > 2 and (b["lines"][0].get("confidence") is None or b["lines"][0]["confidence"] >= 0.2) and not match(b["lines"][0]["text"], {"paper": [_key(w) for w in PAPERS]}, 0.85) \
                    and not re.search(r"(?i)\b(?:receipt|invoice)\s*$", b["lines"][0]["text"]):
                _put(out, doc, f"{who}_name", b["lines"][0]["text"], [b["lines"][0]["id"]])
                break
    ls = [x for b in doc.blocks if b["kind"] not in ("fields", "table") for x in b["lines"]]
    many = [len(PLACE.findall(x["text"])) for x in ls]
    for i, x in enumerate(ls):
        if many[i] < 2 and not (many[i] and i + 1 < len(ls) and many[i + 1] >= 2 and re.search(r"[\d០-៩]", x["text"])):
            continue
        end = i
        while end + 1 < len(ls) and end - i < 3 and not re.search(SEP, ls[end + 1]["text"]) and not phone(ls[end + 1]["text"]):
            a, b = doc.boxes[ls[end]["id"]], doc.boxes[ls[end + 1]["id"]]
            same = any(x["id"] == ls[end]["id"] for c in doc.blocks for x in c["lines"] if any(y["id"] == ls[end + 1]["id"] for y in c["lines"]))
            if not (same or many[end + 1] and -0.5 < (b[1] - a[3]) / max(1.0, a[3] - a[1]) < 1.0):
                break
            end += 1
        text, ids = _joined(ls[i: end + 1])
        text = re.sub(rf"^\s*(?:អាសយដ្ឋាន|address)\s*{SEP}?\s*", "", text, flags=re.I)
        _put(out, doc, f"{who}_address", text, ids)
        break


def _longer(doc: _Doc, out: dict) -> None:
    """A receipt's address over several rows, each of which may have been found in parts."""
    a = out.get("shop_address")
    if not a or not a["lines"]:
        return
    rows = _rows(doc)
    k = next((n for n, r in enumerate(rows) if any(c["id"] == a["lines"][0] for c in r)), None)
    if k is None:
        return
    text, ids = "", []
    for n, r in enumerate(rows[k: k + 4]):
        t = " ".join(c["text"] for c in r)
        if n and (re.search(SEP + r"|\([A-Z]{3}\)", t) or phone(t) or find_date(t) or not PLACE.search(t) or match(t, _KEYS["receipt"], 0.85)):
            break
        text, ids = (text + " " + t).strip(), ids + [c["id"] for c in r]
    text = re.sub(rf"^\s*(?:អាសយដ្ឋាន|ទីតាំង|address|location)\s*{SEP}?\s*", "", text, flags=re.I)
    if len(text) > len(a["text"]) + 5 and SequenceMatcher(None, a["text"][:20], text[:20]).ratio() > 0.8:
        v = doc.found("shop_address", text, ids)
        if v:
            out["shop_address"] = v


def _letter(doc: _Doc, out: dict, sign: tuple[str, str], date: str, place: str | None, lunar: str | None) -> None:
    """What stands at the foot of letters and certificates: place and date, who signs, copies."""
    hits = []
    for k, b in enumerate(doc.blocks):
        if b["kind"] in ("header", "footer") or b["kind"] in ("paragraph", "heading") and len(b["lines"]) <= 2 and k > 0.5 * len(doc.blocks) and re.search("ថ្ងៃ|\\d", b["text"]):
            skip = None
            for x, nx in zip(b["lines"], b["lines"][1:] + [None]):
                if x["id"] == skip:
                    continue
                if lunar and LUNAR.search(x["text"]) and re.search("កើត|រោច", x["text"]):
                    more = nx is not None and re.match("\\s*(?:ឆ្នាំ|ព\\.?\\s*ស)", nx["text"])
                    skip = nx["id"] if more else None
                    _put(out, doc, lunar, x["text"] + (" " + nx["text"] if more else ""), [x["id"]] + ([nx["id"]] if more else []))
                    continue
                if nx is not None and re.search("ថ្ងៃ", x["text"]) and not find_date(x["text"]) and find_date(x["text"] + " " + nx["text"]):
                    x = {**x, "text": x["text"] + " " + nx["text"]}
                d = find_date(x["text"])
                if d and not re.search("ចុះ\\s*ថ្ងៃ", x["text"]):
                    hits.append((k, b, x, d))
    after = -1
    if hits:
        k, b, x, d = next((h for h in reversed(hits) if PLACE.search(h[2]["text"][: h[3][1]]) or re.search("ធ្វើ\\s*នៅ", h[2]["text"])), hits[-1])
        s = x["text"][d[1]: d[2]]
        _put(out, doc, date, s, [x["id"]], d[0])
        before = re.sub("^\\s*(?:ធ្វើនៅ|ធ្វើ\\s*នៅ|issued\\s+(?:on|at|in)|given\\s+(?:on|at)|at|on)\\s*", "", x["text"][: d[1]], flags=re.I).strip(" ,.:៖-")
        if place and len(before) > 3:
            _put(out, doc, place, re.split("\\s*ថ្ងៃ|[:៖]", before)[0], [x["id"]])
        after = (k, x["id"]) if b["kind"] == "footer" else -1
    # the signer: the lines under the date in its own column; the first is the office, the last the name
    feet = []
    marks = [k for k, b in enumerate(doc.blocks) if b.get("label") in ("signature", "stamp")]
    for k, b in enumerate(doc.blocks):
        if b["kind"] != "footer" and not (b["kind"] in ("paragraph", "heading") and len(b["lines"]) <= 2 and marks and abs(k - marks[-1]) <= 2 and b.get("label") not in ("signature", "stamp", "figure", "picture")):
            continue
        for x in b["lines"]:
            t = x["text"]
            if (find_date(t) or LUNAR.search(t) or CLOSING.search(t) or re.search(SEP + r"|@|www\.|\w\.(?:com|kh|org|me|net)\b|[a-z]/[a-z]|…|^\s*[-–•]|។\s*$|^\s*(?:ខែ|ឆ្នាំ|ទំព័រ|ថ្ងៃ)", t) or phone(t) or len(PLACE.findall(t)) >= 2
                    or re.fullmatch(r"[\s\d០-៩/\\.\-]+", t) or not 3 <= len(t.strip()) <= 60):
                continue
            if "copies_to" in out and x["id"] in out["copies_to"]["lines"]:
                continue
            feet.append(x)
    mid = lambda i: (doc.boxes[i][0] + doc.boxes[i][2]) / 2                       # noqa: E731
    if after != -1:
        dx, dy = mid(after[1]), doc.boxes[after[1]][1]
        under = [x for x in feet if doc.boxes[x["id"]][1] > dy and abs(mid(x["id"]) - dx) < 0.22 * doc.size[0]]
        feet = under or [x for x in feet if doc.boxes[x["id"]][1] > dy] or feet
    elif feet and not marks:                                  # neither a date nor a signature: nobody signs this page
        feet = []
    elif feet:                                                # no date here: the column furthest to the right
        dx = max(mid(x["id"]) for x in feet)
        feet = [x for x in feet if abs(mid(x["id"]) - dx) < 0.22 * doc.size[0]]
    if feet:
        feet.sort(key=lambda x: doc.boxes[x["id"]][1])
        title, name = feet[:-1], feet[-1]
        if title:
            home = next((b for b in doc.blocks if any(x["id"] == title[0]["id"] for x in b["lines"])), {"lines": []})
            same = [x for x in title if any(x["id"] == y["id"] for y in home["lines"])]
            _put(out, doc, sign[0], *_joined(title[:2] if len(title) > 1 and title[0]["text"].startswith("ជ.") else same))
            _put(out, doc, sign[1], name["text"], [name["id"]])
        else:
            _put(out, doc, sign[1 if re.search("^\\s*(?:លោក|ឯកឧត្តម|អ្នកស្រី|mr|ms|dr)", name["text"], re.I) else 0], name["text"], [name["id"]])


KIND_OF = {"text": "text", "number": "amount", "date": "date", "time": "time", "phone": "x_phone", "list": "references"}


def custom(page, schema: dict) -> dict:
    """Your own list of fields, for any kind of document:

        {"fields": {"room": {"names": ["បន្ទប់", "Room"], "type": "text"}, "price": {"names": ["តម្លៃ"], "type": "number"}}}

    names: how the field is written on the page (nearly the same letters count too); without them, its own name with
    spaces for underscores. type: text (default), number, date, time, phone or list. The answer has exactly these fields;
    one that is not on the page is null and named in `missing`."""
    want = schema.get("fields") if isinstance(schema, dict) else None
    if not isinstance(want, dict) or not want:
        raise ValueError('the schema needs {"fields": {name: {"names": [...], "type": "text"}}}')
    names, kinds = {}, {}
    for f, v in want.items():
        v = v if isinstance(v, dict) else {"names": v}
        ns = v.get("names") or [f.replace("_", " ")]
        names[f] = [k for n in ([ns] if isinstance(ns, str) else ns) if (k := _key(str(n)))]
        kinds[f] = v.get("type", "text")
        if kinds[f] not in KIND_OF:
            raise ValueError(f"field {f!r}: type {kinds[f]!r} is not one of {', '.join(KIND_OF)}")
        if not names[f]:
            raise ValueError(f"field {f!r} has no name with letters in it")
    doc = _Doc(page)
    found: dict[str, tuple[float, dict]] = {}

    def offer(key: str, text: str, lines: list[int]) -> None:
        m = match(key, names, 0.82)
        if not m or m[0] in found and found[m[0]][0] >= m[1]:
            return
        value = [t.strip(" -–•") for t in text.split("\n") if t.strip(" -–•")] if kinds[m[0]] == "list" else None
        v = doc.found(KIND_OF[kinds[m[0]]], text, lines, value)
        if v:
            found[m[0]] = (m[1], v)

    for f in doc.facts("other", [n for v in want.values() if isinstance(v, dict) for n in ([v["names"]] if isinstance(v.get("names"), str) else v.get("names") or [])] or None):
        offer(f["key"], f["value"], f["lines"])
    for cells in _rows(doc):                                  # the text right after the name in the same row
        for a, b in zip(cells, cells[1:]):
            m = match(a["text"], names, 0.82)
            if m and len(_key(a["text"])) < 1.4 * max(len(n) for n in names[m[0]]) and not match(b["text"], names, 0.95):
                offer(a["text"], b["text"], [b["id"]])
    return {"schema": SCHEMA, "doc_type": "custom", "fields": {f: found[f][1] if f in found else None for f in want},
            "missing": [f for f in want if f not in found]}


def extract(page, doc_type: str | None = None) -> dict:
    """The page's fields. `page`: a Page read with layout=True, or its to_dict(). doc_type: one of NAMES, or None to
    find out from the page."""
    doc = _Doc(page)
    kind, sure = (doc_type, 1.0) if doc_type else doc.kind()
    if kind not in NAMES and kind != "other":
        raise ValueError(f"doc_type {kind!r}: one of {', '.join(NAMES)} or other")
    facts = doc.facts(kind)
    out: dict[str, dict] = {}
    items: list[dict] = []
    used: set[int] = set()
    taken: set[int] = set()
    if kind != "other":
        names = _KEYS[kind]
        if kind in ("receipt", "invoice"):
            items, used = _items(doc, kind)
            totals, rows, loose = _slip(doc, names)
            sums = [totals[k]["value"] for k in ("subtotal", "total") if k in totals]
            add = lambda rs: round(sum(r["amount"]["value"] for r in rs if "amount" in r), 2)     # noqa: E731
            holds = lambda rs: sum(all(k in r for k in ("qty", "unit_price", "amount")) and abs(r["qty"]["value"] * r["unit_price"]["value"] - r["amount"]["value"]) < 0.006 for r in rs)     # noqa: E731
            if rows and (not items or add(rows) in sums and add(items) not in sums                          # the table's columns ran into each other
                         or len(rows) >= len(items) and holds(rows) > holds(items) and add(items) not in sums):
                items = rows
                used = {i for r in rows for v in r.values() for i in v["lines"]}
            items = items or _meter(doc, facts)
            _finish(doc, items, rows, names, tuple(out[k]["value"] for k in ("subtotal", "total") if k in out))
            used |= {i for r in items for v in r.values() for i in v["lines"]}
            out.update(totals)
            _payable(doc, out, facts)
            out.update(_beside(doc, names))
        ranked = []
        buyer = None
        for n, f in enumerate(facts):
            m = match(f["key"], names)
            if m:
                name = m[0]
                if name == "total" and currency(f["key"]) and currency(f["key"])[0] == "KHR":
                    name = "total_khr"
                if name == "buyer_name" and buyer is None and value_of(name, f["value"]):
                    buyer = f
                ranked.append([n, f, name, m[1]])
        who = "shop" if kind == "receipt" else "seller"
        for r in ranked:
            n, f, name, s = r
            if kind == "invoice" and name in ("seller_phone", "seller_address") and buyer is not None:
                a, b = f["at"], buyer["at"]                   # under the customer's name: the customer's
                if 0 < a[1] - b[1] < 9 * max(1.0, b[3] - b[1]) and abs(a[0] - b[0]) < 0.2 * doc.size[0]:
                    r[2] = name.replace("seller", "buyer")
        for n, f, name, s in sorted(ranked, key=lambda r: (-round(r[3], 1), r[0])):
            if set(f["lines"]) & used and name not in ("total", "total_khr", "currency"):
                continue
            if kind in ("receipt", "invoice") and name in MONEY and name in out:
                continue
            if name == "tax" and re.search(r"t[il1]n|7in|number|លេខ|[A-Z]\d{3}[\s-]", f["key"] + " " + f["value"], re.I) and not currency(f["value"]):
                continue
            value = f["value"]
            if name in LISTS:
                parts = [re.sub(r"^\s*[-–•*]\s*|^\s*[\d០-៩]{1,2}[.)]\s*", "", t).strip() for t in value.split("\n")]
                lines = list(f["lines"])
                k = f["block"]
                while k + 1 < len(doc.blocks) and (doc.blocks[k + 1]["kind"] == "list_item" or re.match(r"^\s*[-–•]", doc.blocks[k + 1]["text"])) and len(parts) < 9:
                    k += 1
                    for x in doc.blocks[k]["lines"]:
                        parts.append(re.sub(r"^\s*[-–•*]\s*|^\s*[\d០-៩]{1,2}[.)]\s*", "", x["text"]).strip())
                        lines.append(x["id"])
                parts = [p for p in parts if any(c.isalnum() for c in p)]
                _put(out, doc, name, "\n".join(parts), lines, parts)
            elif name == "date" or name in DATES:
                _put(out, doc, name, value, f["lines"])
                value = re.sub(r"(?<![\d.])(\d{2})\.(\d{2})[.:](\d{2})(?![\d.])", lambda m: m[0] if find_date(m[0]) and not find_date(value.replace(m[0], "")) else f"{m[1]}:{m[2]}:{m[3]}", value)
                t = find_time(value[(find_date(value) or (0, 0, 0))[2]:]) if kind == "receipt" and find_date(value) else None
                if t is None and kind == "receipt" and find_date(value):
                    t = find_time(value[: find_date(value)[1]])      # "20:33 16 Dec 26"
                if t is None and kind == "receipt" and find_date(value):
                    m = re.match(r"^\D{0,4}([01]\d|2[0-3])([0-5]\d)\D*$", arabic(value)[find_date(value)[2]:])     # the colon was not read
                    t = (f"{m[1]}:{m[2]}", 0, 0) if m else None
                if t:
                    _put(out, doc, "time", value, f["lines"], t[0])
            else:
                _put(out, doc, name, value, f["lines"])
            if name in out:
                taken.add(n)
        _rest(doc, kind, out, who)
    if kind in ("receipt", "invoice"):
        _prove(out, items, loose)
    for n, f in enumerate(facts):
        if n in taken:
            continue
        if any(set(f["lines"]) & set(v["lines"]) for v in out.values()) or set(f["lines"]) & used:
            taken.add(n)
    other = []
    for n, f in enumerate(facts):
        v = doc.found("text", f["value"], f["lines"]) if n not in taken and any(c.isalnum() for c in f["key"]) and len(f["key"]) <= 60 else None
        if v:
            other.append({"key": f["key"], **v})
    order = list(FIELDS.get(kind, ()))
    return {"schema": SCHEMA, "doc_type": kind, "doc_type_confidence": sure,
            "fields": {k: out[k] for k in order if k in out}, "items": items, "other": other, "checks": checks(out, items)}


def _rest(doc: _Doc, kind: str, out: dict, who: str) -> None:
    """Fields without a printed name: found by where they stand and what they look like."""
    titles = [b for b in doc.blocks if b["kind"] == "title"]
    heads = _heads(doc)
    if kind in ("receipt", "invoice"):
        _shop(doc, out, who)
        if kind == "receipt":
            _longer(doc, out)
        if "total" not in out and "subtotal" in out and "tax" not in out and "discount" not in out:
            out["total"] = out["subtotal"]
        for src in ("total", "subtotal"):
            if src in out and "currency" not in out:
                c = currency(out[src]["text"])
                if c:
                    out["currency"] = doc.found("currency", c[1], out[src]["lines"], c[0])
        if "currency" not in out and "total" in out:          # "Grand total (USD)", "Balance due $"
            for cells in _rows(doc):
                c = [currency(a["text"]) for a, b in zip(cells, cells[1:]) if b["id"] in out["total"]["lines"] and match(re.sub(r"\(.*?\)|\$", "", a["text"]), {"total": _KEYS[kind]["total"]}, 0.85)]
                if c and c[0]:
                    out["currency"] = doc.found("currency", c[0][1], out["total"]["lines"], c[0][0])
                    break
        if "currency" not in out and "total" in out:
            i = next((a["id"] for cells in _rows(doc) for a, b in zip(cells, cells[1:]) if b["money"] and a["text"].strip() in ("s", "S", "$") and re.search(r"[.,]\d{2}$", arabic(b["text"]).strip())), None)
            if i is not None:
                out["currency"] = doc.found("currency", "$", [i], "USD")
        if "currency" not in out:
            c = [currency(x["text"]) for x in doc.lines.values() if amount_like(x["text"])]
            c = [x for x in c if x]
            if c:
                code = max({x[0] for x in c}, key=[x[0] for x in c].count)
                i, x = next((i, x) for i, x in doc.lines.items() if amount_like(x["text"]) and (currency(x["text"]) or ("",))[0] == code)
                out["currency"] = doc.found("currency", currency(x["text"])[1], [i], code)
        if kind == "invoice" and "due_date" not in out:
            low = _lower(doc, _KEYS["invoice"]["due_date"], lambda t: bool(find_date(t)))
            if low:
                _put(out, doc, "due_date", *low)
        number = "receipt_no" if kind == "receipt" else "invoice_no"
        if number not in out:                                 # "INV/20250001", without a name
            i = next((i for i, x in doc.lines.items() if re.fullmatch(r"\W*inv\s?[/#\-.]?\s?[\w/\-]*\d{4,}\W*", x["text"], re.I)), None)
            if i is not None:
                _put(out, doc, number, doc.lines[i]["text"], [i])
        if number not in out:
            for i, x in doc.lines.items():
                m = re.search(r"(?:វិក្កយប\S{1,4}?|\binv(?:oice)?)\s*(?:no\.?|#)?\s*[:៖ៈ.]?\s*(\$?[A-Z]{0,4}[\dO]{1,8}(?:[-/:][\dA-Z]{1,12})+|[A-Z]{1,4}\d{5,})\s*$", arabic(x["text"]), re.I)
                if m and sum(c.isdigit() for c in m[1]) >= 4 and not find_date(m[1]):
                    _put(out, doc, number, re.sub(r"^\$(?=[A-Z])", "S", m[1]), [i])       # "$A01" for SA01
                    break
        if number not in out and kind == "receipt":
            for i, x in doc.lines.items():
                m = re.match(r"^\s*ID\s*#?\s*:\s*(\d{4,})\s*$", arabic(x["text"]))
                if m:
                    _put(out, doc, number, m[1], [i])
                    break
        if "cashier" in out and re.match(r"\s*(?:លេខ|តុ|table|អតិថិជន|customer|កាលប)", out["cashier"]["text"], re.I):
            del out["cashier"]
        if "cashier" in out and (match(out["cashier"]["text"], _COLS, 0.9) or SequenceMatcher(None, _key(out["cashier"]["text"]), _key("លេខតុ")).ratio() > 0.55):
            del out["cashier"]
        if kind == "receipt" and "cashier" not in out:
            for i, x in doc.lines.items():
                if _key(x["text"]) in _KEYS["receipt"]["cashier"]:
                    a = doc.boxes[i]
                    under = [(doc.boxes[j][1], j) for j, y in doc.lines.items() if doc.boxes[j][1] > a[1] + 0.5 * (a[3] - a[1])
                             and abs(doc.boxes[j][0] + doc.boxes[j][2] - a[0] - a[2]) < 0.24 * doc.size[0] and len(y["text"].strip()) > 3]
                    if under and min(under)[0] - a[3] < 1.5 * (a[3] - a[1]):
                        _put(out, doc, "cashier", doc.lines[min(under)[1]]["text"], [min(under)[1]])
        if kind == "invoice" and "buyer_name" in out:
            k = next((k for k, b in enumerate(doc.blocks) if any(x["id"] in out["buyer_name"]["lines"] for x in b["lines"])
                      or b["kind"] == "fields" and any(p.get("value_line") in out["buyer_name"]["lines"] or set(p.get("value_lines") or []) & set(out["buyer_name"]["lines"]) for p in b["pairs"])), None)
            for b in doc.blocks[k: k + 3] if k is not None else ():
                ls = [x for x in b["lines"] if x["id"] not in out["buyer_name"]["lines"] and x["id"] not in out.get("seller_address", {}).get("lines", [])]
                if b["kind"] == "paragraph" and ls and len(PLACE.findall(b["text"])) >= 2:
                    ls = [x for x in ls if not phone(x["text"]) and not re.search("ទូរស័ព្ទ|tel|phone", x["text"], re.I)]
                    _put(out, doc, "buyer_address", *_joined(ls))
        if "date" not in out:
            for i, x in doc.lines.items():
                d = find_date(x["text"])
                if d and i not in out.get("due_date", {}).get("lines", []):
                    _put(out, doc, "date", x["text"][d[1]: d[2]], [i], d[0])
                    break
        if kind == "receipt" and "time" not in out:
            for i, x in doc.lines.items():
                d = find_date(x["text"])
                m = re.match(r"\s*([01]\d|2[0-3])\.([0-5]\d)\.[0-5]\d\s*$", arabic(x["text"])[d[2]:]) if d else None
                if m:
                    _put(out, doc, "time", m[0].strip(), [i], f"{m[1]}:{m[2]}")
                    break
                t = find_time(x["text"]) or find_time(re.sub(r"^\D+:", " ", x["text"]))
                x = x if find_time(x["text"]) else dict(x, text=re.sub(r"^\D+:", " ", x["text"]))
                if t and re.search(r":", arabic(x["text"])[t[1]: t[2]]):
                    _put(out, doc, "time", x["text"][t[1]: t[2]], [i], t[0])
                    break
        if f"{who}_phone" not in out:
            for b in doc.blocks[:8]:
                for x in b["lines"]:
                    if phone(x["text"]) and x["id"] not in out.get("buyer_phone", {}).get("lines", []) and not find_date(x["text"]):
                        _put(out, doc, f"{who}_phone", phone(x["text"]), [x["id"]])
        return
    title = {"application_form": "form_title", "certificate": "title"}.get(kind)
    if title and titles:
        t = titles[0]["lines"] + (titles[1]["lines"] if kind == "application_form" and len(titles) > 1 and len(titles[0]["lines"]) == 1 else [])
        more = doc.blocks[doc.blocks.index(titles[0]) + 1] if kind == "application_form" and len(t) == 2 and doc.blocks.index(titles[0]) + 1 < len(doc.blocks) else None
        if more is not None and more["kind"] == "title" and len(more["lines"]) == 1 and len(more["text"]) <= 30 and re.match(r"[A-Z]", more["text"]) and re.search("[A-Z]{4}", t[-1]["text"]) and t is not more["lines"]:
            t = t + [x for x in more["lines"] if x not in t]
        _put(out, doc, title, *_joined(t))
    if kind == "application_form" and title not in out:       # no title found: the line that says what the form is
        x = next((x for b in doc.blocks[:10] for x in b["lines"] if any(w in x["text"].lower() for w in KINDS[kind][0]) and len(x["text"]) < 70), None)
        if x:
            _put(out, doc, title, x["text"], [x["id"]])
    owner = {"application_form": "organisation", "certificate": "issuer", "official_letter": "issuer"}[kind]
    if heads:
        ls = heads[0]["lines"]
        if len(heads) > 1 and heads[1]["k"] == heads[0]["k"] + 1 and len(ls) == 1 and bool(re.search("[\u1780-\u17ff]", ls[0]["text"])) != bool(re.search("[\u1780-\u17ff]", heads[1]["lines"][0]["text"])):
            ls = ls + heads[1]["lines"]
        _put(out, doc, owner, *_joined(ls))
    number = {"application_form": "form_no", "certificate": "certificate_no", "official_letter": "ref_no"}[kind]
    if number not in out:                                     # "លេខ F-02288", without a colon
        for b in doc.blocks:
            for x in b["lines"]:
                m = re.match(r"^\s*(?:លេខ|no\.?\s|ref\.?\s)\s*[:៖]?\s*(?=.{0,8}[\d០-៩])(.{2,30})$", x["text"], re.I)
                if m and b["kind"] in ("header", "paragraph", "footer", "title"):
                    _put(out, doc, number, m[1], [x["id"]])
    if kind == "application_form":
        if "organisation" not in out:
            for b in doc.blocks:
                m = re.match("^\\s*(?:(?:សូម)?\\s*(?:គោរព)?\\s*ជូន)?\\s*(?:លោក|ឯកឧត្តម)[\\s/]*(?:លោកស្រី)?\\s*(?:ប្រធាន|នាយក|អគ្គនាយក|អភិបាល)\\s*(\\S.{3,})$", b["text"]) if b["kind"] in ("heading", "paragraph") else None
                if m and len(b["lines"]) <= 2:
                    _put(out, doc, "organisation", m[1], [x["id"] for x in b["lines"]])
                    break
        for b in reversed(doc.blocks):
            if "submit_date" in out:
                break
            if b["kind"] in ("footer", "paragraph", "header"):
                for x in b["lines"]:
                    d = find_date(x["text"])
                    if d and not LUNAR.search(x["text"][: d[1]]):
                        _put(out, doc, "submit_date", x["text"][d[1]: d[2]], [x["id"]], d[0])
        return
    if kind == "official_letter":
        if "recipient" not in out:
            for b in doc.blocks:
                m = re.match(r"^\s*(?:សូម\s*)?(?:គោរព\s*)?ជូន\s+(.{4,120})$", b["text"]) if b["kind"] != "footer" else None
                if m:
                    _put(out, doc, "recipient", m[1], [x["id"] for x in b["lines"]])
                    break
        if "subject" not in out and titles:
            for b in doc.blocks:
                m = re.search("ស្តីពី\\s*(.+)$", b["text"]) if b["kind"] in ("title", "heading", "paragraph") else None
                if m and (len(b["lines"]) <= 2 or b["kind"] == "title"):
                    _put(out, doc, "subject", m[1], [x["id"] for x in b["lines"]])
            kinds = KINDS["official_letter"][0]
            rest = [b for b in titles if not any(w in b["text"].lower() for w in kinds)]
            if "subject" not in out and rest:
                _put(out, doc, "subject", *_joined(rest[0]["lines"]))
        seen = [b for b in doc.blocks if b["lines"] and re.match("^\\s*[-–•]?\\s*(?:បានឃើញ|យោង)", b["text"])]
        if "references" not in out and seen:
            out["references"] = doc.found("references", "\n".join(re.sub(r"^\s*[-–•]\s*", "", b["text"]) for b in seen), [x["id"] for b in seen for x in b["lines"]],
                                          [re.sub(r"^\s*[-–•]\s*", "", b["text"]) for b in seen])
        _letter(doc, out, ("signer_title", "signer_name"), "date", "place", "lunar_date")
        return
    # certificates: the name follows "... certify that", the course follows "... has completed"
    said = re.compile("បញ្ជាក់\\s*(?:ជូន\\s*)?ថា|ជូន\\s*ចំពោះ|ផ្តល់\\s*ជូន|ប្រគល់\\s*ជូន|ជូន\\s*ដល់|certify\\s+that|(?:presented|awarded|given)\\s+to", re.I)
    polite = re.compile("^\\s*(?:លោកស្រី|លោក|កញ្ញា(?=\\s+\\S+\\s+\\S)|អ្នកស្រី|mr\\.?\\s|ms\\.?\\s|mrs\\.?\\s|miss\\s)\\s*", re.I)
    course = re.compile("បាន\\s*(?:បញ្ចប់|ចូលរួម)|ក្នុង\\s*កម្មវិធី|សម្រាប់|ចូលរួម\\s*ក្នុង|has\\s+(?:successfully\\s+)?(?:completed|attended|participated)|completion\\s+of|participa\\w+\\s+in|recognition\\s+of|\\bfor\\b(?!\\s+(?:your|the\\s+purpose))", re.I)
    lead = re.compile("^(?:\\s|ការសិក្សា|ដោយ\\s*ជោគជ័យ|ដោយ|ជោគជ័យ|នូវ|ក្នុង|កម្មវិធី|លើ|successful(?:ly)?|has\\b|completed|completion|outstanding|the\\b|of\\b|in\\b|for\\b)*", re.I)
    got = re.compile("(?:និទ្ទេ\\S{0,3}ស|លទ្ធផល|ទទួលបាន|with\\s+(?:the\\s+)?(?:result|grade)(?:\\s+of)?)\\s*[:៖]?\\s*(\\S.*)$", re.I)
    body = [b for b in doc.blocks if b["kind"] in ("paragraph", "heading") and b.get("label") not in ("signature", "stamp") and b["lines"]]
    for k, b in enumerate(body):
        t = b["text"]
        m = said.search(t)
        if m and not ("holder_name" in out and "holder_name_latin" in out):
            near = [(x["text"], [x["id"]]) for c in body[k + 1: k + 5] for x in c["lines"]]
            if len(t[m.end():].strip()) > 4 and len(b["lines"]) == 1:
                near.insert(0, (t[m.end():], [b["lines"][0]["id"]]))
            for v, ids in near[:4]:
                if said.search(v) or re.search(SEP, v) or course.search(v) or got.search(v) or find_date(v) or len(v) > 45 or "…" in v or re.search("ថ្ងៃ|លេខ", v):
                    continue
                _put(out, doc, "holder_name" if re.search("[\u1780-\u17ff]", v) else "holder_name_latin", polite.sub("", v), ids)
        m = course.search(t)
        if m and "program" not in out and not said.search(t[m.start():]) and len(t) < 160:
            v, ids = lead.sub("", t[m.end():]), [x["id"] for x in b["lines"]]
            if len(v.strip(" .។")) < 4 and k + 1 < len(body):
                v, ids = lead.sub("", body[k + 1]["text"]), [x["id"] for x in body[k + 1]["lines"]]
            v = got.sub("", re.split("\\s(?:ដោយ\\s*ទទួល|ដែល\\s*ទទួល|with\\s+the\\s+result)", v)[0])
            if 4 <= len(v) <= 90:
                _put(out, doc, "program", v.strip(" .។"), ids)
        m = got.search(t)
        if m and "result" not in out and len(m[1]) < 40:
            _put(out, doc, "result", re.sub("^(?:និទ្ទេ\\S{0,3}ស\\s+)(?=[\u1780-\u17ff])", "", m[1]).strip(" .។"), [x["id"] for x in b["lines"]])
    _letter(doc, out, ("signer_title", "signer_name"), "issue_date", "place", None)


def checks(f: dict, items: list[dict]) -> list[dict]:
    """Sums that must hold; a failed one says a number was misread or is missing."""
    v = lambda k: f[k]["value"] if k in f and isinstance(f[k]["value"], (int, float)) else None       # noqa: E731
    out = []

    def same(name, a, b):
        if a is not None and b is not None:
            out.append({"check": name, "ok": bool(abs(a - b) <= max(0.011, 0.002 * abs(b))), "computed": round(a, 2), "printed": b})

    sums = [i["amount"]["value"] for i in items if "amount" in i]
    base = v("subtotal") if v("subtotal") is not None else v("total") if v("tax") is None and v("discount") is None else None
    if items and len(sums) == len(items):
        same("the amounts of the items add up", sum(sums), base)
    if v("subtotal") is not None:
        same("subtotal - discount + tax = total", v("subtotal") - (v("discount") or 0) + (v("tax") or 0), v("total"))
    if v("received") is not None and v("change") is not None:
        same("received - change = total", v("received") - v("change"), v("total"))
    bad = [n + 1 for n, i in enumerate(items) if all(k in i for k in ("qty", "unit_price", "amount"))
           and abs(i["qty"]["value"] * i["unit_price"]["value"] - i["amount"]["value"]) > max(0.011, 0.002 * abs(i["amount"]["value"]))]
    if any(all(k in i for k in ("qty", "unit_price", "amount")) for i in items):
        out.append({"check": "quantity x price = amount in every row", "ok": not bad, "rows": bad})
    return out


FIELDS = {
    "receipt": ("shop_name", "shop_address", "shop_phone", "receipt_no", "date", "time", "cashier", "subtotal", "discount", "tax", "total", "currency",
                "total_khr", "total_usd", "payment_method", "received", "change"),
    "invoice": ("seller_name", "seller_address", "seller_phone", "seller_tax_id", "buyer_name", "buyer_address", "buyer_phone", "invoice_no", "date",
                "due_date", "subtotal", "discount", "tax", "total", "currency", "total_khr", "total_usd", "payment_terms"),
    "official_letter": ("issuer", "ref_no", "date", "place", "lunar_date", "recipient", "subject", "references", "attachments", "signer_title",
                        "signer_name", "copies_to"),
    "application_form": ("form_title", "organisation", "form_no", "name_km", "name_latin", "sex", "date_of_birth", "place_of_birth", "nationality",
                         "occupation", "education", "address", "phone", "email", "purpose", "submit_date"),
    "certificate": ("issuer", "title", "certificate_no", "holder_name", "holder_name_latin", "sex", "date_of_birth", "program", "result", "issue_date",
                    "place", "signer_title", "signer_name"),
}
