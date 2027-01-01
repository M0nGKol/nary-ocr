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
MONEY = ("subtotal", "discount", "tax", "total", "total_khr", "received", "change", "unit_price", "amount")
DATES = ("date", "due_date", "date_of_birth", "submit_date", "issue_date")
LISTS = ("references", "copies_to")

_shop = {
    "receipt_no": ["លេខបង្កាន់ដៃ", "លេខវិក្កយបត្រ", "វិក្កយបត្រលេខ", "បង្កាន់ដៃលេខ", "receipt no", "receipt number", "invoice no", "bill no", "no", "លេខ"],
    "date": ["កាលបរិច្ឆេទ", "ថ្ងៃខែឆ្នាំ", "ថ្ងៃខែ", "date", "ថ្ងៃទី", "date time"],
    "time": ["ម៉ោង", "time"],
    "subtotal": ["សរុបរង", "សរុបដើម", "subtotal", "sub total"],
    "discount": ["បញ្ចុះតម្លៃ", "discount"],
    "tax": ["អាករលើតម្លៃបន្ថែម", "អាករ", "អតប", "vat", "tax", "ពន្ធ"],
    "total": ["សរុបរួម", "ប្រាក់ត្រូវបង់", "សរុប", "សរុបទាំងអស់", "total", "grand total", "amount due", "total amount", "ទឹកប្រាក់ត្រូវទូទាត់", "ទឹកប្រាក់សរុប"],
    "total_khr": ["សរុប រៀល", "សរុបជារៀល", "total khr", "total riel", "សរុប ៛"],
}
NAMES = {
    "receipt": {**_shop, "shop_phone": ["ទូរស័ព្ទ", "ទូរស័ព្ទលេខ", "លេខទូរស័ព្ទ", "tel", "phone", "hp", "telephone"],
                "shop_address": ["អាសយដ្ឋាន", "address"],
                "cashier": ["អ្នកគិតលុយ", "បេឡាករ", "អ្នកលក់", "cashier", "seller", "served by", "បុគ្គលិក"],
                "payment_method": ["ប្រភេទទូទាត់", "ទូទាត់តាម", "paid by", "payment method", "payment", "ការទូទាត់", "បង់តាម"],
                "received": ["ប្រាក់ទទួល", "received", "cash received", "tendered"],
                "change": ["ប្រាក់អាប់", "change", "លុយអាប់"]},
    "invoice": {**{k: v for k, v in _shop.items() if k != "receipt_no"}, "invoice_no": _shop["receipt_no"] + ["invoice", "លេខ invoice"],
                "seller_phone": ["ទូរស័ព្ទ", "ទូរស័ព្ទលេខ", "លេខទូរស័ព្ទ", "tel", "phone", "hp", "telephone"],
                "seller_address": ["អាសយដ្ឋាន", "address"],
                "seller_tax_id": ["លេខអត្តសញ្ញាណកម្ម អតប", "vattin", "vatin", "vat tin", "tin", "លេខអត្តសញ្ញាណកម្មសារពើពន្ធ", "tax id"],
                "buyer_name": ["អតិថិជន", "អ្នកទិញ", "ជូនចំពោះ", "ឈ្មោះអតិថិជន", "customer", "billed to", "bill to", "to", "buyer", "customer name", "sold to"],
                "date": ["កាលបរិច្ឆេទ", "ថ្ងៃចេញវិក្កយបត្រ", "ថ្ងៃខែឆ្នាំ", "ថ្ងៃខែ", "invoice date", "date", "date of issue", "ថ្ងៃធ្វើវិក្កយបត្រ"],
                "due_date": ["ថ្ងៃត្រូវបង់ប្រាក់", "ថ្ងៃផុតកំណត់", "due date", "payment due", "pay before", "ថ្ងៃផុតកំណត់បង់ប្រាក់"],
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
NAMES["receipt"]["total_khr"] = NAMES["invoice"]["total_khr"] = _shop["total_khr"]
COLUMNS = {
    "no": ["ល.រ", "no", "លរ", "#", "n"],
    "name": ["មុខទំនិញ", "បរិយាយ", "description", "item", "ទំនិញ", "ឈ្មោះទំនិញ", "product", "particulars", "សេវាកម្ម"],
    "qty": ["បរិមាណ", "ចំនួន", "qty", "quantity"],
    "unit": ["ឯកតា", "unit", "uom"],
    "unit_price": ["ថ្លៃឯកតា", "តម្លៃរាយ", "តម្លៃឯកតា", "តម្លៃ", "unit price", "price", "rate"],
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
KINGDOM = re.compile("ព្រះរាជាណាចក្រ|ជាតិ\\s*សាសនា|kingdom\\s+of\\s+cambodia|nation\\s+religion", re.I)
PLACE = re.compile("ផ្ទះលេខ|ផ្លូវ|សង្កាត់|ខណ្ឌ|ភូមិ|ឃុំ|ស្រុក|ក្រុង|រាជធានី|ខេត្ត|មហាវិថី|\\bstreet\\b|\\bst\\.|sangkat|\\bkhan\\b|village|commune|district|province|\\bcity\\b|phnom\\s*penh", re.I)
LUNAR = re.compile("(?:កើត|រោច).*ខែ|ព\\.?\\s*ស|ពុទ្ធសករាជ")
CLOSING = re.compile("regards|sincerely|faithfully|yours|thank|អរគុណ|សូមទទួល|គោរពរាប់អាន", re.I)
SEP = "[:\uff1a\u17d6]"                                      # : and ៖
DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
PHONE = re.compile(r"\+?\(?\+?\d[\d\s().\-/]{6,}\d")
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
    if len(last) == 3 and (cur != "USD" or dot != "." or len(parts) > 2) and (cur == "KHR" or dot != "." or len(parts) > 2):
        return int("".join(parts))
    if cur == "KHR" and len(last) > 2:
        return int("".join(parts))
    if len(last) == 5 and cur != "KHR":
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
    m = PHONE.search(arabic(text))
    d = re.sub(r"\D", "", m.group(0)) if m else ""
    return d if 8 <= len(d) <= 13 and re.match("0|855|18", d) else None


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
    return text if any(c.isalnum() for c in text) else None


# --- names of fields ---------------------------------------------------------------------------------------------

def _key(s: str) -> str:
    """A field name for comparing: lower case letters only, without spaces, digits and signs."""
    return re.sub(r"[^a-z\u1780-\u17d3៛#]", "", WIDTH.sub("", s).lower())


_KEYS = {t: {f: [_key(n) for n in ns] for f, ns in d.items()} for t, d in NAMES.items()}
_COLS = {f: [_key(n) for n in ns] for f, ns in COLUMNS.items()}


def _parts(key: str) -> list[str]:
    """The whole name, and each half of a two-language one ("ភេទ / Sex", "អតិថិជន (Customer)")."""
    whole = [key] + re.split(r"[()/|\n]", key) + re.findall(r"[\u1780-\u17d3\s]+|[A-Za-z#.\s]+", key)
    return [k for k in dict.fromkeys(_key(p) for p in whole) if k]


def match(key: str, names: dict[str, list[str]], least: float = 0.8) -> tuple[str, float] | None:
    """The field a printed name stands for: the same letters, or nearly (one or two misread)."""
    best = None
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


def _splitter(doc_type: str) -> re.Pattern:
    """Finds "name:" inside a text line, for every name of this kind of document."""
    ns = sorted({n for d in NAMES[doc_type].values() for n in d if len(n) > 1}, key=len, reverse=True)
    return re.compile(r"(?:(?<=\s)|^)((?:" + "|".join(re.escape(n).replace("\\ ", r"\s*") for n in ns) + r")(?:\s*[(/][^:៖]{0,30})?)\s*" + SEP, re.I)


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

    def kind(self) -> tuple[str, float]:
        title = " ".join(b["text"] for b in self.blocks if b["kind"] in ("title", "heading")).lower()
        first = next((b["text"].lower() for b in self.blocks if b["kind"] == "title"), next((b["text"].lower() for b in self.blocks if b["kind"] == "heading"), ""))
        low = self.text.lower()
        score = {}
        for t, (head, body) in KINDS.items():
            score[t] = 4.0 * any(w in first for w in head) + 1.5 * any(w in title for w in head) + sum(w in low for w in body)
        if max(score["receipt"], score["invoice"]) >= 2.5 or any(b["kind"] == "table" for b in self.blocks) or re.search("សរុប|\\btotal\\b", low):
            # both have goods and a total; only an invoice names its buyer, a due date or a tax number, and is a full page
            names = [match(f["key"], _KEYS["invoice"], 0.85) for f in self.facts("invoice")]
            n = len({m[0] for m in names if m} & {"buyer_name", "due_date", "seller_tax_id", "payment_terms"})
            m = len({m[0] for m in (match(f["key"], _KEYS["receipt"], 0.85) for f in self.facts("receipt")) if m} & {"cashier", "payment_method", "received", "change", "total_khr", "time"})
            goods = len({m[0] for m in names if m} & {"subtotal", "total", "tax", "discount", "invoice_no", "total_khr"})
            both = max(score["receipt"], score["invoice"]) + goods
            tie = 2.0 * n - 2.0 * m + (1.5 if self.size[0] > 0.62 * self.size[1] else -1.5) + 3.0 * (("receipt" in low or "បង្កាន់ដៃ" in low) * -1)
            score["invoice" if tie > 0 else "receipt"], score["receipt" if tie > 0 else "invoice"] = both + 1 * bool(n or m), both - min(3.0, abs(tie))
        for t in score:
            if t not in ("receipt", "invoice"):
                score[t] += 0.5 * min(8, len({m[0] for m in (match(f["key"], _KEYS[t], 0.9) for f in self.facts(t)) if m} - {"date", "address", "phone", "sex"}))
        if any(b["kind"] in ("footer", "header") and re.search("កើត|រោច", b["text"]) and LUNAR.search(b["text"]) for b in self.blocks) and score["certificate"] < 4:
            score["official_letter"] += 1.5                                      # dated by the moon: an office's paper
        t = max(score, key=score.get)
        rest = max(v for k, v in score.items() if k != t)
        return (t, round(min(1.0, 0.5 + (score[t] - rest) / 8), 2)) if score[t] >= 2.5 else ("other", 0.0)

    def facts(self, doc_type: str) -> list[dict]:
        """{key, value, lines, key_lines, confidence, block, at}: fields, "name: value" in running text, table rows
        with one name and one value."""
        cut = _splitter(doc_type) if doc_type in NAMES else None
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
                    elif last is not None and last["block"] == k and not find_date(x["text"]):  # the value goes on in the next line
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
        v = value if value is not None else value_of(name, text.replace("\n", " "), self.cur)
        if v is None or v == []:
            return None
        bs = [self.boxes[i] for i in lines if i in self.boxes]
        x0, y0, x1, y1 = (float(f(b[i] for b in bs)) for i, f in enumerate((min, min, max, max))) if bs else (0.0,) * 4
        conf = [self.lines[i].get("confidence") for i in lines if i in self.lines and self.lines[i].get("confidence") is not None]
        return {"value": v, "text": text, "lines": list(dict.fromkeys(lines)), "confidence": round(min(conf), 4) if conf else None,
                "polygon": [[round(a, 1), round(c, 1)] for a, c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))] if bs else None}


def amount_like(s: str) -> bool:
    return bool(re.fullmatch(r"[\s\d.,$៛฿%x×\-()]+|(?:usd|khr|thb)[\s\d.,]+", arabic(s).strip().lower()))


def _items(doc: _Doc, doc_type: str) -> tuple[list[dict], set[int]]:
    """Rows of goods, from the table whose heading names at least two of the columns; and the rows' lines."""
    best = None
    for b in doc.blocks:
        if b["kind"] != "table" or not b["grid"]:
            continue
        for h, row in enumerate(b["grid"][:3]):
            cols: dict[int, tuple[str, float]] = {}
            for j, c in enumerate(row):
                m = match(c["text"], _COLS, 0.75) if c["text"].strip() else None
                if m:
                    cols[j] = m
            seen: dict[str, int] = {}
            for j, (f, s) in sorted(cols.items(), key=lambda t: -t[1][1]):
                seen.setdefault(f, j)
            if "amount" not in seen and "unit_price" in seen and max(seen.values()) == seen["unit_price"]:
                seen["amount"] = seen.pop("unit_price")                         # one price column: what the row costs
            if "name" in seen and len(seen) >= 2 and (best is None or len(seen) > len(best[2])):
                best = (b, h, seen)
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
    b, h, cols = best
    for row in b["grid"][h + 1:]:
        name = row[cols["name"]]
        texts = [c["text"] for c in row if c["text"].strip()]
        label = match(" ".join(texts[:1]), {f: v for f, v in _KEYS[doc_type].items() if f in MONEY + ("payment_method",)}, 0.85) if texts else None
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
            v = doc.found(f, t, row[j]["lines"])
            if v:
                item[f] = v
        if "name" in item and len(item) > 1:
            out.append(item)
            used |= {i for v in item.values() for i in v["lines"]}
    return out, used


def _heads(doc: _Doc) -> list[dict]:
    """Header blocks that name somebody: not the kingdom's lines, a number, a date or an address."""
    out = []
    for k, b in enumerate(doc.blocks):
        if b["kind"] != "header" or KINGDOM.search(b["text"]):
            continue
        ls = [x for x in b["lines"] if not re.search(SEP, x["text"]) and not find_date(x["text"]) and not LUNAR.search(x["text"])
              and not re.match(r"^\s*(?:លេខ|no\b|ref)", x["text"], re.I) and not phone(x["text"])]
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
            if b["lines"] and b["kind"] not in ("fields", "table") and not PLACE.search(b["lines"][0]["text"]) and not re.search(SEP, b["lines"][0]["text"]):
                _put(out, doc, f"{who}_name", b["lines"][0]["text"], [b["lines"][0]["id"]])
                break
    for b in doc.blocks:
        if b["kind"] in ("fields", "table"):
            continue
        ls = b["lines"]
        on = [i for i, x in enumerate(ls) if len(PLACE.findall(x["text"])) >= (1 if i and PLACE.search(ls[i - 1]["text"]) else 2)]
        if on:
            end = on[0]
            while end + 1 < len(ls) and not re.search(SEP, ls[end + 1]["text"]) and not phone(ls[end + 1]["text"]) and end + 1 - on[0] < 3:
                end += 1
            text, ids = _joined(ls[on[0]: end + 1])
            text = re.split(r"(?i)\s(?:hotline|tel|phone|ទូរស័ព្ទ|លេខទូរស័ព្ទ)\b", re.sub(rf"^\s*(?:អាសយដ្ឋាន|address)\s*{SEP}?\s*", "", text, flags=re.I))[0]
            _put(out, doc, f"{who}_address", text, ids)
            break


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
                t = find_time(value[(find_date(value) or (0, 0, 0))[2]:]) if kind == "receipt" and find_date(value) else None
                if t is None and kind == "receipt" and find_date(value):
                    m = re.match(r"^\D{0,4}([01]\d|2[0-3])([0-5]\d)\D*$", arabic(value)[find_date(value)[2]:])     # the colon was not read
                    t = (f"{m[1]}:{m[2]}", 0, 0) if m else None
                if t:
                    _put(out, doc, "time", value[(find_date(value) or (0, 0, 0))[2]:], f["lines"], t[0])
            else:
                _put(out, doc, name, value, f["lines"])
            if name in out:
                taken.add(n)
        _rest(doc, kind, out, who)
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
        if "total" not in out and "subtotal" in out and "tax" not in out and "discount" not in out:
            out["total"] = out["subtotal"]
        for src in ("total", "subtotal"):
            if src in out and "currency" not in out:
                c = currency(out[src]["text"])
                if c:
                    out["currency"] = doc.found("currency", c[1], out[src]["lines"], c[0])
        if "currency" not in out:
            c = [currency(x["text"]) for x in doc.lines.values() if amount_like(x["text"])]
            c = [x for x in c if x]
            if c:
                code = max({x[0] for x in c}, key=[x[0] for x in c].count)
                i, x = next((i, x) for i, x in doc.lines.items() if amount_like(x["text"]) and (currency(x["text"]) or ("",))[0] == code)
                out["currency"] = doc.found("currency", currency(x["text"])[1], [i], code)
        if kind == "receipt" and "cashier" not in out:
            for i, x in doc.lines.items():
                if _key(x["text"]) in _KEYS["receipt"]["cashier"]:
                    a = doc.boxes[i]
                    under = [(doc.boxes[j][1], j) for j, y in doc.lines.items() if doc.boxes[j][1] > a[1] + 0.5 * (a[3] - a[1])
                             and abs(doc.boxes[j][0] + doc.boxes[j][2] - a[0] - a[2]) < 0.24 * doc.size[0] and len(y["text"].strip()) > 3]
                    if under and min(under)[0] - a[3] < 0.2 * doc.size[1]:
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
                t = find_time(x["text"])
                if t and re.search(r":", arabic(x["text"])[t[1]: t[2]]):
                    _put(out, doc, "time", x["text"][t[1]: t[2]], [i], t[0])
                    break
        if f"{who}_phone" not in out:
            for b in doc.blocks[:8]:
                for x in b["lines"]:
                    if phone(x["text"]) and x["id"] not in out.get("buyer_phone", {}).get("lines", []) and not find_date(x["text"]):
                        _put(out, doc, f"{who}_phone", PHONE.search(arabic(x["text"])).group(0), [x["id"]])
        return
    title = {"application_form": "form_title", "certificate": "title"}.get(kind)
    if title and titles:
        t = titles[0]["lines"] + (titles[1]["lines"] if kind == "application_form" and len(titles) > 1 and len(titles[0]["lines"]) == 1 else [])
        _put(out, doc, title, *_joined(t))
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
                "total_khr", "payment_method", "received", "change"),
    "invoice": ("seller_name", "seller_address", "seller_phone", "seller_tax_id", "buyer_name", "buyer_address", "buyer_phone", "invoice_no", "date",
                "due_date", "subtotal", "discount", "tax", "total", "currency", "total_khr", "payment_terms"),
    "official_letter": ("issuer", "ref_no", "date", "place", "lunar_date", "recipient", "subject", "references", "attachments", "signer_title",
                        "signer_name", "copies_to"),
    "application_form": ("form_title", "organisation", "form_no", "name_km", "name_latin", "sex", "date_of_birth", "place_of_birth", "nationality",
                         "occupation", "education", "address", "phone", "email", "purpose", "submit_date"),
    "certificate": ("issuer", "title", "certificate_no", "holder_name", "holder_name_latin", "sex", "date_of_birth", "program", "result", "issue_date",
                    "place", "signer_title", "signer_name"),
}
