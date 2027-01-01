# Named fields: a document as JSON

```bash
nary receipt.jpg --format fields                       # the kind of document is found from the page
nary scan.png --format fields --doc-type invoice       # or given
```
```python
page = nary.read_page("receipt.jpg", layout=True)
facts = page.to_fields()
facts["fields"]["total"]   # {"value": 22.36, "text": "22.36", "lines": [31], "confidence": 0.99, "polygon": [...]}
```

`nary.extract` is rules on top of the layout's blocks (`nary.structure.blocks`), no model: a list of the names each
field has on Khmer and English documents (one or two misread letters are forgiven), where a value without a name stands
(shop name in the header, signer under the date), and the shape of dates, amounts and phone numbers.

## Your own fields

For any kind of document, list what you want in a JSON file:

```json
{"fields": {
  "room":  {"names": ["បន្ទប់លេខ", "Room"], "type": "text"},
  "rent":  {"names": ["ថ្លៃឈ្នួល", "Monthly rent"], "type": "number"},
  "start": {"names": ["ថ្ងៃចាប់ផ្តើម"], "type": "date"}}}
```
```bash
nary lease.jpg --format fields --schema my_fields.json
```
```python
page.to_fields(schema={"fields": {...}})
```
`names`: how the field is written on the page (nearly the same letters count too). `type`: text, number, date, time, phone or
list. The answer has exactly these fields; one that is not on the page is `null` and listed in `missing`.

## Output (`nary-fields-0.1`)

- `doc_type`, `doc_type_confidence` (a rough rule score, not a probability).
- `fields`: name -> `value`, `text` as printed, `lines` (ids in `page.lines`), `confidence` (the least sure of those
  lines), `polygon`. A field that was not found is left out. An amount whose name could not be read is named only
  when the sums prove what it is, and then has `"by": "sums"`.
- `items`: the goods of a receipt or invoice (`no`, `name`, `qty`, `unit`, `unit_price`, `amount`).
- `other`: every further "name: value" on the page, under its printed name. A page of an unknown kind has only these.
- `checks`: sums that must hold (goods = subtotal, subtotal - discount + tax = total, received - change = total,
  quantity x price = amount). `ok: false` means a number was misread or missed. One thing is corrected: a $ read as 5 or 8
  ("53.30" for $3.30), when the goods add up to the rest.

Values: dates `YYYY-MM-DD` (day/month/year on the page; Buddhist years are converted), times `HH:MM`, amounts plain
numbers, `currency` KHR, USD or THB, phones digits only, `sex` male or female, lists for `references` and `copies_to`.

| Kind | Fields |
|---|---|
| receipt | shop_name, shop_address, shop_phone, receipt_no, date, time, cashier, subtotal, discount, tax, total, currency, total_khr, total_usd, payment_method, received, change |
| invoice | seller_name, seller_address, seller_phone, seller_tax_id, buyer_name, buyer_address, buyer_phone, invoice_no, date, due_date, subtotal, discount, tax, total, currency, total_khr, total_usd, payment_terms |
| official_letter | issuer, ref_no, date, place, lunar_date, recipient, subject, references, attachments, signer_title, signer_name, copies_to |
| application_form | form_title, organisation, form_no, name_km, name_latin, sex, date_of_birth, place_of_birth, nationality, occupation, education, address, phone, email, purpose, submit_date |
| certificate | issuer, title, certificate_no, holder_name, holder_name_latin, sex, date_of_birth, program, result, issue_date, place, signer_title, signer_name |

## Scores (v1.0.0, the same as v0.5.0; 1 Jan 2027, layout_small5, int8 reader)

Right = a text at least 90% the same as the truth; numbers and dates equal.

| Set | Pages | Precision | Recall | F1 | Goods F1 | Kind found |
|---|---|---|---|---|---|---|
| Drawn pages used for the rules | 260 | 96.3 | 90.6 | 93.4 | 90.2 | 255 |
| Drawn pages kept aside (scored several times, never used to write a rule) | 220 | 95.3 | 87.4 | **91.2** | 84.3 | 212 |
| Real Khmer pages (also used for the rules) | 11 | 78.0 | 66.1 | **71.6** | 84.6 (6 rows) | 11 |
| **Real Khmer phone photos, first look: each photo before any rule was changed for it** | 19 | 83.2 | 66.9 | **74.1** | 62.4 (28 rows) | 16 |
| The same 19 after the rules were changed for them | 19 | 96 | 91 | 93 | 91 | 19 |

Kept aside, by kind: official letter 96.9, receipt 94.1, invoice 90.3, certificate 88.8, application form 87.2.

The 19 phone photos are 17 receipts and bills of 12 issuers (shops, cafes, restaurants, a cinema, the electricity company) and
2 empty visa forms, in two groups: the first 13 gave 79.0 at first look, the next 6, all from new shops, 64.6. The total was right
on 9 of 17 at first look and on all 17 after the changes. **Expect about 3 of 4 fields to be right on a receipt of your own, not
the 93.** Two times some photos were kept aside from the changes: they went from 71.4 to 73.2 (3 photos) and stayed at 72.7
(2 photos), so changes made for one shop help the next one only a little. The answers were written by Claude from the photos
before the first reading; a person still has to check them. Private details were covered, and one person's certificate was left out.

A photo taken more than 4 degrees askew is turned straight first (`reader.ready(image)`; the command line and the demo do it by
themselves), and a picture with text lower than 14 pixels is enlarged. With 11 of the bills tilted by 5 and by 9 degrees on purpose, the fields were 81.6 and 73.8 without it, 93.4 and 90.0 with it.

The test part of *Khmer Thermal Receipts* (Poch, Den and San, Paragon International University, 2026, CC BY 4.0,
[Roboflow](https://universe.roboflow.com/khmer-receipt-rkckk/khmer-thermal-receipts-hierarchical-layout-detection)): 26 photos, most of
two restaurants, 640 pixels wide, and 9 drawn receipts. It marks places, not texts, so this counts values taken from the right place.
Rules were changed on its validation part, which has the same shops; nothing was trained on it.

| 26 photos | Number of the receipt | Total | Rows of goods found | Quantity |
|---|---|---|---|---|
| v0.5.0b1 | 31% | 88% | 51% | 22% |
| v0.5.0 | 62% | 88% | 59% | 35% |

Real receipt photos in another language, the CORD v2 test part (100 photos from Indonesia, CC BY 4.0; the layout detector was
trained on its training part, the rules never saw the test part; scored three times).
The Indonesian names of the totals were added for this test only:

| | rules of v0.3.0b7, same reading | v0.5.0 |
|---|---|---|
| Totals, tax, cash, change: F1 | 42.7 | **64.9** |
| Amount of each item: F1 | 0.8 | **63.6** |
| Name of each item: F1 | 3.1 | **63.3** |

Trust the real rows, and there the first look: 19 photos are few. On the receipts used for development, the number was read but not named in about half of the misses, and misread or
not found in the rest. Better reading of photos (v0.4) is what this needs next, together with real Khmer receipts and forms.
