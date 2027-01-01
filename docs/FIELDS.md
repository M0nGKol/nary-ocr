# Named fields: a document as JSON (v0.3.0b7, preview)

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

## Output (`nary-fields-0.1`)

- `doc_type`, `doc_type_confidence` (a rough rule score, not a probability).
- `fields`: name -> `value`, `text` as printed, `lines` (ids in `page.lines`), `confidence` (the least sure of those
  lines), `polygon`. A field that was not found is left out; nothing is guessed from other fields.
- `items`: the goods of a receipt or invoice (`no`, `name`, `qty`, `unit`, `unit_price`, `amount`).
- `other`: every further "name: value" on the page, under its printed name. A page of an unknown kind has only these.
- `checks`: sums that must hold (goods = subtotal, subtotal - discount + tax = total, received - change = total,
  quantity x price = amount). `ok: false` means a number was misread or missed. Nothing is corrected.

Values: dates `YYYY-MM-DD` (day/month/year on the page; Buddhist years are converted), times `HH:MM`, amounts plain
numbers, `currency` KHR, USD or THB, phones digits only, `sex` male or female, lists for `references` and `copies_to`.

| Kind | Fields |
|---|---|
| receipt | shop_name, shop_address, shop_phone, receipt_no, date, time, cashier, subtotal, discount, tax, total, currency, total_khr, payment_method, received, change |
| invoice | seller_name, seller_address, seller_phone, seller_tax_id, buyer_name, buyer_address, buyer_phone, invoice_no, date, due_date, subtotal, discount, tax, total, currency, total_khr, payment_terms |
| official_letter | issuer, ref_no, date, place, lunar_date, recipient, subject, references, attachments, signer_title, signer_name, copies_to |
| application_form | form_title, organisation, form_no, name_km, name_latin, sex, date_of_birth, place_of_birth, nationality, occupation, education, address, phone, email, purpose, submit_date |
| certificate | issuer, title, certificate_no, holder_name, holder_name_latin, sex, date_of_birth, program, result, issue_date, place, signer_title, signer_name |

## Scores (1 Jan 2027, layout_small5, int8 reader)

Right = a text at least 90% the same as the truth; numbers and dates equal.

| Set | Pages | Precision | Recall | F1 | Goods F1 | Kind found |
|---|---|---|---|---|---|---|
| Drawn pages used for the rules | 260 | 96.0 | 89.9 | 92.8 | 87.6 | 253 |
| Drawn pages kept aside | 220 | 94.9 | 85.0 | **89.7** | 75.2 | 206 |
| Real pages (also used for the rules) | 11 | 75.0 | 61.0 | **67.3** | 0 (6 rows) | 11 |

Kept aside, by kind: official letter 96.9, invoice 91.3, certificate 88.8, application form 86.8, receipt 85.0.

Trust the real row: it is low, and 11 pages (6 letters, 3 forms, 2 bills) are few. What goes wrong there: numbers
written by hand in a printed letterhead, bills with their table drawn in colour blocks, two phone numbers in one field.
More real receipts, invoices and forms, with names and numbers covered or invented, are what this needs next.
