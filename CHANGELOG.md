# Changelog

## v1.0.1 (January 2027): tables without drawn lines come out the same when the photo changes a little

No new model files. Why: one receipt photo, read 7 times with changes a person would not notice (turned by 1 or 2 degrees,
a little darker, 10% smaller, cut by a few pixels), gave 5 different tables with v1.0.0, and 8 of its 28 goods rows right. Now 3 and 25.
The numbers and what is still open: docs/STABILITY.md.

- **Rows** (`tables._bands`): a text box drawn too tall (a dotted line or the next row's marks taken in) chained two or three
  rows into one. A group of texts that only such boxes hold together is divided again. Cells of several lines are left alone.
- **Curled paper** (`tables._level`): the texts' own slopes say how the rows bend, and that bend is taken out before rows are
  looked for.
- **Columns** (`tables._columns`): one box over two cells ("2 3.500", two column names found as one) or one box drawn too wide
  closed the gap between two columns for the whole table. Such a box is no longer evidence for columns, and a gap that far
  fewer rows cross than fill the columns beside it is kept.
- **A box over two columns is cut and read again** (`tables.column_cuts`), as was done before only at drawn lines. A cut
  that would lose letters or digits is not taken.
- **One way to build cells**: `structure.slip_cells` (receipt tables built from the words of their heading row) is
  removed. In 741 test readings it changed 2, both for the worse (a heading read with spaces gave 7 columns).
- **Goods rows found as one box over dotted rules** (`page.pieces`, `page.unstick`): both rules of a row are taken out (one
  before), the parts are cut to the row's own height, and a row of three or more parts stands when most of them read well.
- Detector training (not trained yet): `detect/augment.py` draws dotted rules under and between the texts of a row and bends
  the page (`DetectDataset(leaders=, bend=)`, both off unless set). This is the lasting answer; the rules above repair what
  the v1.0.0 detector gets wrong.
- Tests: `tests/test_stable_tables.py` (turned, curled, too tall, too wide, two cells in one box, a faded amount in two pieces).

## v1.0.0 (January 2027): the first complete version, in two sizes

The same models and the same reading code as v0.5.0. Versions 0.1 to 0.5 were the steps to this one.

- **Nary OCR Tiny (preview)**, a smaller and faster model for printed text: a text reader of 4.5M parameters in place of 8.1M. It gets 4.76% of
  the characters wrong on the KHOB document lines, Small 2.20% (standard CER).
  [Nary-ocr/nary-ocr-tiny](https://huggingface.co/Nary-ocr/nary-ocr-tiny)
- The demo lets you choose Small or Tiny.
- README and model card rewritten: both models side by side, KHOB with both formulas, and the full list of training data. Three
  training sources are non-commercial (wild_khmer, KhmerEduDoc and BaFCo), not two as written before.
- The demo's code is no longer copied to GitHub; it is in the files of the
  [Space](https://huggingface.co/spaces/Mongkolek10/nary-ocr/tree/main).

**Known limits:** on photos of new Khmer receipts about 5 of 6 values it gives are right, and it finds about 2 of 3 of the values on the paper. Headings,
signatures and captions are the weak parts of the layout. Handwriting and shop signs are often misread. Layout is a beta, formulas and fields are previews.

## v0.5.0 (January 2027): named fields of receipts and other documents

The first version of Nary as a document reader: pages, layout, formulas, and the fields of a document as JSON. No new model
files since v0.3.0b7. **Known limits:** on photos of new Khmer receipts 74% of the fields are right (F1, 19 photos); the goal was
85%, and it needs a text reader trained on real receipt photos (v0.4, not done). Headings are the weak part of the layout (58.6%).

Since v0.5.0b1:

- Pictures with tiny text (lower than 14 pixels) are enlarged before reading (`PageReader.ready`, with the straightening of
  askew photos; the command line and the demo do both). Ordinary phone photos are left alone: for them it is worse.
- When the columns of a receipt's table ran into each other, the rows found by position are used.
- Numbers such as "វិក្កយបត្រSA01-26/0123" and "Inv: 20231027-A05" are found; a shop's own line beside the total is no goods;
  a tax number is no tax; the name of another field is no cashier.
- On the 26 test photos of the Khmer Thermal Receipts set: receipt number 31% to 62%, rows of goods 51% to 59%, quantity
  22% to 35%, total 88% as before.

## v0.5.0b1 (January 2027): receipts without a drawn table, your own fields, results you can edit

No new model files. v0.4 (phone photos, damage, handwriting) is skipped for now: the text reader was not retrained, so
bad photos are still read badly.

- Goods of a receipt are found by where the text stands on the paper, not only in a drawn table. Real receipts seldom
  have one: v0.3.0b7 found next to none of their goods.
- Rows of numbers over a dotted rule ("1  1,500  0%  1,500 ......"), which were found as one box and not read at all, are
  read in parts (`page.unstick`). Prices found in two halves ("15," and "000") are read again as a whole
  (`page.whole_prices`). On 180 drawn and damaged pages the two steps change nothing.
- **Photos taken askew are turned straight before reading** (`PageReader.level`, from 4 degrees; `--no-level` switches it off). On 11
  bills tilted by 9 degrees: 73.8% of the fields without, 90.0% with. None of 131 flat pages is turned.
- Tried on 19 phone photos of real Khmer receipts, bills and forms: 74.1% of the fields at first look, the total right on 9 of
  17. What failed is mended: the sum to be paid beats an earlier "total" (ទឹកប្រាក់ត្រូវទូទាត់, Total VAT included), electricity
  bills give the units used and their price, a value printed a little lower than its name is found, names of goods go on
  in the next line, price - discount - total columns, prices read without their point ("$2 90"), the riel under a total in
  dollars, and a quantity that price and amount contradict (`"by": "sums"`); "Balance due", "Total Qty" (no sum), amounts that stand a line
  lower than their names on curved paper, a riel sign read as a letter, dates such as 16Dec26. See docs/FIELDS.md for the honest scores.
- No longer given: a shop called "Commercial invoice", an invoice number without a digit, an e-mail without an @.
- An amount whose name could not be read gets one only when the sums prove it (goods = subtotal, subtotal + tax = total,
  cash - change = total); it then has `"by": "sums"`.
- Your own fields, for any kind of document: `page.to_fields(schema=...)`, `--schema my_fields.json` (docs/FIELDS.md).
- `total_usd` beside a total in riel; water and electricity bills (units such as M3, prices with spaces in them);
  more Khmer names (សរុបចុងក្រោយ, ចុះថ្លៃ, តំលៃ, បំណុលសរុប); addresses over two lines.
- A receipt's table that starts too high (customer, date) and stops among the totals is fitted to its heading row
  (`structure.fit_tables`, `slip_cells`). Tables get `rules`: which lines the paper really has (`tables.drawn`).
- Space: a table without a drawn grid is shown with only the lines that are on the paper, and rows of a photo that stand too
  close for type are moved apart, so texts no longer lie over each other.
- Space: everything Nary read is shown as text that can be changed with a click, the doubtful parts in yellow. Before, the least
  sure lines were shown as pictures. The values in the Data tab can be changed too, and the downloads use the changes.

## v0.3.0b7 (January 2027): better layout, formulas as LaTeX, fields as JSON

New model files: `layout/` (replaced) and `formula/` (new). The reader and the line detector are the same as before.

- Layout detector `layout_small5`: 63.3% on the 53 real dev pages over the labels with 10 boxes or more (v0.3.0b4 to
  b6: 53.2% on the same labels). Table 85.2%, header 76.6%, paragraph 71.8% and footer 70.4% are over the 70% goal;
  **heading, 58.6%, is not**, so this stays a beta. Captions got worse (40.0% to 32.3%). Trained on one RTX 4090.
- The labels of 8 of those 53 pages were corrected after the rules for doubtful cases were settled
  (docs/LABEL_RULES.md). Old and new detectors are compared on the same corrected labels.
- Formulas (preview): regions the layout calls `formula` are read as LaTeX by a second small reader (8.2M parameters,
  33 MB, loaded for the first page that has one): `$$ ... $$` in Markdown, `latex` and `latex_confidence` in the JSON.
  im2latex-100k test formulas: 80.85% read exactly, 2.43% wrong tokens. Only formulas that stand on
  their own line; maths inside a sentence or an exam question is still read as Unicode text. The formula
  reader does not know Khmer letters or digits; such lines ("១២ × ៧ = ៨៤") stay text too. `--no-formulas` turns it off.
- Fields (preview): `page.to_fields()` and `nary receipt.jpg --format fields` give the facts of receipts, invoices,
  official letters, application forms and certificates as named JSON fields, with the lines each was read from, the
  goods of a bill, and checks that the sums add up (docs/FIELDS.md). Rules, no model. 89.7% F1 on 220 drawn pages kept
  aside, but **67% on 11 real pages**, which also helped to write the rules: check the values before you use them.
- Space: the Data tab shows the named fields, the goods and the formulas.

## v0.3.0b6 (December 2026): PDFs with broken hidden text, invoices and receipts

No new model files.

- PDFs: the hidden text of a PDF is used only where it agrees with what is on the page. Until now a page with Khmer
  hidden text was returned from it unseen and called exact, but that text is mostly broken: letters missing, doubled or
  in the wrong order. Of 29 real PDFs with hidden Khmer text, 1 had it right. Now every page is read from its image and
  compared (`page.exact_text`); lines where the hidden text is right use it, Khmer and other lines judged apart.
  `Page.text_layer` says "used", "partly" or "broken". A PDF page with good hidden text now takes as long as an image
  (it was instant); `text_layer="always"` gives the old way. PDF pages now get their layout regions too.
- Tables: a grid with a thick frame, or with a smaller box for the total hanging under it, is read as drawn
  (`tables._grid`, the second way); numbers alone in a row of empty cells are kept; a text whose box cuts its letters
  is read again (`tables.loose`); a lone number in a table without vertical lines is found (`tables.gaps`); dotted
  lines across a receipt no longer join its columns; amounts line up on the side the column shares. The 490 rendered
  test tables come out the same as before.
- Ink in a table that could not be read (handwriting, ticks) is reported as `unread` boxes on the table. Before, it was
  left out without a word.
- Two line boxes that share a piece of text are parted (`page.doubled`), a title or paragraph region without a text line
  is read (a big "63" on a receipt), and a line that both a table and the footer under it hold goes to the footer.
- Space: text that is most likely misread, and ink that could not be read, is shown as its picture instead of a wrong
  guess. Click it to type the right text. On a phone, tables no longer lie over the text.
- Lists: a paragraph whose text starts with a list marker ("១.", "(2)", "IV-", "ក.", "•") becomes a list item
  (`nary.structure.mark_lists`). The layout detector takes long numbered items for paragraphs. On the 53 real dev
  pages it changes 15 regions on 5 pages, 14 of them rightly (list item AP 69.5% to 77.3%, paragraph 65.4% to
  68.0%, 52.4% to 53.1% over the labels with 10 boxes or more). On 38 other real pages it changes nothing.

## v0.3.0b5 (December 2026): form fields that match, the result as a document

No new model files: the same reader, line detector and layout detector as v0.3.0b4. Better use of what they find:

- Form fields (`nary.forms`): "Name ...... Sok" found as one line is cut where the field meets its answer and each
  part is read on its own; answers go to their field by position on the page; an answer or a field name the
  layout detector missed is taken from the text beside the other half. On 73 rendered forms, receipts and
  invoices kept aside while writing the rules, 89% of 587 fields come out right (name and answer, small reading
  mistakes allowed; 51% before) and 81% are right to the letter (47% before).
- No more lost parts: a letterhead or a form far from the page's main table was taken for background (the rule for
  keyboards and desks in photos) and left out of the Markdown. Now the page image decides: only text and pictures
  surrounded by something much darker than the page are background. On 46 real pages 9 text lines are missing
  from the Markdown, against 212 before (some are numbers in charts).
- Tables: the found box moves to the table's own drawn lines (`tables.snap`), so a box that is a row or a column off
  no longer spoils the cells. On the real pages 14 of 16 found tables now get the same rows, columns and merged
  cells as with hand-labelled boxes (9 before).
- Space: the result looks like the document. Every text is typed in its place on the page, with tables, dotted lines,
  pictures, stamps and signatures, next to your own page. Doubtful letters are marked; "Check them" shows each
  one beside your page's picture and lets you correct it, and the downloads hold the corrections. On a phone the
  document is shown as text that fits the screen. The upload folds away once a document is read.
- `blocks()`: the pairs of `fields` also give `key_lines` and `value_lines`.

## v0.3.0b4 (December 2026): new layout detector, table cells, pictures as files

Still a beta: the reader and the line detector are the same as v0.2.3. The layout detector is new and was
scored for the first time on 53 real Khmer pages with labels checked by hand.

- Layout detector: mAP@0.5 on the 53 real pages is 49.1%, against 24.0% for the one in v0.3.0b1 to b3 (stamp 96%,
  table 84%, footer 70%, list item 70%, paragraph 65%, header 61%, heading 51%). Weak: signatures (13%), form
  fields (22-29%), titles (35%). The goal for v0.3.0 is 60% over the labels with 10 boxes or more, where this one
  has 52.4%, so it stays a beta. Trained with more rendered page kinds, damaged pages, handwriting and forms, then
  for a short time on 256 real pages from Open Development Cambodia.
- Tables: real cells from the drawn lines, or from the gaps between columns when there are none
  (`nary.tables`). Wrapped text stays in its cell, merged cells are kept (`rowspan` / `colspan` in the JSON, an
  HTML table in the Markdown). On 245 rendered tables not used while writing the rules, 92.2% come out exactly
  right (18.8% before); on the 19 tables of the real dev pages, 16 of 19 by eye (docs/LAYOUT.md).
- Cells keep where their text sits: left, centred or right, top, middle or bottom, and meant new lines.
- Reading inside tables: a text line that runs over two cells is cut at the drawn line and read again in two
  parts, a text box that stops before its text does is made longer (`932` was read as `93`), and a cell with
  ink but no text line is read on its own. Dots made of specks after a number are dropped.
- Red stamps: round stamps are now found by their ring, also pale and broken ones (all 11 red stamps on the
  real dev pages; the old rule took off little or nothing of 5 of them), and lifted with the red channel, so the text under them
  stays whole.
- `--images` / `images=`: save pictures and figures as files and link them in the Markdown.
- Captions are linked to their table, picture or figure (`caption_of`, `caption`).
- A picture or stamp without text now keeps its place in its own column.

## v0.3.0b3 (December 2026): doubtful characters, corrections

No new model files: the same reader, line detector and layout detector as v0.3.0b1.

- Confidence inside a line: `Reader.read_scored` gives `clusters`, the confidence of every Khmer cluster (or
  other character), and each line of a page gets `unsure`: `[[start, end, confidence], ...]`, the spans of its
  text under 0.7. On held-out dev pages 54% of the marked clusters are really wrong and 60% of all wrong ones
  are marked. The Space underlines them, on pages and in the single-line cards.
- Stray marks: a small box on top of a much bigger Khmer line that reads as "0", "o" or a dot (the ring of a
  vowel sign on big sign letters), or as one or two unsure characters, is dropped. On the dev pages no real
  line is lost and 27 false ones go (35 with the photo detector).
- Space: "Wrong text? Send the right one", an opt-in way to send the right text of one line to a private
  dataset. Off until it is switched on (docs/CORRECTIONS.md); nothing else is ever stored.
- Layout training (for the next model): phone-photo and scan changes on the fly (`nary.layoutdet.photo`:
  tilt, perspective, bent paper, desks and keyboards, shadows, faded thermal print), a fixed photo validation
  set (`scripts/layout_data.py photos`), a page drawn twice no longer looks the same twice, and DocLayNet's
  "picture" no longer argues against Nary's "figure" (logos, charts).

## v0.3.0b2 (December 2026): new playground

No new model files: the same reader, line detector and layout detector as v0.3.0b1.

- New Space: one interactive viewer for the whole result. The page with every line and region
  marked (Regions / Lines / Both), labels with scores on hover, reading-order numbers, a review mode
  that shows only the lines under 0.9, region-type filters, zoom and a page strip for PDFs; hover or
  click a line to see its text and confidence. Beside it: how the page was read (lines found, read,
  regions, blocks), notices (text-layer pages, no layout found, many likely-wrong lines) and five
  views: Document (the Markdown rendered, doubtful words marked, each block linked to its region),
  Data (every field and table of the document, as CSV), Regions, Text and JSON. Copy and download
  (.md, .json, .txt, .csv) run in the browser. Kind of text, red ink and PDF settings moved under
  Advanced options.
- Single line: several crops at once, one card each with the text, its confidence and how it was
  read (print or scene, turned 90°), plus a CSV of all lines; sample line crops.
- `nary.structure.blocks()`: the page as blocks (title, heading, list item, table with a grid of
  cells, fields, caption, placeholder, paragraph), the one source for `to_markdown()` and the viewer.
- Tables: a table box now also takes in a row sticking out of its bottom edge (the score-sheet
  example's last row); a title or caption just above a table, and a whole paragraph under it, stay out.
- `Reader.read_scored` gives each line's `tries`: every read made (print / scene, turned), with its
  text and confidence.

## v0.3.0b1 (December 2026): layout preview (beta)

A beta: the layout detector is new and has not been scored on real Khmer pages yet (that comes with
v0.3.0, on 100 hand-labelled real pages). The reader and the line detector are the same as v0.2.3, and
without `layout` the output is the same as v0.2.3.

- New layout detector (`nary.layoutdet`, 2.5M parameters, 9.8 MB ONNX, about 0.15 s per A4 page on 2
  CPU threads): finds a page's regions with 17 labels (title, heading, paragraph, list item, table,
  formula, header, footer, form key and value, caption, footnote, picture, figure, stamp, signature,
  ornament). Trained in two runs: DocLayNet (IBM, English, people-labelled), then Nary's rendered
  Khmer pages (official letters, school sheets, receipts, forms, columns, tables, worksheets) with
  some DocLayNet. Scores: DocLayNet validation (1,000 pages) mAP@0.5 54.1% (paragraph 89%, table 87%,
  list item 84%, heading 73%); rendered Khmer validation pages 99.2% (these look like the training
  pages, so this number is too kind).
- `layout=True` (`nary page.jpg --layout`, `nary.read_page(..., layout=True)`): each page also gets
  `regions` (label, box, score, reading order, line ids), each line its `region`, and `to_markdown()`
  writes headings (`#`, `##`), list items, tables as Markdown tables (rows and columns from the line
  positions), "Key : value" fields as `**Key:** value`, captions in italics and pictures, stamps and
  signatures as placeholders. The text is the same with and without layout.
- Clean-up around the detector (`nary.structure`): boxes of the same label found twice are merged; a
  table found around one column (a receipt's prices) is widened to the lines in its rows and the
  item lines under them; dotted separator lines are left out of the Markdown; on photos, short text
  outside the document (keyboard keys, desk labels) is left out of the Markdown (it stays in the lines).
- Space: a "Layout (preview)" checkbox draws the regions and fills the Markdown tab with the structure.
- Known weak spots: photos and receipts (no photos in the layout training data yet), captions (30%
  AP), pictures (56%), DocLayNet-style page headers and footers (46% and 60%; Khmer pages use
  "header" for the ministry block). A photo-augmented retrain and v0.3.0's real-page scores come next.

## v0.2.3 (December 2026): maths symbols and better confidence

New reader; the detectors are unchanged and the code changes are small.

- New reader (Retrain D, `phase2_d_small`): 175 new output units (3,775 -> 3,950): super- and
  subscripts (x², H₂O, 10⁻³), circled numbers ①-⑳, maths operators (± ≤ ≥ ≠ ≈ ∑ ∫ √ ∠ ⊥), sets and
  logic (∈ ⊂ ∪ ∀), arrows (→ ⇒ ⇌), Greek letters, units (ℓ ℃ ‰) and list and form marks (● ■ ☐ ✓).
  Trained on Nary's own rendered maths worksheet and symbol lines and on fill-in (dot leader) lines
  drawn again after two font bugs were fixed (OdorMeanChey drew "." and ":" as nothing; Bayon and
  Koulen drew lowercase Latin as capitals). Look-alikes are written one way (− -> -, µ -> μ, ⋅ -> ·,
  ∆ -> Δ, ✔ -> ✓, ✘ -> ✗).
- Dev results against the v0.2 reader, same detector and page code: rendered maths lines 1.51% CER
  (could not be read before), rendered pages 1.43% -> 1.40%, newspapers 6.91% -> 6.84%, sign photos
  line CER 7.74% -> 7.61%, KhmerEduDoc dev 14.65% -> 14.67% (unchanged).
- Confidence refitted for the new reader: 48% of lines (was 42%) reach >= 0.9 and 95.6% of those are
  read right (was 95.5%); AUROC 0.834 -> 0.846.
- Photo detector: still not shipped. `detect_photo2b` (fine-tuned on KhmerST and wild_khmer train
  photos with self-labels for their unlabelled text, 90-degree turns) found more lines on both dev photo
  sets (held-out wild_khmer photos 57.5% -> 71.0%, KhmerST 63.2% -> 74.0%), but on the locked KHOB
  Level 2 photos it found 77.43% of lines (v0.2.0: 79.05%) with page CER 21.31% unordered (16.96%), so
  it failed the rule fixed before scoring (docs/RELEASE_v0.2.3.md). Photo detection moves to v0.4.
- Locked tests (scored once): KHOB Level 1 page CER 4.36% -> 4.26% (lines found 96.51%), KhmerEduDoc
  test_setA 14.52% -> 14.49%, test_setB 6.09% -> 6.02%; KHOB Level 2 recall 78.51% (79.05%), line CER
  5.67% -> 4.89%, page CER 16.96% -> 16.23%; KHOB line CER 5.71% -> 5.63%, wild_khmer 14.99% -> 14.24%, Thareah 22.94% -> 22.40%.
- Training (no released model yet): layout detector code for v0.3 (`nary.layoutdet`), rendered layout
  pages with region labels, DocLayNet conversion.

## v0.2.2 (December 2026): photos and vertical text

No new model files; the same reader and detector as v0.2.0.

- New text type `auto` (`--modality auto`, `modality="auto"`): every line is read as print and as
  scene and the more confident read is kept. Sign photos (khmerst_dev): line CER 7.74% -> 7.15%;
  newspapers unchanged; about 2x slower, so `print` stays the default.
- Vertical text: a line much taller than wide (2.5x on pages, 1.2x for `--lines`) is also read
  turned 90 degrees each way, and the turned read is kept when it is clearly more confident.
- A box that runs off the image and reads as dots or dashes only ("…") is dropped.
- Detector: a line that the second, larger pass splits into pieces is kept whole (fewer cut and
  doubled boxes on signs). khmerst_dev recall 62.57% -> 63.16%, line CER 8.37% -> 7.74%.
- Space: "auto" text type, real error messages instead of "Error", RGBA and odd images in the
  Single line tab, a tip to use scene or auto for photos.
- Optional second detector for photos: `PageReader(photo_detector=...)` / `nary --photo-detector
  PATH` use it for `scene` and `auto` pages (at 1280 px). None is shipped yet: the fine-tuned
  `detect_photo` was much better on dev sign photos (lines found 63.2% -> 76.9%), but on the locked
  KHOB Level 2 photos it found 78.51% of lines (v0.2.0: 79.05%) and fewer label characters, while
  reading the lines it found better (line CER 5.67% -> 4.64%). See docs/DETECT.md.
- Training (no released model yet): partly labelled photo pages for the detector (KhmerST,
  wild_khmer), `init_from` fine-tuning, DocLayNet layout conversion for v0.3.

## v0.2.1 (December 2026): page fixes, lighter install

No new model files; the same reader and detector as v0.2.0.

- Lighter install: `pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr"` no longer
  pulls torch, lightning or hydra (moved to the `train` extra), and only the 14 MB int8 reader is
  downloaded (`model.onnx` only with `--fp32`).
- Red stamps: red stamp-like shapes are removed before reading documents (`red="auto"`, the default
  for print; `--red drop|keep` to change it). Dev pages with a stamp over text: page CER 3.86% -> 1.48%.
- List markers (①, bullets) boxed on their own are joined to their line.
- Junk lines (an ornament read as "tb", empty reads) are dropped.
- Dense lines are re-read at 0.6 for photos and handwriting (0.75 for documents), as in v0.1 for photos.
- `scripts/predict_pages.py` uses the same pipeline as `nary.read_page` (`nary.page.read_lines`).
- Space: runs on the container's real CPU count (was 4x slower), red-ink option.

## v0.2.0 (December 2026): page reader

Nary now reads whole pages, not only cropped lines.

- `nary.read_page()`, `nary.read_pdf()`, `PageReader` and `Page` (text, Markdown blocks, JSON with
  boxes, reading order and confidence per line). The `nary` command takes images and PDFs;
  `nary --lines` keeps the v0.1 one-line-per-image mode.
- Line detector: a 1.2M-parameter DBNet-style model (4.7 MB ONNX), with a second pass at up to
  2048 px for small print.
- Reading order: deskew, columns and gutters, tables and forms row by row, letter and exam headers.
- Calibrated confidence per line (lines at >= 0.9 are 95.5% right on dev pages).
- PDFs: Khmer text layers are used directly; image-only and legacy-font pages are read from the image.
- Reader retrained (Retrain C): real scanned textbook lines from KhmerEduDoc (pseudo-labelled), fill-in
  lines with dot leaders, and runs of 4+ dots read as one "…".
- Results: KHOB Level 1 page CER 4.36% in reading order; KHOB line CER 5.71% (v0.1: 5.86%).
  Scene text is slightly weaker than v0.1 (wild_khmer 15.57% vs 14.62%). See docs/MODEL_CARD.md.
- Models download from `Nary-ocr/nary-ocr-small` on first use: reader files at the top, detector in
  `detector/`. The v0.1 files stay available at the Hub tag `v0.1.0`.

## v0.1.0 (2026): line reader

First release: an 8.0M-parameter Khmer text-line reader (int8 ONNX, 14 MB), KHOB CER 5.86%.
