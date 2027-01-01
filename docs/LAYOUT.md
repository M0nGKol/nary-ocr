# Layout detector (v0.3)

The line detector finds text lines. The layout detector finds the **regions** a page is made of
(title, heading, paragraph, list item, table, formula, header, footer, form key and value, caption,
footnote, picture, figure, stamp, signature, ornament), so Nary can put lines in reading order,
build tables and forms, and write JSON v2 / Markdown.

| | |
|---|---|
| Code | `src/nary/layoutdet/` (model, targets, dataset, train, metrics, infer) |
| Config | `configs/layout.yaml` |
| Data | `scripts/prepare_layout.py` (DocLayNet), `scripts/layout_data.py` (rendered pages, Hub tars) |
| Colab | `notebooks/colab_layout.ipynb` |
| Tests | `tests/test_layoutdet.py` |

## Model

CenterNet-style, anchor free, one pass, CPU sized:
- the line detector's backbone and FPN (`nary.detect.model`), plus a context block of dilated depthwise
  convolutions (dilations 2, 4, 8) at stride 32, so a cell sees most of an A4 page;
- three heads at stride 4: `heat` (one map per label, the region centre), `size` (log width and height)
  and `offset` (centre inside the cell);
- `small` has 2.5M parameters (`tiny` 0.4M). ONNX output: `layout.onnx` + `layout.json`.

Training targets are TTFNet elliptical Gaussians (`ALPHA` 0.54) on the label's heat map. Loss: focal
loss on heat, L1 on log size (weight 0.1) and offset (1.0) at centre cells only. Decoding: 3 x 3 peaks
above `post.thresh`, then class-agnostic NMS (`post.nms_iou` 0.7), because one area of a page is one
region. Score: AP@0.5 per label and their mean (mAP), plus precision and recall at `post.thresh`.

## Data

| Source | Pages | Labels | Licence |
|---|---|---|---|
| DocLayNet v1.2 (IBM) | 23,032 train (every 3rd), 1,000 val | 11 classes -> `nary.layout.DOCLAYNET` | CDLA-Permissive-1.0 |
| khmer-renderer pages (labels v2) | 6,000 train, 300 val | regions + items (stamp, signature, ornament) | Nary's own (generator code private) |
| Real Khmer pages, hand labelled | 60 dev, 40 **locked test** | all 17 | ours |

The rendered pages come from the renderer, which only releases the dataset, never the code. The
40 real test pages are a locked test set like KHOB: scored only at release.

## Steps

On the Mac, after Retrain D and the photos2 rerun:

```bash
# 1. Render (khmer-renderer, its own venv)
cd ~/Downloads/khmer-renderer && source .venv/bin/activate
export DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix)/lib
L=official=25,school=15,receipt=10,form=10,columns=15,table=10,worksheet=15
python render_pages.py --total 6000 --seed 31 --out data/pages/layout_train --layouts $L --workers 6
python render_pages.py --total 300 --seed 32 --out data/pages/layout_val --layouts $L --workers 6

# 2. Convert (nary-ocr venv): grey JPEG at long side 1024 + layout.jsonl; check a few previews by eye
cd ~/Downloads/nary-ocr && source .venv/bin/activate
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_train --out data/layout/rendered/train --preview 12
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_val --out data/layout/rendered/val

# 3. Pack only the rendered pages and upload (private). DocLayNet is converted on Colab.
python scripts/layout_data.py pack --src data/layout/rendered --out data/layout_tars
hf upload Nary-ocr/nary-layout data/layout_tars . --repo-type dataset --private
```

The tars are named `train-000.tar`, `val-000.tar` and unpack to `data/layout/{train,val}/`; the
notebook unpacks them into `/content/data/layout/rendered/`.

4. Colab: `notebooks/colab_layout.ipynb`, `STEP = 'both'`, L4, run all (about 4.5 hours).
5. Read `Nary-ocr/nary-ocr-ckpt/layout_small/dev/scores.json`, then on the Mac:

```bash
hf download Nary-ocr/nary-ocr-ckpt --include "layout_small/onnx/*" --local-dir outputs/hub
python -m nary.layoutdet.infer draw outputs/hub/layout_small/onnx/layout.onnx data/space_failures/*.png --out outputs/layout_draw
python -m nary.layoutdet.infer score outputs/hub/layout_small/onnx/layout.onnx --pages data/layout/real_dev/layout.jsonl
```

## What "good enough" means for v0.3

On the real dev pages (60 planned, 53 in the end): mAP@0.5 of at least 60% over the labels that appear 10 times or more, and
paragraph, heading, table and header/footer AP each 70% or more. Stamps, signatures and pictures
matter less for reading order; they are reported but are not a gate. On rendered val the numbers will
be much higher; that is expected and is not the gate.

## Smoke test (CPU)

```bash
python -m nary.layoutdet.train trainer=cpu data.max_pages=8 data.batch_size=4 data.workers=0 \
  data.long_side=[512,640] data.val_long_side=640 schedule.max_steps=30 eval.every_n_steps=30
```

Checked on 21 Dec 2026: 8 rendered pages, 400 steps at long side 512, EMA 0.5, scored on the same
pages: mAP@0.5 100%, recall 98%. The pipeline learns; real numbers come from Colab.

## Results (25 Dec 2026)

`layout_pre`: DocLayNet only, 20,000 steps on an L4 (bf16, batch 16). Validation (400 DocLayNet pages)
at step 18,000: mAP@0.5 57.6% (paragraph 88%, table 84%, list item 82%, header 73%, picture 71%,
footer 71%, heading 70%, caption 30%).

`layout_small`: from `layout_pre/best.ckpt`, 12,000 steps on DocLayNet (0.3) and rendered Khmer pages
(0.7). Steps 0-9,000 on an L4; 9,000-12,000 resumed from the Hub `last.ckpt` on a T4 (`trainer=l4
trainer.precision=16-mixed trainer.compile=false data.batch_size=8 data.val_batch_size=4`: the T4 has
no bf16 and 16 GB). Final ONNX model (`Nary-ocr/nary-ocr-ckpt:layout_small/onnx`, 9.8 MB, the same as
torch to 1.4e-7), 168 ms per A4 page on 2 Colab CPU threads:

| Label | DocLayNet val (1,000 pages) | Rendered val (300 pages) |
|---|---|---|
| title | 1.1% (17 regions) | 100.0% |
| heading | 72.7% | 100.0% |
| paragraph | 89.1% | 99.8% |
| list_item | 84.4% | 99.6% |
| table | 87.2% | 100.0% |
| formula | - | 100.0% |
| header | 46.1% | 99.6% |
| footer | 60.2% | 100.0% |
| form_key / form_value | - | 100.0% / 100.0% |
| caption | 31.6% | - |
| footnote | 12.4% (17 regions) | - |
| picture | 56.2% | - |
| stamp / signature / ornament | - | 100.0% / 100.0% / 91.0% |
| **mAP@0.5** | **54.1%** | **99.2%** |

Reading: the Khmer labels are learnt (rendered pages, but these look like the training pages, so
99% is too kind). DocLayNet header and footer fell from 73% and 71% (`layout_pre`) because Khmer pages
use "header" for the ministry block and the rendered pages are 70% of training; picture fell from 71%
to 56% because the rendered pages have no pictures or logos.

First real page (a phone photo of a KOI Thé receipt on a keyboard, 25 Dec): found the logo, the shop
name, the address block, the field names and values, WALK-IN and the customer name, the totals block
as a table, the VAT line and the ticket number, and ignored the keyboard except one weak box. It
missed most of the item table (a box around the Price column only), the Subtotal line and the field
labels (keys as paragraphs, values as list items), with confidences of 0.3-0.7. Cause: no photos and
no receipts like this in the training data.

## Page structure (v0.3.0 beta): `nary.structure`

`PageReader(layout=True)` runs the layout detector on the page (with red ink kept, so it sees stamps)
next to the line reader, then:

1. `clean`: regions of the same label overlapping by 70% of the smaller box are merged (one region
   found twice).
2. `grow_tables`: a table box takes in the lines in its rows (left and right, up to half its width
   away, repeated as it grows), the lines within one line height below it or sticking out of its
   bottom edge, and above it only lines of no region (or lines mostly inside its top edge), so a title
   or caption above a table stays out. Lines outside every region and one-line paragraphs / list
   items can be taken in (an item's extra lines); a whole paragraph under a table stays out, and
   dotted separators stop it. The receipt's Price-column table grew to the whole item table; the
   score-sheet example's last row, cut by the detector's box, is taken in.
3. `attach`: each line goes to the region covering at least half of it (the smaller region on a tie; text under a stamp
   or signature goes to the region below it);
   regions are ordered by their first line in the reading order; a region without lines (picture,
   stamp) goes after the nearest line above it in its own column.
   `mark_lists`: a paragraph whose first line starts with a list marker becomes a list item. A date, a decimal,
   an abbreviation (គ.ជ.ប) or a hyphenated word is not a marker, and a numbered heading stays a heading.
4. Form fields (`nary.forms`): `cuts` splits a line that runs over a field name and its answer at the free space
   between the two regions (never through a word, and not a sentence with two or more blanks) and each part is
   read again; `fill` makes a region of the text beside a lonely field name or answer; `pairs` joins each answer to
   the nearest field name on its left in the same row, else to the one just above. On 73 rendered forms,
   receipts and invoices not used while writing the rules: 89.1% of 587 fields right (51.4% in v0.3.0b4; same
   text when 80% of the letters agree), 80.6% to the letter (46.5%).
5. Tables (`nary.tables`), see below. `link_captions` joins a caption to the table, picture or figure just
   above or below it (`caption_of` / `caption`).
6. `markdown`: title `#`, heading `##`, list item `- `, table as a Markdown table, or as HTML when it has
   merged cells, `form_key` + `form_value` and "Key : value" line pairs
   as `**Key:** value`, caption and footnote in italics, picture / stamp / signature as placeholders.
   Dotted separators are dropped. Lines outside every region stay, as plain paragraphs.
7. Background in photos: short lines (12 characters or fewer) outside every region, and pictures, that are
   surrounded by something much darker than the page (`page.around_dark`: keyboard keys, a desk), and lone
   doubtful regions away from the document (`main_cluster`), get `background: true` and are left out of the
   Markdown. They stay in the JSON. On 46 real pages 9 text lines are missing from the Markdown (212 in v0.3.0b4).

The text (`to_text()`, the lines) is the same with and without layout, except inside tables with
drawn lines (see "Table cells") and in form fields, where a line may be cut in two. Tests: `tests/test_structure.py`,
`tests/test_tables.py`.

### Table cells: `nary.tables`

First `snap` moves a found table box to the connected group of long drawn lines it overlaps by half or more
(v0.3.0b5): on the real dev pages most boxes then overlap the labelled ones by 94-99% (67-99% before). Text regions
inside a moved box are cells and go.

1. **Drawn grid.** Long thin filters find the horizontal and vertical lines; every closed area between them is
   a cell, so a merged cell is just a bigger area and wrapped text stays together. The grid is straightened
   with its four corners, and its lines are numbered from cell to cell, so a bent photo may drift. Lines that
   only a stamp, a watermark or a scribble makes are taken out again.
2. **No vertical lines.** Columns come from the empty gaps between texts, rows from the texts' heights and any
   horizontal lines or shaded rows. A lone text just under an item (an option, the English name) joins it; a
   label with only an amount at the end of the table spans the columns before it; a wide name over several
   column names makes a two-row heading.

The drawn grid also helps the reading (`PageReader.read`): `cuts` splits a text box at a drawn line, `short`
makes a box longer when its text goes on, `missed` finds cells with ink where the line detector found nothing.
Each new piece is read on its own and kept only when the reader is sure enough. `loose` (v0.3.0b6) reads a text again
when its box cuts its letters, and `gaps` finds a lone number in a table without vertical lines.

A thick outer frame, or a smaller box that hangs under the grid (an invoice's total), confuses the first way. When a
table has one of these, its grid is looked for a second time: solid bars thinner than a text line count as lines, and
the text beside the hanging box stays outside the table. That result is taken only when it is a clean grid (v0.3.0b6).

`unread` (v0.3.0b6) lists the boxes of ink in cells that have no text: handwriting the reader could not read, ticks.

Each cell also keeps how its text sits in it: `align` (`center`, `right`; left when missing), `valign` (`top`,
`bottom`; middle when missing) and new lines that were meant (not text that wrapped). The HTML tables and the
viewer show them; a Markdown table can only align whole columns.

Tested on rendered tables with the right text (`val2`, `val3_forms`, `val3_damage`), so only the structure
counts. "Exact": every cell, its row, column and spans are right.

| Rendered tables | Exact before | Exact now |
|---|---|---|
| 245 tables looked at while writing the rules | 15.9% | 95.1% |
| 245 other tables | 18.8% | 92.2% |

On the 19 tables of the 53 real dev pages (labelled boxes, Nary's own detector and reader), 16 have the right
rows, columns and merged cells, checked by eye. Wrong: a receipt with a shaded heading, a small blurred
electricity bill, and one form with an extra thin column where a watermark crosses it.

### Pictures and figures as files

`images=folder` in `read_page` / `read_pdf` / `PageReader.read`, or `nary ... --out out/ --images`: each `picture`
and `figure` region is cut out of the page in colour and saved as `<name>.figure-1.png`; the region gets
`image`, and the Markdown `![figure](images/...)` with any text read inside it as a quote under it. Without
it nothing changes: `*[figure]*`.

## Retrain 2: more kinds of documents, and photos (`layout_small2`)

Why: the first rendered set had 7 page kinds, all without logos, pictures or captions, and its forms put "name:
value" in one box. The current model on 300 pages of the second set and on the same pages as phone photos:

| Validation set | mAP@0.5 of `layout_small` |
|---|---|
| Old rendered pages (`val`) | 99.2% |
| Second set (`val2`) | 41.9% |
| Second set as phone photos (`val2_photo`) | 19.9% |

(form_key 8%, form_value 2%, figure 0%, title 25%, table 75% on `val2`.) These are still our own drawings: the
gate stays the 60 real dev pages. Measured on a small trial render; the numbers for the real `val2` come from
the Colab run.

What is new:
- **Second set** (khmer-renderer, `layouts2.py`): receipts (logo, two-language fields and headers, option lines,
  totals, QR code), invoices, payment slips, letters with a letterhead, forms (one box per field name and per
  value or empty slot), tables (merged and two-row headers, borderless, striped), reports (charts, captions,
  footnotes), news pages, textbook pages (diagrams), certificates, posters. Labels follow the guide for the
  real pages. QR codes and barcodes are `figure`.
- **Photos on the fly** (`nary.layoutdet.photo`): 35% of the rendered and 15% of the DocLayNet samples become
  phone photos, 15% slightly turned scans; about 15 ms a page instead of 7.
- DocLayNet's "picture" (it also holds logos and charts) no longer teaches that a logo is not a `figure`.

```bash
# 1. Render (khmer-renderer, its own venv): about 10-20 minutes and 2-3 GB for the training pages
cd ~/Downloads/khmer-renderer && source .venv/bin/activate
export DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix)/lib
L=receipt2=14,invoice=9,slip=5,letter2=14,form2=13,table2=8,report=9,news=9,school2=9,certificate=5,poster=5
S=clean=50,messenger=15,scan=25,photo=10
python render_pages.py --total 8000 --seed 41 --out data/pages/layout2_train --layouts $L --styles $S --format jpg --workers 6
python render_pages.py --total 300 --seed 42 --out data/pages/layout2_val --layouts $L --styles $S --format jpg --workers 6 --preview 12

# 2. Convert (nary-ocr venv), and make the photo validation set; look at the previews
cd ~/Downloads/nary-ocr && source .venv/bin/activate
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout2_train --out data/layout/rendered/train2 --preview 12
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout2_val --out data/layout/rendered/val2
python scripts/layout_data.py photos --src data/layout/rendered/val2 --out data/layout/rendered/val2_photo --preview 12

# 3. Pack and upload (private); the old tars do not change
python scripts/layout_data.py pack --src data/layout/rendered --out data/layout_tars
hf upload Nary-ocr/nary-layout data/layout_tars . --repo-type dataset --private
```

4. Push the dev repo, then Colab: `notebooks/colab_layout.ipynb`, `STEP = 'small2'`, `GPU = 'L4'` (or `'T4'`), run all.
   8,000 steps from `layout_small/best.ckpt`.
5. Good enough to go on: `val2` at least 85%, `val2_photo` at least 70%, DocLayNet not more than 3 points under its
   54.1%. Then the KOI receipt photo by eye, then the 60 real dev pages (the gate).

Next after that: table cells and merged headers; key-value pairs from the detector's form_key / form_value
boxes by position.

## The detector of v0.3.0b4 (`layout_small4`)

Three runs on a rented RTX 4090 (28 Dec 2026), scored on the 53 real dev pages (labels checked by hand):

| Run | Steps | Trained on | mAP@0.5 |
|---|---|---|---|
| `layout_small` (v0.3.0b1 to b3) | | DocLayNet, first rendered set | 24.0% |
| `layout_small2` | 8,000 | + second rendered set | 32.0% |
| `layout_small3` | 8,000 | + damaged pages, handwriting, forms (`configs/layout_small3.yaml`) | 42.6% |
| `layout_small4` | 2,000 | + 256 real pages, 45% of the samples (`configs/layout_small4.yaml`, `scripts/real_pages.py`) | **49.1%** |

| Label | `layout_small` | `small2` | `small3` | `small4` | Goal for v0.3.0 |
|---|---|---|---|---|---|
| paragraph | 57.8 | 61.9 | 63.9 | 65.4 | 70 |
| heading | 40.5 | 39.2 | 33.0 | 51.4 | 70 |
| table | 78.4 | 87.9 | 90.6 | 83.5 | 70 |
| header | 38.4 | 45.4 | 57.7 | 60.7 | 70 |
| footer | 41.8 | 42.9 | 52.2 | 70.0 | 70 |
| stamp | 0.0 | 5.2 | 70.8 | 95.8 | |
| signature | 0.0 | 3.1 | 6.2 | 13.1 | |
| form_key | 1.1 | 21.9 | 43.3 | 28.7 | |
| form_value | 0.0 | 12.6 | 25.2 | 22.4 | |
| all labels present | 24.0 | 32.0 | 42.6 | 49.1 | |
| labels with 10 boxes or more (the goal is set on this one) | 25.5 | 34.1 | 45.4 | 52.4 | 60 |

The two totals differ only by `footnote`, which has a single box on these pages.

The real training pages are nearly all government documents, and only two have form fields, so the last run lost
some of them again. Next: real forms, receipts, school pages and signed letters, and better rendered signatures.

## The detector of v0.3.0b7 (`layout_small5`)

Two runs on a rented RTX 4090 (1 Jan 2027), both from `layout_small4`, with 107 more real pages, 5,000 rendered pages
of the kinds v0.3.0b4 failed on (bills, exam papers, blank forms, plain letters, brochures) and a small share of real
forms (BaFCo) and receipts (CORD). `layout_small6` is a short second run with more weight on real pages: no better.
Averaging the weights of both is no better either.

Scored on the 53 real dev pages after their labels were brought in line with docs/LABEL_RULES.md (8 pages changed), so
`small4` has other numbers here than in the table above:

| Label | `small4` | **`small5`** | `small6` | Goal |
|---|---|---|---|---|
| paragraph | 64.0 | 71.8 | 68.6 | 70 |
| heading | 55.4 | **58.6** | 58.1 | 70 |
| table | 83.5 | 85.2 | 93.3 | 70 |
| header | 65.6 | 76.6 | 75.4 | 70 |
| footer | 70.0 | 70.4 | 68.1 | 70 |
| title | 36.3 | 52.6 | | |
| list_item | 69.4 | 73.6 | | |
| form_key | 29.1 | 70.0 | | |
| form_value | 22.4 | 61.0 | | |
| signature | 13.1 | 37.8 | | |
| caption | 40.0 | 32.3 | 30.2 | |
| all labels present | 49.9 | 59.3 | | |
| labels with 10 boxes or more (the goal is set on this one) | 53.2 | **63.3** | 62.1 | 60 |

The total is over its goal and heading is not, so v0.3.0 stays a beta. The detector finds 99% on rendered pages of the
kinds it was trained on: more of those will not help, new real pages with headings, captions and signatures will.
