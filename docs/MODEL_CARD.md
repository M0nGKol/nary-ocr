---
license: cc-by-nc-4.0
language: [km, en]
pipeline_tag: image-to-text
library_name: onnx
tags: [ocr, khmer, onnx, cpu, ctc, text-recognition, text-detection, document-ai]
datasets: [Nary-ocr/nary-synth]
---

# Nary OCR Small (v1)

Khmer documents into text and data. A small OCR model and document reader, trained from scratch, that runs on a laptop CPU.
[Try the demo](https://huggingface.co/spaces/Mongkolek10/nary-ocr), or see the code on
[GitHub](https://github.com/M0nGKol/nary-ocr).

| Part | What you get | State |
|---|---|---|
| Text | Lines of a photo, scan or PDF, in reading order, each with a calibrated confidence | Ready for printed documents |
| Layout (`layout/`) | Titles, paragraphs, tables, form fields, stamps, signatures; structured Markdown | Beta |
| Formulas (`formula/`) | A formula on a line of its own as LaTeX | Preview |
| Named fields (rules, no model) | Receipts, invoices, letters, forms and certificates as JSON, or your own fields | Preview |

- **Lines:** 2.20% of the characters wrong on KHOB document lines (standard CER); **5.63%** on all of KHOB, street photos
  included, with KHOB's own formula (95% interval 4.81-6.75%).
- **Pages:** KHOB Level 1 (government letters) **4.26% page CER** in reading order, 96.5% of lines found;
  KhmerEduDoc test_setB 6.02%, test_setA 14.49%.
- **Layout:** 59.3% mAP@0.5 on 53 real Khmer pages.
- **Fields:** **74.1%** (F1) on 19 phone photos of real receipts, bills and forms at first look. Check the values before you use them.
- **Small:** 20.0M parameters and 62 MB for everything: line detector 1.2M, text reader 8.1M (14 MB int8), layout detector 2.5M,
  formula reader 8.2M. Text only is 19 MB. About 0.3-1 s per A4 page on a MacBook CPU (all cores), 1.3 s on one core.
- **Confidence you can use:** lines at confidence >= 0.9 are read right 95.6% of the time on the dev
  pages (48% of lines reach 0.9; calibration error 0.031).

**Need something smaller?** [Nary OCR Tiny (preview)](https://huggingface.co/Nary-ocr/nary-ocr-tiny) has a text reader of about half
the size. It is for printed text only, and gets 4.76% of the characters wrong on the KHOB document lines where Small gets 2.20%.

## How to use

```bash
pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr"   # no torch needed
nary letter.jpg                              # text in reading order (models download on first use)
nary letter.jpg --format md                  # paragraphs as blocks
nary report.pdf --pages 1-3 --format json --out results/
nary sign.jpg --modality scene               # print | scene | handwriting
nary line.png --lines                        # one cropped line per image
nary receipt.jpg --layout --format md        # headings, tables, key: value fields (beta)
nary receipt.jpg --format fields             # shop, date, goods, total, ... as JSON (preview)
```

```python
import nary
page = nary.read_page("letter.jpg")          # path, PIL image or numpy array
print(page.to_text())
for line in page.lines:                      # {id, polygon, text, confidence, unsure, order}
    print(round(line["confidence"], 2), line["text"])
pages = nary.read_pdf("report.pdf")          # the PDF's own text is used where it is right
page = nary.read_page("receipt.jpg", layout=True)   # page.regions, structured to_markdown()
page.to_fields()                             # named fields, each with the lines it was read from
page.to_fields(schema={"fields": {"room": {"names": ["បន្ទប់", "Room"]}}})   # your own fields
```

## What it does

1. **Detects lines** with a small DBNet-style network (grey input, long side 1024 px; a second pass
   at up to 2048 px when small print is missed).
2. **Orders them** with rules: deskew, column and gutter search (also tilted, in photos), tables and
   label/value forms row by row, letter headers (ministry block, then date block), exam headers.
3. **Reads each line** with the text reader (CTC, whole Khmer clusters as output units), re-reading
   very dense lines at twice the width.
4. **Scores each line**: a logistic model on the reader's frame probabilities and the line length,
   fitted on dev pages, gives the chance that the line is read right.
5. **Clean-up:** list markers (①, bullets) boxed apart are joined to their line, junk reads (an
   ornament read as "tb") are dropped, and on documents red stamp-like shapes are removed before
   reading (`--red keep|drop` to change it).
6. **PDFs:** pages are rendered at 200 dpi and read. Lines where the PDF's own text agrees with the page use it
   (the hidden text of most Khmer PDFs is broken). Text layers that look like legacy Khmer fonts
   (Limon, ABC: Latin letters only) are flagged.

## Results

Page CER = edit distance between the page text in reading order and the truth, lines joined by
newlines, runs of 4+ dots counted as one character. All runs: int8 reader, float detector, CPU.

KHOB and the KhmerEduDoc test sets were never used for training. Each version was scored on them once, at its release; one photo
detector was dropped after it did worse on KHOB Level 2. The text scores on this page are from December 2026, with the same text
reader and line detector as version 1.
Scores of older versions: [CHANGELOG](https://github.com/M0nGKol/nary-ocr/blob/main/CHANGELOG.md).

| Test set | Pages | Detection F1 | Line CER | Page CER, in order |
| --- | --- | --- | --- | --- |
| KHOB Level 1 (government letters, 4 versions each) | 58 | 93.17% (recall 96.51%) | 2.18% | **4.26%** |
| KHOB Level 2 (photos, partly labelled) | 800 | recall 78.51% | 4.89% | 16.23% (unordered) |
| KhmerEduDoc test_setA (educational pages) | 60 | - | - | 14.49% |
| KhmerEduDoc test_setB (documents 1952-2003) | 100 | - | - | 6.02% |

With the true line boxes instead of the detector, KHOB Level 1 page CER is 2.02%, so about half of
the page error comes from finding the lines. Reading order agreed with the truth on 99.76% of line
pairs. KHOB Level 1 by source (page CER): Messenger 3.27%, scanner 3.52%, scanner app 4.42%, PDF 5.74%.
Detection precision on KHOB is a lower bound: KHOB's boxes may not cover all printed text on a page.

| Dev set (used for decisions) | Pages | Detection F1 | Line CER | Page CER, in order |
| --- | --- | --- | --- | --- |
| Rendered pages (6 layouts, 4 styles) | 100 | 99.85% | 0.53% | 1.40% |
| KhmerEduDoc dev (real scans, text only) | 293 | - | - | 14.67% |
| Rendered newspapers (jonny122 validation) | 41 | 95.09% | 5.35% | 6.84% |
| KhmerST photos (partly labelled) | 155 | recall 63.16% | 7.61% | - |
| Rendered maths and symbol lines (line reader only) | 1,000 lines | - | 1.51% | - |

KhmerEduDoc page CER is against Gemini transcripts that include page furniture and their own
conventions, so it overstates reading errors; tables are its weakest part.

### KHOB lines, two formulas

KHOB's own formula averages over the lines, so short lines weigh more; use it to compare with other KHOB results. Standard CER is
all edits divided by all characters, the usual definition. Same predictions, lines cropped with their true boxes:

| KHOB lines | Lines | KHOB's own formula | Standard CER |
| --- | --- | --- | --- |
| PDF | 459 | 2.76% | 1.63% |
| Messenger | 408 | 2.78% | 1.96% |
| Scanner | 466 | 3.17% | 2.29% |
| Scanner app | 470 | 4.69% | 2.89% |
| **All documents (Level 1)** | 1,803 | 3.37% | **2.20%** |
| Street photos, day | 1,332 | 3.93% | 4.52% |
| Street photos, night | 883 | 12.81% | 10.70% |
| **All** | 4,018 | **5.63%** | 3.77% |

Standard CER is counted after Nary's text normalization; without it, the documents are 2.48%.

### Other line tests

Single cropped lines, KHOB's own formula:

| Test set | Kind | Lines | Wrong characters |
| --- | --- | --- | --- |
| KHOB, only lines whose text is not in the training data | print | 2,325 | 7.81% |
| KhmerST (last 10% of photos) | signs | 357 | 5.68% |
| wild_khmer test | signs and street photos | 2,802 | 14.24% |
| Thareah test | handwriting | 289 | 22.40% |
| SoyVitou (10%) | handwriting | 420 | 5.89% |

Speed on an Apple-silicon MacBook (int8 reader, float detector; seconds per page, text only, without layout;
measured in December 2026 with a reader 1% smaller than this one):

| Pages | Size | Lines | All cores | One core | Time split (detect / order / read) |
| --- | --- | --- | --- | --- | --- |
| Rendered A4 documents | 1240x1754 | 34 | 0.34 s | 1.28 s | 15% / 2% / 83% |
| Newspapers | 800x1070 | 30 | 0.65 s | 2.53 s | 10% / 1% / 88% |
| Phone photos | 3468x4624 | 17 | 0.43 s | 1.66 s | 76% / 0% / 23% |

## Layout detector (beta)

`layout/layout.onnx` (2.5M parameters, 9.8 MB): CenterNet-style (heat, size and offset maps at stride
4) on the line detector's backbone, 17 labels, about 0.15 s per A4 page on 2 CPU threads. Used only
with `layout=True`. Scores (mAP@0.5, the mean AP over labels present):

| Validation set | Pages | mAP@0.5 |
|---|---|---|
| **Real Khmer pages**, labels checked by hand | 53 | **59.3%** |

AP@0.5 per label on the real pages: stamp 91.0, table 85.2, header 76.6, list item 73.6, paragraph 71.8, footer 70.4,
form key 70.0, picture 64.7, form value 61.0, heading 58.6, ornament 52.9, title 52.6, figure 50.6, signature 37.8,
caption 32.3, footnote 0.0 (one box only). The better of two training runs was chosen on these pages, and the labels of 8
pages were corrected before scoring, so the number is a little kind; 40 other
pages stay locked and have not been scored yet. To leave beta, the detector must reach 60% over the labels with 10 boxes or
more (it has 63.3%) and 70% each for paragraph, heading, table, header and footer: heading misses it.

## Formula reader (preview)

`formula/` (8.2M parameters, 33 MB ONNX): a small convolution and attention encoder with a 4-layer decoder that writes
LaTeX. Used with `layout=True` for regions labelled `formula`, loaded for the first page that has one.

| Set | Formulas | Read exactly | Wrong tokens |
|---|---|---|---|
| im2latex-100k test (random 2,000, scored once) | 2,000 | 80.85% | 2.43% |
| Drawn school formulas, a font not seen in training | 500 | 91.4% | 2.66% |

`latex_confidence` does not find single wrong symbols: 99% of the im2latex formulas have 0.9 or more, and 82% of those are
exactly right. Check a formula before you use it. Both sets are drawn by a computer. There is no score on real Khmer pages yet: none of the 53 dev pages has a formula on a
line of its own. Maths inside a sentence or an exam question is not sent to this reader,
and it does not know Khmer letters or digits: a formula with them keeps its plain text. On 65 drawn pages (most
of them from the layout training set) it gave LaTeX for 100 of 104 pure formulas and kept the text for all 29 with Khmer.

## Named fields (preview)

Rules on top of the layout (no model): receipt, invoice, official letter, application form, certificate, or your own list of
fields for any document. Details: [docs/FIELDS.md](https://github.com/M0nGKol/nary-ocr/blob/main/docs/FIELDS.md).

| Set | Pages | Fields: precision / recall / F1 | Goods of a bill: F1 |
|---|---|---|---|
| Drawn pages kept aside | 220 | 95.3 / 87.4 / 91.2% | 84.3% |
| **Real Khmer pages** (also used to write the rules) | 11 | **78.0 / 66.1 / 71.6%** | 84.6% (6 rows on 2 bills) |
| **Real Khmer phone photos, first look** | 19 | **83.2 / 66.9 / 74.1%** | 62.4% (28 rows) |
| **Real receipt photos, CORD v2 test** (Indonesia; totals only) | 100 | **F1 64.9%** | 63.6% (amounts) |

A text value counts as right when it is at least 90% the same as the truth, numbers and dates only when equal. On
photos the rules had not seen, about 5 of 6 values it gave were right, but it found only about 2 of 3 of the values on the paper. The
total was right on 9 of 17 bills (17 of 17 after the rules were changed for them). The true answers of the 19 photos were drafted by an AI model and are still being checked by
hand. Check the values before you use them, amounts above all.

On the 26 test photos of *Khmer Thermal Receipts* (Poch, Den and San, Paragon International University, 2026, CC BY 4.0), the total
was found on 88%, the receipt number on 62%, 59% of the rows of goods, and 35% of the quantities. Most of these photos are of two
restaurants, and small. Nothing was trained on them.

## Model

- **Detector:** 1.2M parameters, grey input, 3x7 depthwise kernels, shrink-and-grow text kernels
  (0.3 x line height), trained 30,000 steps on rendered pages and Darayut's official-document pages.
- **Reader:** SVTRv2-style encoder (conv stem, [3, 6, 3] blocks, widths 96/192/256, row-attention
  pooling), 48 px high input, one CTC frame per 8 px, compositional CTC head over 3,950 outputs
  (3,500 Khmer clusters, 270 code points, 5 specials, and 175 maths, symbol and mark units). Trained in
  steps: printed lines first, then real photos, handwriting, scanned textbook lines and fill-in (dot leader) lines, then rendered
  maths worksheet and symbol lines. Runs of 4+ dots are read as one "…".

## Training data

Reader, first step: Chanrith123333/khmer_english_ocr_image_line (CC BY 4.0), Nary-ocr/nary-synth
(CC BY-SA 4.0), SoyVitou/KhmerSynthetic1M (Apache-2.0), jonny122/khmer-newspaper-layout-dataset
(CC BY 4.0), KimkosalYon/khmer-ocr-200k-siemreap-arial (MIT), LazyGreed/khmer_img2txt_200K (MIT),
Sokheng/khmer-synthetic-ocr-v1-100k (CC BY 4.0), SoyVitou/62k-images-khmer-printed-dataset (MIT),
krotreaksmey/khmer-text-book (MIT).

Reader, later steps: KrorngAI/KhmerST (MIT), vichetkao/wild_khmer (CC BY-NC 4.0, used with the
author's written permission), Thareah/khmer-handwriting (MIT), SoyVitou/khmer-handwritten-dataset-4.2k
(MIT), **CADT-IDRI/KhmerEduDoc** (CC BY-NC 4.0, gated: 45,072 line crops from 20 of its training
files, labelled where Nary's page reader and the dataset's Gemini page transcripts agree exactly;
the crops are not redistributed), and Nary's own rendered fill-in lines and maths
worksheet and symbol lines (STIX Two and DejaVu fonts for the symbols).

Detector: Nary's own rendered pages (khmer-renderer) and Darayut/khmer-textline-dataset v1 and v2 (MIT).

Layout detector: DocLayNet v1.2 (IBM, CDLA-Permissive-1.0; every third training page), Nary's own
rendered Khmer pages with region labels (the renderer code is private), BaFCo (Bangladeshi forms, CC BY-NC 4.0),
CORD v2 (receipts, CC BY 4.0), and 401 real pages from
[Open Development Cambodia](https://data.opendevelopmentcambodia.net) (CC BY and CC BY-SA), with region labels drafted by an AI model and checked by hand. The pages are not redistributed.

Formula reader: im2latex-100k (CC0-1.0), the same formulas drawn again in other fonts, and random school formulas.

Test sets, never used for training: KHOB (EKYC Solutions with Prudential
Life Assurance Cambodia and Paragon International University) and KhmerEduDoc test_setA/test_setB.

## License and credits

The weights are **CC BY-NC 4.0** (non-commercial), because wild_khmer and KhmerEduDoc (text reader) and
BaFCo (layout detector) are CC BY-NC 4.0. The code is MIT: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr).

Thanks to CADT-IDRI for KhmerEduDoc (its page transcripts were written by Gemini), to the author of
wild_khmer, and to every dataset author listed above.

## Limitations

- **Sign and street photos:** the detector finds only about 63% of labelled sign text (KhmerST) and
  about 79% of labelled lines in KHOB street photos (it was trained on documents). Use it on photos with care.
- **Receipts:** the text reader was not trained on real receipt photos. Faded, folded or small print is often misread.
- Night photos (13% line CER) and free handwriting (Thareah, 22%) are still the reader's weakest areas.
- **Tables** come out as rows of cells in reading order without `layout`. With `layout=True` (beta)
  tables get real cells from their drawn lines or column gaps, with merged cells. Digits under a stamp can
  still be read wrongly with high confidence. The layout detector misses many signatures and captions, and
  can miss a table, above all in photos.
- **Maths:** symbols are read as Unicode (x², H₂O, ①, ±, ≤, →); with
  `layout=True` a formula on a line of its own is read as LaTeX (preview). Fractions and roots inside a sentence are not.
- **Legacy-font PDFs** are read from the image; converting Limon/ABC text layers is planned.
- **Handwriting** on whole pages is untested; single handwritten lines work (see the line results).
- Confidence was fitted on dev pages: it is reliable for printed pages, rougher for photos (216
  photo lines in the fit; calibration error 0.109 on photos vs 0.029 on rendered pages).

## Citation

```bibtex
@software{chan2027nary,
  author  = {Chan Ekmongkol},
  title   = {Nary OCR: a small Khmer OCR model trained from scratch},
  year    = {2027},
  version = {1.0.0},
  url     = {https://github.com/M0nGKol/nary-ocr}
}
```
