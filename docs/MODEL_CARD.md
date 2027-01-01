---
license: cc-by-nc-4.0
language: [km, en]
pipeline_tag: image-to-text
library_name: onnx
tags: [ocr, khmer, onnx, cpu, ctc, text-recognition, text-detection, document-ai]
datasets: [Nary-ocr/nary-synth]
---

# Nary OCR Small (v0.5 beta: page reader, layout, formulas, named fields as JSON)

A small Khmer OCR model trained from scratch that runs on a laptop CPU. v0.2 reads **whole pages**:
it finds every text line, puts the lines in reading order, reads them, and gives each line a
calibrated confidence. v0.1 read single cropped lines only. v0.2.3 adds a reader that reads maths
symbols (x², H₂O, ①, ±, ≤, →, Greek letters) and gives better-calibrated confidence. **v0.3.0 beta
adds a layout detector as a preview** (`layout/`): regions such as titles, tables and form fields, and
structured Markdown. On 53 real Khmer pages it reaches 59.3% mAP@0.5 (see below), so it stays a beta. v0.3.0b7 also adds
two previews: a formula reader (`formula/`, LaTeX) and named fields of receipts, invoices, letters, forms and
certificates as JSON. The reader and line detector are v0.2.3's.

- **Pages:** KHOB Level 1 (government letters) **4.26% page CER** in reading order, 96.5% of lines found;
  KhmerEduDoc test_setB 6.02%, test_setA 14.49%.
- **Lines:** KHOB line CER **5.63%** (95% interval 4.81-6.75%; v0.2.0: 5.71%, v0.1: 5.86%).
- **Small:** 1.2M-parameter detector (4.7 MB ONNX) + 8.1M-parameter reader (14 MB int8 ONNX);
  about 0.3-1 s per A4 page on a MacBook CPU (all cores), 1.3 s on one core.
- **Confidence you can use:** lines at confidence >= 0.9 are read right 95.6% of the time on the dev
  pages (48% of lines reach 0.9; calibration error 0.031).

## How to use

```bash
pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr"   # v0.2.1+: no torch needed
nary letter.jpg                              # text in reading order (models download on first use)
nary letter.jpg --format md                  # paragraphs as blocks
nary report.pdf --pages 1-3 --format json --out results/
nary sign.jpg --modality scene               # print | scene | handwriting
nary line.png --lines                        # one cropped line per image (the v0.1 mode)
nary receipt.jpg --layout --format md        # v0.3 beta: headings, tables, key: value fields (preview)
nary receipt.jpg --format fields             # v0.3.0b7: shop, date, goods, total, ... as JSON (preview)
```

```python
import nary
page = nary.read_page("letter.jpg")          # path, PIL image or numpy array
print(page.to_text())
for line in page.lines:                      # {id, polygon, text, confidence, unsure, order}
    print(round(line["confidence"], 2), line["text"])
pages = nary.read_pdf("report.pdf")          # the PDF's own text is used where it is right
page = nary.read_page("receipt.jpg", layout=True)   # v0.3 beta: page.regions, structured to_markdown()
page.to_fields()                             # named fields, each with the lines it was read from
page.to_fields(schema={"fields": {"room": {"names": ["បន្ទប់", "Room"]}}})   # v0.5: your own fields
```

## What it does

1. **Detects lines** with a small DBNet-style network (grey input, long side 1024 px; a second pass
   at up to 2048 px when small print is missed).
2. **Orders them** with rules: deskew, column and gutter search (also tilted, in photos), tables and
   label/value forms row by row, letter headers (ministry block, then date block), exam headers.
3. **Reads each line** with the v0.2 reader (CTC, whole Khmer clusters as output units), re-reading
   very dense lines at twice the width.
4. **Scores each line**: a logistic model on the reader's frame probabilities and the line length,
   fitted on dev pages, gives the chance that the line is read right.
5. **Clean-up:** list markers (①, bullets) boxed apart are joined to their line, junk reads (an
   ornament read as "tb") are dropped, and on documents red stamp-like shapes are removed before
   reading (v0.2.1; `--red keep|drop` to change it).
6. **PDFs:** pages are rendered at 200 dpi and read. Lines where the PDF's own text agrees with the page use it
   (v0.3.0b6; the hidden text of most Khmer PDFs is broken). Text layers that look like legacy Khmer fonts
   (Limon, ABC: Latin letters only) are flagged.

## Results

Page CER = edit distance between the page text in reading order and the truth, lines joined by
newlines, runs of 4+ dots counted as one character. All runs: int8 reader, float detector, CPU.

| Test set (scored once, at release) | Pages | Detection F1 | Line CER | Page CER, in order |
| --- | --- | --- | --- | --- |
| KHOB Level 1 (government letters, 4 versions each) | 58 | 93.17% (recall 96.51%) | 2.18% | **4.26%** |
| KHOB Level 2 (photos, partly labelled) | 800 | recall 78.51% | 4.89% | 16.23% (unordered) |
| KhmerEduDoc test_setA (educational pages) | 60 | - | - | 14.49% |
| KhmerEduDoc test_setB (documents 1952-2003) | 100 | - | - | 6.02% |

v0.2.0 (v0.2 reader): KHOB Level 1 4.36% (recall 96.62%), Level 2 recall 79.05% and line CER 5.67%,
KhmerEduDoc test_setA 14.52%, test_setB 6.09%. A fine-tuned photo detector (`detect_photo2b`) was also scored once on KHOB Level 2
for v0.2.3 and not shipped: it found 77.43% of lines, page CER 21.31% unordered. With the shipped
detector, Level 2 recall is 78.51% (v0.2.0: 79.05%): the detector is the same, so the difference comes
from the page clean-up added in v0.2.1-v0.2.2 (split boxes kept whole, junk and edge specks dropped);
the new reader reads the lines it gets better (line CER 5.67% -> 4.89%, page CER 16.96% -> 16.23%).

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

Line reader on cropped lines (same crops as v0.1; KHOB CER):

| Test set | Kind | Lines | v0.1 | v0.2.0 | v0.2.1 | v0.2.3 |
| --- | --- | --- | --- | --- | --- | --- |
| KHOB (all) | print | 4,018 | 5.86% | 5.71% | 5.71% | **5.63%** |
| KHOB L1 PDF / Messenger / scanner / scanner app | print | 1,803 | 2.97 / 3.13 / 3.43 / 5.04% | 2.78 / 2.82 / 3.30 / 4.48% | 2.78 / 2.82 / 3.30 / 4.48% | 2.76 / 2.78 / 3.17 / 4.69% |
| KHOB L2 day / night photos | print | 2,215 | 4.05 / 13.05% | 4.03 / 13.01% | 4.03 / 13.01% | 3.93 / 12.81% |
| KHOB, text not seen in training | print | 2,325 | 8.06% | 7.89% | 7.89% | 7.81% |
| KhmerST (last 10% of photos) | scene | 357 | 5.47% | 5.80% | 5.76% | 5.68% |
| wild_khmer test | scene | 2,802 | 14.62% | 15.57% | 14.99% | 14.24% |
| Thareah test | handwriting | 289 | 23.37% | 22.94% | 22.94% | 22.40% |
| SoyVitou handwriting (10%) | handwriting | 420 | 5.45% | 5.86% | 5.86% | 5.89% |

v0.2 is better on printed documents. On scene text v0.2.0 was 0.95 points worse than v0.1 on
wild_khmer; v0.2.1 re-reads dense photo lines at the v0.1 threshold (0.6, chosen on wild_khmer
training lines) and recovers most of it (14.99%). The line test sets were scored a second time for
v0.2.1 because of this inference setting; nothing else was changed after the first scoring.
KhmerST and SoyVitou differences are within their 95% intervals. v0.2.3 (new reader) was scored
once, with the same settings: it is as good or better on every set except KHOB scanner-app crops
(4.48% -> 4.69%); wild_khmer improves 14.99% -> 14.24% and Thareah 22.94% -> 22.40%.

Speed on an Apple-silicon MacBook (int8 reader, float detector; seconds per page, whole pipeline;
measured for v0.2.0, the v0.2.3 reader is 1% larger):

| Pages | Size | Lines | All cores | One core | Time split (detect / order / read) |
| --- | --- | --- | --- | --- | --- |
| Rendered A4 documents | 1240x1754 | 34 | 0.34 s | 1.28 s | 15% / 2% / 83% |
| Newspapers | 800x1070 | 30 | 0.65 s | 2.53 s | 10% / 1% / 88% |
| Phone photos | 3468x4624 | 17 | 0.43 s | 1.66 s | 76% / 0% / 23% |

## Layout detector (v0.3.0 beta, preview)

`layout/layout.onnx` (2.5M parameters, 9.8 MB): CenterNet-style (heat, size and offset maps at stride
4) on the line detector's backbone, 17 labels, about 0.15 s per A4 page on 2 CPU threads. Used only
with `layout=True`. New detector in v0.3.0b7. Scores (mAP@0.5, the mean AP over labels present):

| Validation set | Pages | mAP@0.5 | Notes |
|---|---|---|---|
| **Real Khmer pages**, labels checked by hand | 53 | **59.3%** | v0.3.0b4 to b6: 49.9% on the same labels |

AP@0.5 per label on the real pages: stamp 91.0, table 85.2, header 76.6, list item 73.6, paragraph 71.8, footer 70.4,
form key 70.0, picture 64.7, form value 61.0, heading 58.6, ornament 52.9, title 52.6, figure 50.6, signature 37.8,
caption 32.3, footnote 0.0 (one box only). The better of two training runs was chosen on these pages, and the labels of 8
pages were corrected before scoring (old and new detectors on the same labels), so the number is a little kind; 40 other
pages stay locked and are scored once, for v0.3.0. The goals for v0.3.0 are 60% over the labels with 10 boxes or more
(this detector: 63.3%) and 70% each for paragraph, heading, table, header and footer: heading misses it.

## Formula reader (v0.3.0b7, preview)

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

## Named fields (v0.5 beta)

Rules on top of the layout (no model): receipt, invoice, official letter, application form, certificate, or your own list of
fields for any document. Details: [docs/FIELDS.md](https://github.com/M0nGKol/nary-ocr/blob/main/docs/FIELDS.md).

| Set | Pages | Fields: precision / recall / F1 | Goods of a bill: F1 |
|---|---|---|---|
| Drawn pages kept aside | 220 | 95.5 / 87.4 / 91.3% | 84.7% |
| **Real Khmer pages** (also used to write the rules) | 11 | **78.0 / 66.1 / 71.6%** | 84.6% (6 rows on 2 bills) |
| **Real Khmer phone photos, first look** | 19 | **83.2 / 66.9 / 74.1%** | 62.4% (28 rows) |
| **Real receipt photos, CORD v2 test** (Indonesia; totals only) | 100 | **F1 64.9%** | 63.6% (amounts) |

A text value counts as right when it is at least 90% the same as the truth, numbers and dates only when equal. On
photos the rules had not seen, 3 of 4 fields or so are right, and the total was right on 9 of 17 bills (17 of 17 after the
rules were changed for them). Check the values before you use them, amounts above all.

## Model

- **Detector:** 1.2M parameters, grey input, 3x7 depthwise kernels, shrink-and-grow text kernels
  (0.3 x line height), trained 30,000 steps on rendered pages and Darayut's official-document pages.
- **Reader:** SVTRv2-style encoder (conv stem, [3, 6, 3] blocks, widths 96/192/256, row-attention
  pooling), 48 px high input, one CTC frame per 8 px, compositional CTC head over 3,950 outputs
  (3,500 Khmer clusters, 270 code points, 5 specials, and 175 maths, symbol and mark units added in
  v0.2.3, each started from a similar existing unit). v0.2 adds real scanned textbook lines and
  fill-in (dot leader) lines, and trains runs of 4+ dots as one "…"; v0.2.3 adds rendered maths
  worksheet and symbol lines (6 epochs from the v0.2 reader).

## Training data

Reader, phase 1: Chanrith123333/khmer_english_ocr_image_line (CC BY 4.0), Nary-ocr/nary-synth
(CC BY-SA 4.0), SoyVitou/KhmerSynthetic1M (Apache-2.0), jonny122/khmer-newspaper-layout-dataset
(CC BY 4.0), KimkosalYon/khmer-ocr-200k-siemreap-arial (MIT), LazyGreed/khmer_img2txt_200K (MIT),
Sokheng/khmer-synthetic-ocr-v1-100k (CC BY 4.0), SoyVitou/62k-images-khmer-printed-dataset (MIT),
krotreaksmey/khmer-text-book (MIT).

Reader, phase 2 and v0.2: KrorngAI/KhmerST (MIT), vichetkao/wild_khmer (CC BY-NC 4.0, used with the
author's written permission), Thareah/khmer-handwriting (MIT), SoyVitou/khmer-handwritten-dataset-4.2k
(MIT), **CADT-IDRI/KhmerEduDoc** (CC BY-NC 4.0, gated: 45,072 line crops from 20 of its training
files, labelled where Nary's page reader and the dataset's Gemini page transcripts agree exactly;
the crops are not redistributed), and Nary's own rendered fill-in lines and (v0.2.3) maths
worksheet and symbol lines (STIX Two and DejaVu fonts for the symbols).

Detector: Nary's own rendered pages (khmer-renderer) and Darayut/khmer-textline-dataset v1 and v2 (MIT).

Layout detector (v0.3 beta): DocLayNet v1.2 (IBM, CDLA-Permissive-1.0; every third training page), Nary's own
rendered Khmer pages with region labels (the renderer code is private), BaFCo (Bangladeshi forms, CC BY-NC 4.0),
CORD v2 (receipts, CC BY 4.0), and 401 real pages from
[Open Development Cambodia](https://data.opendevelopmentcambodia.net) (CC BY and CC BY-SA), with region labels drafted by an AI model and checked by hand. The pages are not redistributed.

Formula reader: im2latex-100k (CC0-1.0), the same formulas drawn again in other fonts, and random school formulas.

Test sets, never used for training or for choosing settings: KHOB (EKYC Solutions with Prudential
Life Assurance Cambodia and Paragon International University) and KhmerEduDoc test_setA/test_setB.

## License and credits

The weights are **CC BY-NC 4.0** (non-commercial), because wild_khmer and KhmerEduDoc are
CC BY-NC 4.0. The code is MIT: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr).

Thanks to CADT-IDRI for KhmerEduDoc (its page transcripts were written by Gemini), to the author of
wild_khmer, and to every dataset author listed above.

## Limitations

- **Sign and street photos:** the detector finds only about 63% of labelled sign text (KhmerST) and
  about 79% of labelled lines in KHOB phone photos (it was trained on documents). Use it on photos with
  care; a photo detector is planned for v0.4.
- Night photos (13% line CER) and free handwriting (Thareah, 23%) are still the reader's weakest areas.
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
@software{chan2026nary,
  author  = {Chan Ekmongkol},
  title   = {Nary OCR: a small Khmer OCR model trained from scratch},
  year    = {2026},
  version = {0.2.3},
  url     = {https://github.com/M0nGKol/nary-ocr}
}
```
