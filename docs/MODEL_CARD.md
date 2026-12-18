---
license: cc-by-nc-4.0
language: [km, en]
pipeline_tag: image-to-text
library_name: onnx
tags: [ocr, khmer, onnx, cpu, ctc, text-recognition, text-detection, document-ai]
datasets: [Nary-ocr/nary-synth]
---

# Nary OCR Small (v0.2: page reader)

A small Khmer OCR model trained from scratch that runs on a laptop CPU. v0.2 reads **whole pages**:
it finds every text line, puts the lines in reading order, reads them, and gives each line a
calibrated confidence. v0.1 read single cropped lines only.

- **Pages:** KHOB Level 1 (government letters) **4.36% page CER** in reading order, 96.6% of lines found;
  KhmerEduDoc test_setB 6.09%, test_setA 14.52%.
- **Lines:** KHOB line CER **5.71%** (95% interval 4.88-6.79%; v0.1: 5.86%).
- **Small:** 1.2M-parameter detector (4.7 MB ONNX) + 8.0M-parameter reader (14 MB int8 ONNX);
  about 0.3-1 s per A4 page on a MacBook CPU (all cores), 1.3 s on one core.
- **Confidence you can use:** lines at confidence >= 0.9 are read right 95.5% of the time on the dev
  pages (calibration error 0.020).

## How to use

```bash
pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr"   # v0.2.1+: no torch needed
nary letter.jpg                              # text in reading order (models download on first use)
nary letter.jpg --format md                  # paragraphs as blocks
nary report.pdf --pages 1-3 --format json --out results/
nary sign.jpg --modality scene               # print | scene | handwriting
nary line.png --lines                        # one cropped line per image (the v0.1 mode)
```

```python
import nary
page = nary.read_page("letter.jpg")          # path, PIL image or numpy array
print(page.to_text())
for line in page.lines:                      # {id, polygon, text, confidence, order}
    print(round(line["confidence"], 2), line["text"])
pages = nary.read_pdf("report.pdf")          # Khmer text layers are used as they are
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
6. **PDFs:** a page with a Khmer text layer is returned from that layer; other pages are rendered at
   200 dpi and read. Text layers that look like legacy Khmer fonts (Limon, ABC: Latin letters only)
   are flagged and read from the image.

## Results

Page CER = edit distance between the page text in reading order and the truth, lines joined by
newlines, runs of 4+ dots counted as one character. All runs: int8 reader, float detector, CPU.

| Test set (scored once, at release) | Pages | Detection F1 | Line CER | Page CER, in order |
| --- | --- | --- | --- | --- |
| KHOB Level 1 (government letters, 4 versions each) | 58 | 90.68% (recall 96.62%) | 2.20% | **4.36%** |
| KHOB Level 2 (photos, partly labelled) | 800 | recall 79.05% | 5.67% | - |
| KhmerEduDoc test_setA (educational pages) | 60 | - | - | 14.52% |
| KhmerEduDoc test_setB (documents 1952-2003) | 100 | - | - | 6.09% |

With the true line boxes instead of the detector, KHOB Level 1 page CER is 2.01%, so about half of
the page error comes from finding the lines. Reading order agreed with the truth on 99.75% of line
pairs. KHOB Level 1 by source (page CER): Messenger 3.37%, scanner 3.66%, scanner app 4.53%, PDF 5.77%.
Detection precision on KHOB is a lower bound: KHOB's boxes may not cover all printed text on a page.

| Dev set (used for decisions) | Pages | Detection F1 | Line CER | Page CER, in order |
| --- | --- | --- | --- | --- |
| Rendered pages (6 layouts, 4 styles) | 100 | 99.91% | 0.60% | 1.49% |
| KhmerEduDoc dev (real scans, text only) | 293 | - | - | 14.38% |
| Rendered newspapers (jonny122 validation, 1-column pages) | 22 | 92.36% | 6.29% | 6.97% |
| KhmerST photos (partly labelled) | 155 | recall 62.57% | 8.31% | - |

KhmerEduDoc page CER is against Gemini transcripts that include page furniture and their own
conventions, so it overstates reading errors; tables are its weakest part.

Line reader on cropped lines (same crops as v0.1; KHOB CER):

| Test set | Kind | Lines | v0.1 | v0.2.0 | v0.2.1 |
| --- | --- | --- | --- | --- | --- |
| KHOB (all) | print | 4,018 | 5.86% | **5.71%** | **5.71%** |
| KHOB L1 PDF / Messenger / scanner / scanner app | print | 1,803 | 2.97 / 3.13 / 3.43 / 5.04% | 2.78 / 2.82 / 3.30 / 4.48% | 2.78 / 2.82 / 3.30 / 4.48% |
| KHOB L2 day / night photos | print | 2,215 | 4.05 / 13.05% | 4.03 / 13.01% | 4.03 / 13.01% |
| KHOB, text not seen in training | print | 2,325 | 8.06% | 7.89% | 7.89% |
| KhmerST (last 10% of photos) | scene | 357 | 5.47% | 5.80% | 5.76% |
| wild_khmer test | scene | 2,802 | 14.62% | 15.57% | 14.99% |
| Thareah test | handwriting | 289 | 23.37% | 22.94% | 22.94% |
| SoyVitou handwriting (10%) | handwriting | 420 | 5.45% | 5.86% | 5.86% |

v0.2 is better on printed documents. On scene text v0.2.0 was 0.95 points worse than v0.1 on
wild_khmer; v0.2.1 re-reads dense photo lines at the v0.1 threshold (0.6, chosen on wild_khmer
training lines) and recovers most of it (14.99%). The line test sets were scored a second time for
v0.2.1 because of this inference setting; nothing else was changed after the first scoring.
KhmerST and SoyVitou differences are within their 95% intervals.

Speed on an Apple-silicon MacBook (int8 reader, float detector; seconds per page, whole pipeline):

| Pages | Size | Lines | All cores | One core | Time split (detect / order / read) |
| --- | --- | --- | --- | --- | --- |
| Rendered A4 documents | 1240x1754 | 34 | 0.34 s | 1.28 s | 15% / 2% / 83% |
| Newspapers | 800x1070 | 30 | 0.65 s | 2.53 s | 10% / 1% / 88% |
| Phone photos | 3468x4624 | 17 | 0.43 s | 1.66 s | 76% / 0% / 23% |

## Model

- **Detector:** 1.2M parameters, grey input, 3x7 depthwise kernels, shrink-and-grow text kernels
  (0.3 x line height), trained 30,000 steps on rendered pages and Darayut's official-document pages.
- **Reader:** SVTRv2-style encoder (conv stem, [3, 6, 3] blocks, widths 96/192/256, row-attention
  pooling), 48 px high input, one CTC frame per 8 px, compositional CTC head over 3,775 outputs
  (3,500 Khmer clusters, 270 code points, 5 specials). v0.2 adds real scanned textbook lines and
  fill-in (dot leader) lines, and trains runs of 4+ dots as one "…".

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
the crops are not redistributed), and Nary's own rendered fill-in lines.

Detector: Nary's own rendered pages (khmer-renderer) and Darayut/khmer-textline-dataset v1 and v2 (MIT).

Test sets, never used for training or for choosing settings: KHOB (EKYC Solutions with Prudential
Life Assurance Cambodia and Paragon International University) and KhmerEduDoc test_setA/test_setB.

## License and credits

The weights are **CC BY-NC 4.0** (non-commercial), because wild_khmer and KhmerEduDoc are
CC BY-NC 4.0. The code is MIT: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr).

Thanks to CADT-IDRI for KhmerEduDoc (its page transcripts were written by Gemini), to the author of
wild_khmer, and to every dataset author listed above.

## Limitations

- **Sign and street photos:** the detector finds only about 63% of labelled sign text (KhmerST) and
  79% of labelled lines in KHOB phone photos (it was trained on documents). Use it on photos with care.
- Night photos (13% line CER) and free handwriting (Thareah, 23%) are still the reader's weakest areas.
- **Tables** come out as rows of cells in reading order, without table structure; layout (headings,
  table cells, form fields) is planned for v0.3.
- **Maths** (formulas) is not supported.
- **Legacy-font PDFs** are read from the image; converting Limon/ABC text layers is planned.
- **Handwriting** on whole pages is untested; single handwritten lines work (see the line results).
- Confidence was fitted on dev pages: it is reliable for printed pages, rougher for photos (214
  photo lines in the fit).

## Citation

```bibtex
@software{chan2026nary,
  author  = {Chan Ekmongkol},
  title   = {Nary OCR: a small Khmer OCR model trained from scratch},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/M0nGKol/nary-ocr}
}
```
