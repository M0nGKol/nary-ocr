---
license: cc-by-nc-4.0
language: [km, en]
pipeline_tag: image-to-text
library_name: onnx
tags: [ocr, khmer, onnx, cpu, ctc, text-recognition]
datasets: [Nary-ocr/nary-synth]
---

# Nary OCR Small

A small Khmer text-line OCR model trained from scratch that runs on a laptop CPU.
It reads one cropped line of Khmer text (with English, digits and punctuation) and returns the text.

- **KHOB benchmark: 5.86% CER** (95% interval 5.00-6.97%), level with Chakkhu (5.76%) at less than half its size.
- **8.0M parameters**; int8 ONNX file of 14 MB; about 10-50 ms per line on a laptop CPU.
- One model for printed documents, scene photos and handwriting, with a modality hint.

## How to use

```bash
pip install git+https://github.com/M0nGKol/nary-ocr
hf download Nary-ocr/nary-ocr-small --local-dir nary-ocr-small
nary line1.png line2.png --model nary-ocr-small --modality print   # print | scene | handwriting
```

```python
from nary.infer import Reader
reader = Reader("nary-ocr-small")                  # int8 by default; Reader(..., int8=False) for fp32
print(reader.read(["line.png"], modality="print"))
```

Input is one text line per image. For whole pages, detect the lines first.
The reader re-reads dense lines at twice the width and keeps that read when it is longer and at
least as confident (`nary ... --no-retry` turns this off).

## Results

KHOB CER is the formula in KHOB's own evaluation script; Std CER is total edits / total label
characters after normalization. Every system below was scored here on the same 4,018 KHOB crops.

| System | Parameters | KHOB CER | Std CER |
| --- | --- | --- | --- |
| **Nary Small, int8 ONNX** | 8.0M | **5.86%** | **4.06%** |
| Chakkhu (beam 4) | 18.6M | 5.76% | 3.66% |
| Tesseract 5 (khm+eng) | | 40.83% | 38.33% |

| KHOB subset (KHOB CER) | Nary Small | Chakkhu |
| --- | --- | --- |
| L1 PDF | 2.97% | 2.74% |
| L1 Messenger | 3.13% | 2.91% |
| L1 scanner | 3.43% | 3.14% |
| L1 scanner app | 5.04% | 3.62% |
| L2 day photos | 4.05% | 4.73% |
| L2 night photos | 13.05% | 12.70% |

Lines whose text does not occur in the training text: 8.06% KHOB CER (2,325 lines).

| Other test set | Kind | KHOB CER |
| --- | --- | --- |
| KhmerST (last 10% of photos) | scene | 5.47% |
| wild_khmer test | scene | 14.62% |
| Thareah test | handwriting | 23.37% |
| SoyVitou handwriting (10%) | handwriting | 5.45% |

CPU speed (Apple-silicon Mac, 12 cores, int8, one read per line):

| Line width at 48 px | 256 px | 512 px | 768 px | 1024 px | 1280 px |
| --- | --- | --- | --- | --- | --- |
| All cores | 9 ms | 18 ms | 29 ms | 38 ms | 53 ms |
| One core | 30 ms | 64 ms | 101 ms | 143 ms | 187 ms |

## Model

- SVTRv2-style encoder: conv stem and three stages of conv and attention mixers ([3, 6, 3] blocks, widths 96/192/256), row-attention pooling.
- Input: grayscale, 48 px high; one CTC output frame per 8 px of width.
- Compositional CTC head over 3,775 outputs: 3,500 whole Khmer clusters, 270 code points to spell rare clusters, 5 specials.
- Trained in two phases on Colab GPUs: 16M lines, mostly synthetic, then a fine-tune on real printed, scene and handwritten lines.

## Training data

Phase 1: Chanrith123333/khmer_english_ocr_image_line (CC BY 4.0), Nary-ocr/nary-synth (CC BY-SA 4.0),
SoyVitou/KhmerSynthetic1M (Apache-2.0), jonny122/khmer-newspaper-layout-dataset (CC BY 4.0),
KimkosalYon/khmer-ocr-200k-siemreap-arial (MIT), LazyGreed/khmer_img2txt_200K (MIT),
Sokheng/khmer-synthetic-ocr-v1-100k (CC BY 4.0), SoyVitou/62k-images-khmer-printed-dataset (MIT),
krotreaksmey/khmer-text-book (MIT).

Phase 2 adds KrorngAI/KhmerST (MIT), vichetkao/wild_khmer (CC BY-NC 4.0, used with the author's
written permission), Thareah/khmer-handwriting (MIT) and SoyVitou/khmer-handwritten-dataset-4.2k (MIT).

KHOB (EKYC Solutions with Prudential Life Assurance Cambodia and Paragon International University)
is used only as a test set, never for training or for choosing settings. Details and line counts:
[docs/DATA.md](https://github.com/M0nGKol/nary-ocr/blob/main/docs/DATA.md).

## License

The weights are released under **CC BY-NC 4.0** (non-commercial), because wild_khmer is CC BY-NC 4.0.
The code is MIT: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr).

## Limitations

- Reads single lines; it needs a text-line detector for whole pages.
- Night photos (13% CER) and free handwriting (Thareah, 23%) are its weakest areas.
- Lines with more characters than output frames (very dense small type) lose characters even after the re-read.
- Vertical or stacked text in tall crops is not supported (53% CER on the 30 such KHOB crops).
- The re-read rule was chosen on wild_khmer and newspaper training lines, but KHOB was run after each change, so a small selection effect on the KHOB figure is possible.

## Citation

```bibtex
@software{chan2026nary,
  author = {Chan Ekmongkol},
  title  = {Nary OCR: a small Khmer OCR model trained from scratch},
  year   = {2026},
  url    = {https://github.com/M0nGKol/nary-ocr}
}
```
