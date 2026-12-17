# Changelog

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
