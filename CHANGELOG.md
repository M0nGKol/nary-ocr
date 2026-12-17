# Changelog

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
