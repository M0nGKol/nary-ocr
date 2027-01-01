---
title: Nary OCR
emoji: 📜
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
models:
  - Nary-ocr/nary-ocr-small
short_description: Khmer OCR for whole pages and PDFs, runs on CPU
---

Demo for [Nary-ocr/nary-ocr-small](https://huggingface.co/Nary-ocr/nary-ocr-small) v0.3 beta.
Upload a photo, scan or PDF of a Khmer document: Nary finds every text line, puts the lines in reading
order, reads them and gives each line a confidence. A "Single line" tab reads one cropped line as in v0.1.

It runs the `nary` package itself on CPU (no GPU): `pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr"`.
The example pages are rendered test pages from Nary's own page generator.

Code: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr) (MIT). Weights: CC BY-NC 4.0.
