"""Nary OCR v0.3 beta demo: whole Khmer documents (images or PDFs) and single cropped lines, on CPU.

Runs the `nary` package itself (github.com/M0nGKol/nary-ocr, the tag in requirements.txt) with the
models from Nary-ocr/nary-ocr-small, so what you see here is what `pip install nary` gives you.
The page result is one interactive viewer (viewer.html, built by viewer.py) shown in an iframe.
"""
from __future__ import annotations

import csv
import functools
import os
import tempfile
import traceback
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

try:  # ZeroGPU hardware refuses to start without one @spaces.GPU function; this one is never called.
    import spaces

    @spaces.GPU(duration=10)
    def _zerogpu_probe() -> str:
        return "ok"
except ImportError:  # CPU Basic hardware or a local run
    pass

from nary.page import PDF_DPI, PageReader, parse_pages

import viewer

LINE_ROTATE = 1.2        # a crop this much taller than wide is also read turned 90 degrees
MAX_PAGES = 5            # PDF pages read per request, to keep the free CPU responsive
MAX_LINES = 20           # cropped lines per request
MAX_SIDE = 4000          # very large photos are scaled down first (the detector works at 1024-2048 px)
HERE = Path(__file__).parent


def usable_cpus() -> int:
    """CPUs this container may really use: the cgroup quota, not the host's core count (ZeroGPU
    containers see many host cores; one onnxruntime thread per host core makes everything slow)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0:
                n = min(n, max(1, q // per))
        except (OSError, ValueError):
            pass
    return n


THREADS = int(os.environ.get("NARY_THREADS", 0)) or usable_cpus()
print(f"[nary] cpu_count={os.cpu_count()} usable={usable_cpus()} threads={THREADS}", flush=True)
# downloads the reader, the line detector and the layout detector from Nary-ocr/nary-ocr-small once;
# the layout detector runs only when "Find layout" is ticked
reader = PageReader(threads=THREADS, layout=True)

PAGE_KINDS = [("Document (print)", "print"), ("Sign or street photo", "scene"),
              ("Not sure: tries both (slower)", "auto"), ("Handwriting", "handwriting")]
LINE_KINDS = [("Detect for me: tries print and scene", "auto"), ("Document (print)", "print"),
              ("Sign or street photo", "scene"), ("Handwriting", "handwriting")]
RED_CHOICES = [("Remove red stamps on documents (default)", "default"), ("Remove all red ink", "drop"), ("Keep red ink", "keep")]


def shown_errors(fn):
    """Show the real reason in the app instead of a bare "Error"."""
    @functools.wraps(fn)
    def wrapped(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"Nary could not read this: {type(e).__name__}: {e}") from e
    return wrapped


def load_image(path: str) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.asarray(im)


def pdf_images(path: str, numbers: list[int]) -> list[np.ndarray]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    try:
        return [np.asarray(pdf[n - 1].render(scale=PDF_DPI / 72).to_pil().convert("RGB")) for n in numbers]
    finally:
        pdf.close()


@shown_errors
def read_document(file, modality: str, red_choice: str, layout: bool, text_layer: bool, page_spec: str):
    if file is None:
        raise gr.Error("Upload an image or a PDF first, or pick a sample.")
    path = file if isinstance(file, str) else file.name
    red = None if red_choice == "default" else red_choice
    if path.lower().endswith(".pdf"):
        import pypdfium2 as pdfium
        total = len(pdfium.PdfDocument(path))
        try:
            numbers = parse_pages(page_spec.strip() or None, total)
        except ValueError as e:
            raise gr.Error(f"Pages: write them like 1-3,5 ({e}).") from e
        if not numbers:
            raise gr.Error(f"No such pages: this PDF has {total}.")
        if len(numbers) > MAX_PAGES:
            gr.Info(f"This demo reads {MAX_PAGES} pages at a time; reading pages {numbers[0]}-{numbers[MAX_PAGES - 1]}. "
                    "`pip install nary` reads them all.")
            numbers = numbers[:MAX_PAGES]
        pages = reader.read_pdf(path, pages=numbers, modality=modality, red=red, layout=layout,
                                text_layer="auto" if text_layer else "never")
        images = pdf_images(path, numbers)
    else:
        try:
            rgb = load_image(path)
        except Exception as e:  # not an image
            raise gr.Error(f"Could not open this file as an image or PDF ({e}).") from e
        pages = [reader.read(Image.fromarray(rgb), modality, red=red, layout=layout)]   # PIL: RGB order is explicit
        images = [rgb]
    return viewer.build(pages, images, Path(path).name, layout)


@shown_errors
def read_lines(files, kind: str):
    if not files:
        raise gr.Error("Upload one or more cropped lines first.")
    paths = [f if isinstance(f, str) else f.name for f in files][:MAX_LINES]
    if len(files) > MAX_LINES:
        gr.Info(f"This demo reads {MAX_LINES} lines at a time; reading the first {MAX_LINES}.")
    crops, grays, names = [], [], []
    for p in paths:
        rgb = load_image(p)
        if min(rgb.shape[:2]) < 4:
            raise gr.Error(f"{Path(p).name} is too small to hold a line of text.")
        crops.append(rgb)
        grays.append(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY))
        names.append(Path(p).name)
    results = reader.reader.read_scored(grays, kind, rotate=LINE_ROTATE)
    out = Path(tempfile.mkdtemp()) / "nary_lines.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "confidence", "read_as", "rotation"])
        for n, r in zip(names, results):
            w.writerow([n, r["text"], f"{r['confidence']:.3f}", r.get("modality", kind), r.get("rotation", 0)])
    return viewer.line_cards(results, crops, names, kind), gr.update(value=str(out), visible=True)


examples = sorted(str(p) for p in (HERE / "examples").glob("*.png"))
line_examples = sorted(str(p) for p in (HERE / "examples" / "lines").glob("*.png"))

HEADER = """
<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:4px 2px 2px">
  <div style="display:flex;align-items:center;gap:12px">
    <div style="width:34px;height:34px;border-radius:8px;background:#1C1B19;color:#fff;display:flex;align-items:center;justify-content:center;font-weight:700">ន</div>
    <div><div style="display:flex;align-items:center;gap:8px"><span style="font-size:20px;font-weight:700">Nary OCR</span>
      <span style="font-size:12px;font-weight:600;color:#3730A3;background:#EEF2FF;border:1px solid #C7D2FE;border-radius:999px;padding:2px 8px">v0.3 beta</span></div>
      <div style="font-size:13px;opacity:.75">Any Khmer document to text, structure and data, on a CPU</div></div>
  </div>
  <div style="font-size:14px;display:flex;gap:16px">
    <a href="https://huggingface.co/Nary-ocr/nary-ocr-small" target="_blank">Model</a>
    <a href="https://github.com/M0nGKol/nary-ocr" target="_blank">Code</a>
    <a href="https://github.com/M0nGKol/nary-ocr/blob/main/docs/LAYOUT.md" target="_blank">How it works</a>
  </div>
</div>"""

with gr.Blocks(title="Nary OCR: Khmer document reader") as demo:
    gr.HTML(HEADER)
    with gr.Tabs():
        with gr.Tab("Page or PDF"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=270):
                    file = gr.File(label="Photo, scan or PDF", file_types=["image", ".pdf"], type="filepath")
                    if examples:
                        gr.Examples(examples, inputs=[file], label="Or try a sample")
                    lay = gr.Checkbox(value=True, label="Find layout (preview)",
                                      info="Headings, tables, form fields, stamps and signatures. Untick for lines only, as in v0.2.")
                    with gr.Accordion("Advanced options", open=False):
                        mod = gr.Radio(PAGE_KINDS, value="print", label="Kind of text")
                        red = gr.Radio(RED_CHOICES, value="default", label="Red ink",
                                       info="Stamps over text are removed on documents; photos keep red text")
                        tl = gr.Checkbox(value=True, label="Use a PDF's text layer when it has Khmer")
                        pages = gr.Textbox(value="1-5", label="PDF pages", info=f"For example 1-3,5 (at most {MAX_PAGES})")
                    go = gr.Button("Read document", variant="primary")
                    gr.Markdown("<small>Files are read on this Space's server and not stored. The layout model is new and "
                                "not yet scored on real Khmer pages: expect mistakes on photos and receipts.</small>")
                with gr.Column(scale=4, min_width=360):
                    view = gr.HTML(viewer.EMPTY)
            go.click(read_document, [file, mod, red, lay, tl, pages], [view])
        with gr.Tab("Single line"):
            gr.Markdown("One line of text per image, as `nary *.png --lines`. Tall crops (vertical signs) are also tried turned 90° each way.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=270):
                    crops = gr.File(label=f"Cropped lines (up to {MAX_LINES})", file_count="multiple", file_types=["image"], type="filepath")
                    if line_examples:
                        gr.Examples([[line_examples]], inputs=[crops], label="Or try sample lines")
                    kind = gr.Radio(LINE_KINDS, value="auto", label="Kind of text")
                    go2 = gr.Button("Read lines", variant="primary")
                with gr.Column(scale=3, min_width=360):
                    lines_out = gr.HTML('<div style="padding:24px;opacity:.7">Your lines show here, one card each, with the text, '
                                        'its confidence and how it was read.</div>')
                    csv_out = gr.File(label="All lines as CSV", visible=False)
            go2.click(read_lines, [crops, kind], [lines_out, csv_out])
    gr.Markdown("<small>Model: [Nary-ocr/nary-ocr-small](https://huggingface.co/Nary-ocr/nary-ocr-small) (line detector, "
                "reader and layout detector, CC BY-NC 4.0). Code: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr) (MIT). "
                "Limits: sign photos are hard for the line detector; formulas are read as Unicode symbols, not LaTeX (v0.3.1); "
                "curved text is not read.</small>")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
