"""Nary OCR v0.3 beta demo: whole Khmer pages (images or PDFs) and single lines, on CPU, with the
layout detector as a preview (regions, headings, tables and form fields in the Markdown).

Runs the `nary` package itself (github.com/M0nGKol/nary-ocr, the tag in requirements.txt) with the
models from Nary-ocr/nary-ocr-small, so what you see here is what `pip install nary` gives you.
"""
from __future__ import annotations

import json
import os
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

LINE_ROTATE = 1.2   # a crop this much taller than wide is also read turned 90 degrees
from nary.layoutdet.infer import COLOURS as REGION_COLOURS
from nary.page import PDF_DPI, PageReader

MAX_PAGES = 5            # PDF pages read per request, to keep the free CPU responsive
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
# the layout detector runs only when "Layout (preview)" is ticked
reader = PageReader(threads=THREADS, layout=True)
MODALITIES = ["print", "scene", "auto", "handwriting"]
MOD_INFO = ("print: documents; scene: signs, shop fronts and other photos; "
            "auto: tries print and scene on every line (slower); handwriting")
RED_CHOICES = {"Default: remove red stamps on documents": None, "Remove all red ink": "drop", "Keep red ink": "keep"}


def colour(conf: float) -> tuple[int, int, int]:
    """Green: very likely right; amber: check it; red: probably wrong."""
    if conf >= 0.9:
        return (22, 163, 74)
    if conf >= 0.5:
        return (217, 119, 6)
    return (220, 38, 38)


def draw(rgb: np.ndarray, page) -> np.ndarray:
    out = rgb.copy()
    thick = max(2, round(max(out.shape[:2]) / 700))
    scale = max(0.5, max(out.shape[:2]) / 2200)
    for ln in page.lines:
        q = np.round(np.asarray(ln["polygon"])).astype(np.int32)
        c = colour(ln["confidence"]) if page.source == "ocr" else (37, 99, 235)
        cv2.polylines(out, [q], True, c, thick, cv2.LINE_AA)
        x, y = int(q[:, 0].min()), int(q[:, 1].min())
        label = str(ln["order"] + 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x0 = max(0, x - tw - 6)
        cv2.rectangle(out, (x0, max(0, y)), (x0 + tw + 4, y + th + 6), c, -1)
        cv2.putText(out, label, (x0 + 2, y + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, thick - 1), cv2.LINE_AA)
    return out


def draw_regions(rgb: np.ndarray, page) -> np.ndarray:
    """Layout regions as coloured boxes with their label, text lines as thin grey outlines."""
    out = rgb.copy()
    thick = max(2, round(max(out.shape[:2]) / 600))
    scale = max(0.5, max(out.shape[:2]) / 2000)
    for ln in page.lines:
        q = np.round(np.asarray(ln["polygon"])).astype(np.int32)
        cv2.polylines(out, [q], True, (160, 160, 160), 1, cv2.LINE_AA)
    for r in page.regions:
        if r.get("background"):          # a lone box outside the document (keyboard, desk)
            continue
        c = REGION_COLOURS.get(r["label"], (0, 0, 0))
        x0, y0, x1, y1 = (int(round(v)) for v in r["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), c, thick, cv2.LINE_AA)
        label = f"{r['order'] + 1} {r['label']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
        ty = max(th + 4, y0)
        cv2.rectangle(out, (x0, ty - th - 6), (x0 + tw + 6, ty), c, -1)
        cv2.putText(out, label, (x0 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, thick - 1), cv2.LINE_AA)
    return out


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


def summary(pages, note: str = "", layout: bool = False) -> str:
    rows = ["| Page | Lines | Mean confidence | Source | Seconds |" + (" Regions |" if layout else ""),
            "|---|---|---|---|---|" + ("---|" if layout else "")]
    for i, p in enumerate(pages, 1):
        conf = np.mean([ln["confidence"] for ln in p.lines]) if p.lines and p.source == "ocr" else None
        src = "PDF text layer" if p.source == "pdf_text" else "read from the image"
        if p.legacy_font_suspect:
            src += " (legacy-font text layer ignored)"
        rows.append(f"| {p.page_number or i} | {len(p.lines)} | {'-' if conf is None else f'{conf:.2f}'} "
                    f"| {src} | {p.seconds:.2f} |" + (f" {len(p.regions)} |" if layout else ""))
    return "\n".join(rows) + (f"\n\n{note}" if note else "")


def shown_errors(fn):
    """Show the real reason in the app instead of a bare "Error"."""
    import functools
    import traceback

    @functools.wraps(fn)
    def wrapped(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"Nary could not read this file: {type(e).__name__}: {e}") from e
    return wrapped


@shown_errors
def read_document(file, modality: str, red_choice: str | None = None, layout: bool = False):
    red = RED_CHOICES.get(red_choice)
    if file is None:
        raise gr.Error("Upload an image or a PDF first.")
    path = file if isinstance(file, str) else file.name
    note = ""
    if path.lower().endswith(".pdf"):
        import pypdfium2 as pdfium
        total = len(pdfium.PdfDocument(path))
        numbers = list(range(1, min(total, MAX_PAGES) + 1))
        if total > MAX_PAGES:
            note = f"This demo reads the first {MAX_PAGES} of {total} pages. `pip install nary` reads them all."
        pages = reader.read_pdf(path, pages=numbers, modality=modality, red=red, layout=layout)
        images = pdf_images(path, numbers)
    else:
        try:
            rgb = load_image(path)
        except Exception as e:  # not an image
            raise gr.Error(f"Could not open this file as an image or PDF ({e}).") from e
        pages = [reader.read(Image.fromarray(rgb), modality, red=red, layout=layout)]   # PIL: RGB order is explicit
        images = [rgb]
    if layout and any(p.source == "pdf_text" for p in pages):
        note = (note + "\n\n" if note else "") + ("Pages taken from a PDF's text layer have no layout regions "
                                                  "(the layout detector needs the page image).")
    gallery = [(draw_regions(im, p) if layout and p.regions else draw(im, p),
                f"Page {p.page_number or i}: {len(p.lines)} lines" + (f", {len(p.regions)} regions" if layout else ""))
               for i, (im, p) in enumerate(zip(images, pages), 1)]
    sep = "\n\n"
    text = sep.join(p.to_text() for p in pages)
    md = "\n\n---\n\n".join(p.to_markdown() for p in pages)
    js = json.dumps([p.to_dict() for p in pages], ensure_ascii=False, indent=1)
    return gallery, text, md, js, summary(pages, note, layout)


@shown_errors
def read_line(image, modality: str):
    if image is None:
        raise gr.Error("Upload a cropped line first.")
    if image.ndim == 3:
        image = image[..., :3]
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(gray.shape[:2]) < 4:
        raise gr.Error("This image is too small to hold a line of text.")
    r = reader.reader.read_scored([gray], modality, rotate=LINE_ROTATE)[0]
    how = f"{r['confidence']:.2f} (read as {r.get('modality', modality)}"
    how += f", turned {r['rotation']}°)" if r.get("rotation") else ")"
    return r["text"], how


examples = sorted(str(p) for p in (HERE / "examples").glob("*.png"))

with gr.Blocks(title="Nary OCR: Khmer page reader") as demo:
    gr.Markdown(
        "# Nary OCR v0.3.0 beta: Khmer page reader\n"
        "Upload a photo, scan or PDF of a Khmer document. Nary finds every text line, puts the lines in "
        "reading order and reads them, on a CPU. Boxes show each line's confidence: "
        "**green** very likely right (≥ 0.9), **amber** check it (0.5-0.9), **red** probably wrong; "
        "**blue** came from a PDF's own text layer. Numbers are the reading order.\n\n"
        "**New, preview:** tick **Layout (preview)** to also find the page's regions (title, headings, "
        "paragraphs, tables, form fields, stamps, signatures...). The Markdown tab then shows headings, "
        "tables and `key: value` fields. The layout model is new and not yet tested on real Khmer pages, "
        "so expect mistakes, especially on photos and receipts.\n\n"
        "Model: [Nary-ocr/nary-ocr-small](https://huggingface.co/Nary-ocr/nary-ocr-small) "
        "(1.2M-parameter detector + 8.1M-parameter reader, CC BY-NC 4.0). "
        "Code: [github.com/M0nGKol/nary-ocr](https://github.com/M0nGKol/nary-ocr) (MIT).")
    with gr.Tab("Page or PDF"):
        with gr.Row():
            with gr.Column(scale=1):
                file = gr.File(label="Image or PDF", file_types=["image", ".pdf"], type="filepath")
                mod = gr.Radio(MODALITIES, value="print", label="Kind of text", info=MOD_INFO)
                red = gr.Radio(list(RED_CHOICES), value=next(iter(RED_CHOICES)), label="Red ink",
                               info="Stamps over text are removed on documents by default; photos keep red text")
                lay = gr.Checkbox(value=False, label="Layout (preview)",
                                  info="Also find regions: headings, tables, form fields (new, not yet tested on real pages)")
                go = gr.Button("Read", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=[file], label="Examples (rendered test pages)")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Lines found", columns=1, height=640, object_fit="contain")
        stats = gr.Markdown()
        with gr.Tab("Text"):
            text = gr.Textbox(label="Text in reading order", lines=16, buttons=["copy"])
        with gr.Tab("Markdown"):
            md = gr.Markdown()
        with gr.Tab("JSON"):
            js = gr.Code(label="Lines with boxes, order and confidence (and regions with Layout)", language="json")
        go.click(read_document, [file, mod, red, lay], [gallery, text, md, js, stats])
    with gr.Tab("Single line"):
        gr.Markdown("One cropped line of text, as in v0.1 (`nary --lines`). "
                    "A tall crop (vertical sign text) is also tried turned 90° each way.")
        with gr.Row():
            line_img = gr.Image(type="numpy", label="One cropped line")
            with gr.Column():
                line_mod = gr.Radio(MODALITIES, value="auto", label="Kind of text", info=MOD_INFO)
                line_go = gr.Button("Read", variant="primary")
                line_text = gr.Textbox(label="Text", buttons=["copy"])
                line_conf = gr.Textbox(label="Confidence")
        line_go.click(read_line, [line_img, line_mod], [line_text, line_conf])
    gr.Markdown(
        "Tip: for photos of signs and streets choose **scene** (or **auto**). "
        "Limits: sign and street photos are hard for the detector (it finds about 63-79% of their lines). "
        "Maths symbols (x², H₂O, ①, ±, ≤, →, Greek letters) are read as Unicode; fractions and other "
        "formula layout are not. Without Layout, tables come out row by row without table structure. "
        "Layout (preview) is trained on rendered Khmer pages and English DocLayNet pages only: on real "
        "photos it can miss a table or a field, and its tables have rows and columns but no merged cells. "
        "Files are processed on this Space's server and are not stored by the app.")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
