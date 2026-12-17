"""Read whole pages: an image or a PDF in, every text line out with its box, text, confidence and
reading order (Phase 1, v0.2). CPU only, no torch.

    import nary
    page = nary.read_page("letter.jpg")              # PIL image, numpy array or path also work
    print(page.to_text())                            # lines in reading order
    page.to_markdown(); page.to_json()               # paragraphs as blocks / the full result
    for line in page.lines: line["text"], line["confidence"], line["polygon"]
    pages = nary.read_pdf("report.pdf", pages="1-3")  # one Page per PDF page

    nary page.jpg --format md                        # the same from the command line (nary.cli)

Steps: the detector finds the lines (a second pass at higher resolution for small print), they are
put in reading order (nary.detect.order), each is straightened from its box with 10% of its height
around it and read by the line reader (nary.infer), which also gives each line a calibrated
confidence (docs/CONFIDENCE.md). `region=(x0, y0, x1, y1)` reads only that part of the image.

PDF pages: when a page has a text layer with Khmer in it, that text is used as it is (source
"pdf_text", no reading needed). Otherwise the page is rendered (200 dpi) and read (source "ocr").
A text layer without Khmer letters but with Latin letters is flagged "legacy_font_suspect": many
Cambodian PDFs use old fonts (Limon, ABC) whose text comes out as Latin garbage; such pages are
read from the image instead. Converting those fonts is planned for v0.3.

Models: by default the reader and detector are downloaded once from the Hugging Face repo
Nary-ocr/nary-ocr-small (reader files at the top, detector in detector/) and cached; pass local
folders or files to use others.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = "Nary-ocr/nary-ocr-small"
READER_REQUIRED, READER_OPTIONAL = ("nary.json", "vocab.json", "model.onnx"), ("model.int8.onnx",)
DETECTOR_REQUIRED, DETECTOR_OPTIONAL = ("detector/detect.onnx",), ("detector/detect.json",)
PAD = 0.1                     # margin around a line, in line heights (as the training crops)
PDF_DPI = 200
KHMER = re.compile(r"[\u1780-\u17ff\u19e0-\u19ff]")
LATIN = re.compile(r"[A-Za-z]")


# --- images --------------------------------------------------------------------------------------

def to_gray(image) -> np.ndarray:
    """uint8 grey page from a path (EXIF rotation applied, transparency on white), a PIL image or a
    numpy array (grey, or 3/4 channels in OpenCV's BGR order)."""
    from PIL import Image, ImageOps
    if isinstance(image, (str, Path)):
        image = ImageOps.exif_transpose(Image.open(image))
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            bg = Image.new("RGBA", image.size, "white")
            bg.alpha_composite(image)
            image = bg
        return np.asarray(image.convert("L"))
    a = np.asarray(image)
    if a.ndim == 2:
        return a.astype(np.uint8) if a.dtype != np.uint8 else a
    if a.ndim == 3 and a.shape[2] == 4:
        alpha = a[:, :, 3:4].astype(np.float32) / 255
        a = (a[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 3:
        return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unsupported image array shape {a.shape}")


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Four points clockwise from the top-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    q = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(q, -int(q.sum(1).argmin()), axis=0)


def straighten(gray: np.ndarray, poly, pad: float = PAD) -> np.ndarray | None:
    """The line inside a polygon, straightened, with `pad` of its height around it."""
    pts = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(pts) != 4:
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = order_quad(pts)
    w = round(float(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = round(float(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 4 or h < 4:
        return None
    m = round(pad * h)
    dst = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(gray, M, (w + 2 * m, h + 2 * m), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --- result ------------------------------------------------------------------------------------------

@dataclass
class Page:
    width: int
    height: int
    lines: list[dict] = field(default_factory=list)   # {id, polygon, text, confidence, order}
    source: str = "ocr"                                # "ocr" or "pdf_text"
    seconds: float = 0.0
    page_number: int | None = None                     # PDF pages, from 1
    legacy_font_suspect: bool = False

    @property
    def text(self) -> str:
        return self.to_text()

    def ordered(self) -> list[dict]:
        return sorted(self.lines, key=lambda x: x["order"])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["page"] = {"width": d.pop("width"), "height": d.pop("height")}
        return d

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_text(self) -> str:
        return "\n".join(x["text"] for x in self.ordered() if x["text"])

    def blocks(self) -> list[list[dict]]:
        """Lines grouped into paragraphs: a new block starts after a vertical gap of more than 0.8
        line heights, or when the next line starts higher up or far to the side (a new column)."""
        out: list[list[dict]] = []
        prev = None
        hs = [_box(x)[3] - _box(x)[1] for x in self.lines]
        h = float(np.median(hs)) if hs else 0.0
        for ln in self.ordered():
            if not ln["text"]:
                continue
            x0, y0, x1, _ = _box(ln)
            if prev is not None:
                px0, py0, px1, py1 = _box(prev)
                gap = y0 - py1
                new_col = y0 < py0 - 0.5 * h or x0 > px1 + h or x1 < px0 - h
                if gap > 0.8 * h or new_col:
                    out.append([])
            if not out:
                out.append([])
            out[-1].append(ln)
            prev = ln
        return out

    def to_markdown(self) -> str:
        return "\n\n".join("\n".join(x["text"] for x in b) for b in self.blocks())


def _box(line: dict) -> tuple[float, float, float, float]:
    p = np.asarray(line["polygon"], np.float32).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


# --- models ------------------------------------------------------------------------------------------

def _fetch(repo: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> list[Path]:
    """Hub files (cached by huggingface_hub after the first download)."""
    from huggingface_hub import hf_hub_download
    out = [Path(hf_hub_download(repo, f)) for f in required]
    for f in optional:
        try:
            from huggingface_hub.errors import EntryNotFoundError
        except ImportError:                       # older huggingface_hub
            from huggingface_hub.utils import EntryNotFoundError
        try:
            out.append(Path(hf_hub_download(repo, f)))
        except EntryNotFoundError:   # an optional file the repo does not have
            continue
    return out


def model_paths(model: str | Path | None, detector: str | Path | None, repo: str = REPO) -> tuple[Path, Path]:
    """(reader folder, detector .onnx): local paths as given, else downloaded from `repo`."""
    reader_dir = Path(model) if model else _fetch(repo, READER_REQUIRED, READER_OPTIONAL)[0].parent
    det = Path(detector) if detector else _fetch(repo, DETECTOR_REQUIRED, DETECTOR_OPTIONAL)[0]
    if det.is_dir():
        det = det / "detect.onnx"
    return reader_dir, det


class PageReader:
    """Detector + reading order + line reader, loaded once."""

    def __init__(self, model: str | Path | None = None, detector: str | Path | None = None, threads: int = 0,
                 int8: bool = True, long_side: int = 1024, repo: str = REPO):
        from .detect.infer import Detector
        from .infer import Reader
        reader_dir, det = model_paths(model, detector, repo)
        self.reader = Reader(reader_dir, int8=int8, threads=threads)
        self.detector = Detector(str(det), long_side, threads=threads or None)

    def read(self, image, modality: str = "print", region: tuple[int, int, int, int] | None = None) -> Page:
        from .detect.postprocess import reading_order
        from .infer import to_height
        t0 = time.perf_counter()
        gray = to_gray(image)
        H, W = gray.shape
        ox = oy = 0
        if region is not None:
            x0, y0, x1, y1 = (round(v) for v in region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                raise ValueError(f"region {region} is empty or outside the {W}x{H} image")
            gray, ox, oy = gray[y0:y1, x0:x1], x0, y0
        found = self.detector(gray)
        order = reading_order([q for q, _ in found])
        crops, polys = [], []
        for i in order:
            c = straighten(gray, found[i][0])
            if c is not None:
                crops.append(to_height(c))
                polys.append(np.asarray(found[i][0], np.float32) + [ox, oy])
        res = self.reader.read_scored(crops, modality) if crops else []
        lines = [{"id": k, "polygon": np.round(q, 1).tolist(), "text": r["text"], "confidence": r["confidence"],
                  "order": k} for k, (q, r) in enumerate(zip(polys, res))]
        return Page(width=W, height=H, lines=lines, seconds=round(time.perf_counter() - t0, 3))

    def read_pdf(self, path: str | Path, pages: str | list[int] | None = None, dpi: int = PDF_DPI,
                 text_layer: str = "auto", modality: str = "print") -> list[Page]:
        """text_layer: "auto" (use a Khmer text layer when there is one), "never" (always read the
        image) or "always" (use any text layer, even one that looks like a legacy font)."""
        try:
            import pypdfium2 as pdfium
        except ImportError as e:
            raise ImportError("reading PDFs needs pypdfium2: pip install pypdfium2") from e
        pdf = pdfium.PdfDocument(str(path))
        try:
            numbers = parse_pages(pages, len(pdf))
            out = []
            for n in numbers:
                pg = pdf[n - 1]
                scale = dpi / 72
                W, H = round(pg.get_width() * scale), round(pg.get_height() * scale)
                lines, legacy = ([], False) if text_layer == "never" else pdf_text_lines(pg, scale)
                use_text = bool(lines) and (text_layer == "always" or not legacy)
                if use_text:
                    page = Page(width=W, height=H, lines=lines, source="pdf_text", legacy_font_suspect=legacy)
                else:
                    t0 = time.perf_counter()
                    img = pg.render(scale=scale).to_pil()
                    page = self.read(img, modality)
                    page.legacy_font_suspect = legacy
                    page.seconds = round(time.perf_counter() - t0, 3)
                page.page_number = n
                out.append(page)
            return out
        finally:
            pdf.close()


def parse_pages(spec: str | list[int] | None, total: int) -> list[int]:
    """'1-3,5' -> [1, 2, 3, 5] (1-based, clipped to the document); None -> every page."""
    if spec is None:
        return list(range(1, total + 1))
    if isinstance(spec, (list, tuple)):
        nums = [int(x) for x in spec]
    else:
        nums = []
        for part in str(spec).split(","):
            a, _, b = part.strip().partition("-")
            nums += list(range(int(a), int(b or a) + 1))
    return [n for n in dict.fromkeys(nums) if 1 <= n <= total]


def legacy_font_suspect(text: str) -> bool:
    """A text layer with Latin letters and (almost) no Khmer ones: in a Khmer document that is
    usually a legacy font (Limon, ABC) whose glyphs sit on Latin code points."""
    k, lat = len(KHMER.findall(text)), len(LATIN.findall(text))
    return lat > 20 and k < 0.05 * (k + lat)


def pdf_text_lines(pg, scale: float) -> tuple[list[dict], bool]:
    """Lines of a PDF page's text layer in page pixels at `scale`, and whether the layer looks like a
    legacy Khmer font (Latin letters, no Khmer ones)."""
    tp = pg.get_textpage()
    try:
        text = tp.get_text_range()
        legacy = legacy_font_suspect(text)
        if not text.strip():
            return [], False
        H = pg.get_height()
        runs = []                                   # pdfium splits a line where the font changes
        for i in range(tp.count_rects()):
            left, bottom, right, top = tp.get_rect(i)
            t = re.sub(r"\s+", " ", tp.get_text_bounded(left, bottom, right, top)).strip()
            if not t:
                continue
            box = [left * scale, (H - top) * scale, right * scale, (H - bottom) * scale]
            if runs:
                b, h = runs[-1][0], min(box[3] - box[1], runs[-1][0][3] - runs[-1][0][1])
                overlap = min(b[3], box[3]) - max(b[1], box[1])
                gap = box[0] - b[2]
                if h > 0 and overlap >= 0.5 * h and -0.5 * h <= gap <= 2 * h:
                    runs[-1][1] += (" " if gap > 0.2 * h else "") + t
                    runs[-1][0] = [min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3])]
                    continue
            runs.append([box, t])
        lines = []
        for (x0, y0, x1, y1), t in runs:
            lines.append({"id": len(lines), "polygon": [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)],
                                                        [round(x1, 1), round(y1, 1)], [round(x0, 1), round(y1, 1)]],
                          "text": t, "confidence": None, "order": len(lines)})
        return lines, legacy
    finally:
        tp.close()


_DEFAULT: dict = {}


def _default(**kw) -> PageReader:
    key = tuple(sorted((k, str(v)) for k, v in kw.items()))
    if key not in _DEFAULT:
        _DEFAULT.clear()
        _DEFAULT[key] = PageReader(**kw)
    return _DEFAULT[key]


def read_page(image, modality: str = "print", region=None, model=None, detector=None, threads: int = 0) -> Page:
    """Read one page image (path, PIL image or numpy array). Models load once and are reused."""
    return _default(model=model, detector=detector, threads=threads).read(image, modality, region)


def read_pdf(path, pages=None, dpi: int = PDF_DPI, text_layer: str = "auto", model=None, detector=None,
             threads: int = 0) -> list[Page]:
    """Read a PDF: its Khmer text layer where there is one, otherwise its rendered pages."""
    return _default(model=model, detector=detector, threads=threads).read_pdf(path, pages, dpi, text_layer)
