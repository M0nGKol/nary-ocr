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

PDF pages are rendered (200 dpi) and read like photos, then compared with the page's hidden text (the
"text layer"). Most Khmer PDFs hold broken hidden text: letters missing, doubled or in the wrong order. So
its text is taken only where it agrees with what is seen on the page (`exact_text`), Khmer and other lines judged
apart; those lines have no confidence, as they are exact. `Page.text_layer` says what was done: "used", "partly",
"broken" or "" (none). text_layer="always" takes the hidden text as it is, without looking at the page.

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
READER_REQUIRED = ("nary.json", "vocab.json")   # plus model.int8.onnx, or model.onnx (fp32 / fallback)
DETECTOR_REQUIRED, DETECTOR_OPTIONAL = ("detector/detect.onnx",), ("detector/detect.json",)
# Photos of signs and streets use a detector fine-tuned on photos (v0.2.2); documents keep `detector/`.
PHOTO_DETECTOR_REQUIRED, PHOTO_DETECTOR_OPTIONAL = ("detector_photo/detect.onnx",), ("detector_photo/detect.json",)
# v0.3 beta: the layout detector (nary.layoutdet) in layout/, used only with layout=True (preview)
LAYOUT_REQUIRED, LAYOUT_OPTIONAL = ("layout/layout.onnx",), ("layout/layout.json",)
LAYOUT_LONG_SIDE = 1024
# the formula reader (nary.formula), for the layout's `formula` regions; loaded when a page has one
FORMULA_REQUIRED = ("formula/formula.json", "formula/encoder.onnx", "formula/step.onnx")
FORMULA_LEAST = 0.75     # a formula read with less confidence keeps its text lines instead (`latex_unsure`)
FORMULA_KHMER = 0.85     # the same when its text has Khmer letters or digits, which the formula reader does not know
PHOTO_MODALITIES = ("scene", "auto")
# v0.2.2: no photo detector on the Hub yet (detect_photo missed the KHOB Level 2 release bar), so a
# photo detector is used only when given (`photo_detector=` / `--photo-detector`).
PHOTO_FROM_HUB = False
PHOTO_LONG_SIDE = 1280   # photo detector input (khmerst_dev line CER 7.96% at 1024, 7.15% at 1280, 9.02% at 1600)
SILENT = ("title", "heading", "header", "paragraph", "list_item", "caption", "footer", "form_value")
PAD = 0.1                     # margin around a line, in line heights (as the training crops)
PDF_DPI = 200
KHMER = re.compile(r"[\u1780-\u17ff\u19e0-\u19ff]")
LATIN = re.compile(r"[A-Za-z]")


# --- images --------------------------------------------------------------------------------------

# Red ink (stamps, seals, ticks) is turned to paper white before reading: a pixel counts as red
# when its red value is at least RED_MIN and beats both green and blue by RED_GAP. Black text under
# a stamp stays dark in every channel, so it survives.
RED_MIN, RED_GAP = 110, 50
# Default per modality: documents remove red stamp-like shapes (stamped dev pages: page CER 3.86% ->
# 1.48%, clean pages unchanged); photos keep red ink (red signs are text: khmerst_dev recall
# 62.6% with keep, 61.7% auto, 59.7% drop). docs/PAGES.md, 17 Dec 2026.
RED_DEFAULT = {"print": "auto", "generic": "auto", "auto": "keep", "scene": "keep", "handwriting": "keep",
               "whiteboard": "keep"}


def red_for(modality: str, red: str | None = None) -> str:
    return red or RED_DEFAULT.get(modality, "keep")


def stamp_mask(red: np.ndarray) -> np.ndarray:
    """The red pixels that belong to stamp-like shapes: after joining nearby ink, a component that is
    roughly as tall as it is wide (0.6-1.6) and at least 6% of the page's short side across. Red
    lines of text (wide and thin) and small red marks stay."""
    H, W = red.shape
    k = max(3, round(min(H, W) / 150))
    joined = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        keep[i] = 0.6 <= w / max(h, 1) <= 1.6 and min(w, h) >= 0.06 * min(H, W)
    return keep[lab] & red


RING_GAPS = (24, 12)      # how red the ring of a round stamp has to be: first clear, then pale ink


def round_stamps(gap: np.ndarray, bright: np.ndarray) -> list[tuple[float, float, float]]:
    """Round red stamps, also pale, broken or partly covered ones: [(x, y, radius)]. gap: red minus the
    larger of green and blue; bright: the red value. A circle counts when red lies on most of its ring and
    hardly any just outside it (so a red picture or a coloured panel does not)."""
    H, W = gap.shape
    s = min(1.0, 640 / min(H, W))
    turn = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for least in RING_GAPS:
        red = ((gap >= least) & (bright >= 100)).astype(np.uint8) * 255
        m = cv2.GaussianBlur(cv2.resize(red, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        on, side = m > 70, min(m.shape)
        if side < 40 or np.count_nonzero(on) < 80:
            continue
        found = cv2.HoughCircles(m, cv2.HOUGH_GRADIENT, 1.5, 0.1 * side, param1=120, param2=22,
                                 minRadius=int(0.045 * side), maxRadius=int(0.16 * side))
        yy, xx = np.nonzero(on)

        def share(x, y, r, on=on):                         # of the circle's points that are red
            px, py = np.round(x + r * np.cos(turn)).astype(int), np.round(y + r * np.sin(turn)).astype(int)
            ok = (px >= 0) & (px < on.shape[1]) & (py >= 0) & (py < on.shape[0])
            hit = np.zeros(len(turn), bool)
            hit[ok] = on[py[ok], px[ok]]
            return hit

        out: list[tuple[float, float, float]] = []
        for x0, y0, r0 in ([] if found is None else found[0][:40]):
            tries = ((np.mean(share(x0 + dx, y0 + dy, r - 1.5) | share(x0 + dx, y0 + dy, r) | share(x0 + dx, y0 + dy, r + 1.5)),
                      x0 + dx, y0 + dy, r) for r in r0 * np.linspace(0.9, 1.12, 12) for dx in (-3, 0, 3) for dy in (-3, 0, 3))
            v, x, y, r = max(tries, key=lambda t: (t[0], t[3]))
            inner = np.count_nonzero(np.hypot(xx - x, yy - y) < 0.8 * r) / (np.pi * (0.8 * r) ** 2)
            if v < 0.74 or not 0.02 < inner < 0.8 or min(share(x, y, k * r).mean() for k in (1.14, 1.2, 1.3, 1.4)) >= 0.2:
                continue
            r *= max([k for k in np.linspace(1.04, 1.4, 19) if share(x, y, k * r).mean() >= 0.55], default=1.0)   # the outer ring
            if all(np.hypot(x - a, y - b) >= 0.6 * max(r, c) for a, b, c in out):
                out.append((float(x), float(y), float(r)))
        if out:
            return [(x / s, y / s, r / s) for x, y, r in out]
    return []


def lift_stamp(out: np.ndarray, rgb: np.ndarray, x: float, y: float, r: float) -> None:
    """Take a round red stamp off `out`, in place: in its red channel the ink is as bright as paper while
    black text under it stays dark, so reddish pixels get that channel, scaled so that ink becomes white."""
    H, W = rgb.shape[:2]
    R = 1.08 * r + 2
    x0, y0, x1, y1 = max(0, int(x - R)), max(0, int(y - R)), min(W, int(x + R) + 1), min(H, int(y + R) + 1)
    part = rgb[y0:y1, x0:x1].astype(np.int16)
    red, gap = part[:, :, 0], part[:, :, 0] - np.maximum(part[:, :, 1], part[:, :, 2])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.hypot(xx - x, yy - y) <= R
    ink = inside & (gap >= 30)
    if np.count_nonzero(ink) < 50:
        ink = inside & (gap >= 12)
    if not ink.any():
        return
    white = max(120.0, float(np.percentile(red[ink], 35)))
    pick = inside & (cv2.dilate((gap >= 12).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    out[y0:y1, x0:x1][pick] = np.clip(red[pick] * 255.0 / white, 0, 255).astype(np.uint8)[:, None]


def drop_red(rgb: np.ndarray, only_stamps: bool = False) -> np.ndarray:
    """Copy of an RGB uint8 image with strongly red pixels set to white (only_stamps: only the red
    pixels of stamp-like shapes, stamp_mask, and round stamps found by their ring, round_stamps)."""
    r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
    gap = r - np.maximum(g, b)
    red = (r >= RED_MIN) & (gap >= RED_GAP)
    rounds = round_stamps(gap, r) if only_stamps else []
    if only_stamps and red.any():
        red = stamp_mask(red)
    if not red.any() and not rounds:
        return rgb
    red = cv2.dilate(red.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    keep = red & ((r + g + b) < 3 * 90)          # dark pixels inside the stamp are black text: keep
    out = rgb.copy()
    out[red & ~keep] = 255
    for x, y, rad in rounds:
        lift_stamp(out, rgb, x, y, rad)
    return out


def to_gray(image, red: str = "keep") -> np.ndarray:
    """uint8 grey page from a path (EXIF rotation applied, transparency on white), a PIL image or a
    numpy array (grey, or 3/4 channels in OpenCV's BGR order). red="drop" removes all red ink first,
    red="auto" only red stamp-like shapes, red="keep" nothing."""
    from PIL import Image, ImageOps
    if isinstance(image, (str, Path)):
        image = ImageOps.exif_transpose(Image.open(image))
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            bg = Image.new("RGBA", image.size, "white")
            bg.alpha_composite(image)
            image = bg
        if red in ("drop", "auto") and image.mode != "L":
            return cv2.cvtColor(drop_red(np.asarray(image.convert("RGB")), red == "auto"), cv2.COLOR_RGB2GRAY)
        return np.asarray(image.convert("L"))
    a = np.asarray(image)
    if a.ndim == 2:
        return a.astype(np.uint8) if a.dtype != np.uint8 else a
    if a.ndim == 3 and a.shape[2] == 4:
        alpha = a[:, :, 3:4].astype(np.float32) / 255
        a = (a[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 3:
        if red in ("drop", "auto"):
            return cv2.cvtColor(drop_red(a[:, :, ::-1].copy(), red == "auto"), cv2.COLOR_RGB2GRAY)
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


# A photo held askew by more than this many degrees is turned straight before reading (PageReader.level). Below it, the
# line boxes follow the tilt well enough.
LEVEL_FROM, LEVEL_LINES = 4.0, 5
# A picture with text lines lower than this (in pixels, the middle one) is enlarged to twice its size (PageReader.ready).
# From 14 pixels on it does not help, and on ordinary phone photos it makes the reading worse.
SMALL_TEXT = 14.0


def tilt(quads) -> float:
    """How far the text lines lean, in degrees (clockwise positive): the median over the long ones, by length."""
    lean = []
    for q in quads:
        q = order_quad(np.float32(q)) if len(q) == 4 else None
        if q is None:
            continue
        v, w = q[1] - q[0], float(np.linalg.norm(q[1] - q[0]))
        if w > 4 * max(1.0, float(np.linalg.norm(q[3] - q[0]))):
            lean.append((float(np.degrees(np.arctan2(v[1], v[0]))), w))
    if len(lean) < LEVEL_LINES:
        return 0.0
    lean.sort()
    half = sum(w for _, w in lean) / 2
    for a, w in lean:
        half -= w
        if half <= 0:
            return a if abs(a) <= 45 else 0.0
    return 0.0


def text_height(quads) -> float | None:
    """The middle height of the text lines, in pixels; None with too few of them to say."""
    h = []
    for q in quads:
        q = order_quad(np.float32(q)) if len(q) == 4 else None
        if q is not None and np.linalg.norm(q[1] - q[0]) > 2 * np.linalg.norm(q[3] - q[0]):
            h.append(float(np.linalg.norm(q[3] - q[0])))
    return float(np.median(h)) if len(h) >= LEVEL_LINES else None


# --- result ------------------------------------------------------------------------------------------

# A line is dropped as junk (an ornament or speck read as text) when it reads as nothing, or when it
# is this unsure, this short and has no Khmer letter or digit in it. Short numbers and words ("1",
# "៣", "ជា", table numbering) are often unsure but real, so they are kept.
JUNK_CONFIDENCE, JUNK_CHARS = 0.05, 3


def is_junk(text: str, confidence: float, at_edge: bool = False) -> bool:
    """at_edge: the box runs off the image. Such a box read as dots or dashes only is a speck on
    the border (a blank strip reads as "…", a side effect of training on fill-in lines)."""
    t = text.strip().replace(" ", "")
    if not t:
        return True
    real = any("\u1780" <= c <= "\u17ff" or "\u19e0" <= c <= "\u19ff" or c.isdigit() for c in t)
    if at_edge and not any(c.isalnum() or "\u1780" <= c <= "\u17ff" for c in t):
        return True
    return confidence < JUNK_CONFIDENCE and len(t) <= JUNK_CHARS and not real


# A detected line this much taller than wide is also read turned 90 degrees (vertical text).
PAGE_ROTATE = 2.5


def _rect(q) -> tuple[float, float, float, float]:
    q = np.asarray(q, np.float32)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def merge_markers(found: list, gap: float = 0.5, square: float = 1.6) -> list:
    """Join a list marker (①, a bullet, "1.") that the detector boxed on its own to the line just
    right of it on the same row, so the marker does not clip the line's first letter or land
    elsewhere in the order. A marker is a box at most `square` times as wide as it is tall and no
    taller than 1.5x the median box; the line starts at most `gap` x the marker's height to the
    right, is 0.6-1.6x as tall as the marker (never a block spanning rows), and the marker's centre
    lies inside the line's height. found: [(quad, score)] as from the detector."""
    if len(found) < 2:
        return found
    items = [(np.asarray(q, np.float32), float(sc)) for q, sc in found]
    med = float(np.median([r[3] - r[1] for r in (_rect(q) for q, _ in items)]))
    changed = True
    while changed:
        changed = False
        rects = [_rect(q) for q, _ in items]
        for i, (x0, y0, x1, y1) in enumerate(rects):
            h, w = y1 - y0, x1 - x0
            if h <= 0 or w > square * h or h > 1.5 * med:
                continue
            cy = (y0 + y1) / 2
            best = None
            for j, (u0, v0, u1, v1) in enumerate(rects):
                if j == i or not (v0 <= cy <= v1) or (u1 - u0) <= w or not (0.6 * h <= v1 - v0 <= 1.6 * h):
                    continue
                d = u0 - x1
                inside = u0 <= x0 and x1 <= u1                     # a piece of a marker already joined
                if (inside or -0.3 * h <= d <= gap * h) and (best is None or d < best[0]):
                    best = (d, j)
            if best is None:
                continue
            j = best[1]
            pts = np.concatenate([items[i][0], items[j][0]]).astype(np.float32)
            quad = order_quad(cv2.boxPoints(cv2.minAreaRect(pts)))
            merged = (quad.astype(np.float32), max(items[i][1], items[j][1]))
            items = [it for k, it in enumerate(items) if k not in (i, j)] + [merged]
            changed = True
            break
    return [(q, sc) for q, sc in items]


# A vowel sign, a diacritic or a subscript that the detector boxed on its own, on top of the line it
# belongs to: on big sign letters the ring of "\u17c6" comes back as a line reading "0".
MARK_LIKE = frozenset("0\u17e0oO\u00b0\u2022.\u00b7'\u2019`^~-_,\u2026")
MARK_HEIGHT = 0.5        # at most this share of the line's height, and no wider than 1.2x it
MARK_CONFIDENCE = 0.6    # any other 1-2 character read there is dropped only below this confidence
KHMER_LETTER = re.compile(r"[\u1780-\u17a2]")


def drop_marks(lines: list[dict]) -> list[dict]:
    """Drop a small box that sits on a much bigger Khmer line (inside its box, or touching its top or
    bottom edge) and reads as a mark ("0", "o", a dot) or as 1-2 unsure characters: it is a piece of
    that line, which already holds it. Position and size are not enough (a box over several rows of a
    newspaper holds real words), so longer or surer reads always stay. lines: [{polygon, text,
    confidence, ...}]."""
    rects = [_rect(x["polygon"]) for x in lines]
    out = []
    for i, (ln, (x0, y0, x1, y1)) in enumerate(zip(lines, rects)):
        t = (ln["text"] or "").strip()
        w, h = x1 - x0, y1 - y0
        if 0 < len(t) <= 2 and (all(c in MARK_LIKE for c in t) or ln["confidence"] < MARK_CONFIDENCE):
            on = False
            for j, (u0, v0, u1, v1) in enumerate(rects):
                H = v1 - v0
                if j == i or h > MARK_HEIGHT * H or w > 1.2 * H or u1 - u0 < 2 * w \
                        or not KHMER_LETTER.search(lines[j]["text"] or ""):
                    continue
                across = min(x1, u1) - max(x0, u0)
                down = min(y1, v1) - max(y0, v0)          # negative: the gap above or below the line
                if across >= 0.8 * w and down >= -0.2 * H:
                    on = True
                    break
            if on:
                continue
        out.append(ln)
    return out


def _color(image) -> np.ndarray:
    """The page as OpenCV colour (or grey) pixels, upright, transparency on white: for saving parts of it."""
    from PIL import Image, ImageOps
    if isinstance(image, (str, Path)):
        image = ImageOps.exif_transpose(Image.open(image))
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            bg = Image.new("RGBA", image.size, "white")
            bg.alpha_composite(image)
            image = bg
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    a = np.asarray(image)
    return to_gray(a) if a.ndim == 3 and a.shape[2] == 4 else a


def save_images(image, regions: list[dict], folder: str | Path, name: str = "") -> int:
    """Cut every picture and figure region out of the page into folder/<name.>figure-1.png and put the
    path, from the folder above, into the region's `image`. Returns how many were saved."""
    from .structure import IMAGES
    folder = Path(folder)
    img, count = _color(image), dict.fromkeys(IMAGES, 0)
    for r in sorted(regions, key=lambda r: r["order"]):
        if r["label"] not in IMAGES or r.get("background"):
            continue
        x0, y0, x1, y1 = (round(v) for v in r["box"])
        part = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if min(part.shape[:2]) < 8:
            continue
        count[r["label"]] += 1
        file = folder / f"{name + '.' if name else ''}{r['label']}-{count[r['label']]}.png"
        folder.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(".png", part)
        file.write_bytes(data.tobytes())                   # cv2.imwrite cannot write Khmer names on Windows
        r["image"] = f"{folder.name}/{file.name}"
    return sum(count.values())


def around_dark(gray: np.ndarray, boxes: list, paper: list) -> list[bool]:
    """For each box: is it surrounded by something much darker than the page (`paper`: boxes of the page's text)?
    Keys of a keyboard or things on a desk beside a photographed page are; a picture on the page is not."""
    H, W = gray.shape[:2]

    def light(b, ring: bool) -> float:
        x0, y0, x1, y1 = (float(v) for v in b)
        m = 0.6 * min(max(y1 - y0, 8.0), 60.0) if ring else 0.0
        a, t, c, d = max(0, int(x0 - m)), max(0, int(y0 - m)), min(W, int(x1 + m) + 1), min(H, int(y1 + m) + 1)
        part = gray[t:d, a:c]
        if part.size == 0:
            return 255.0
        if not ring:
            return float(np.percentile(part, 75))
        mask = np.ones(part.shape, bool)
        mask[max(0, int(y0) - t):int(y1) + 1 - t, max(0, int(x0) - a):int(x1) + 1 - a] = False
        return float(np.percentile(part[mask], 60)) if mask.any() else 255.0

    ref = float(np.median([light(b, False) for b in paper])) if paper else 0.0
    return [ref > 80 and light(b, True) < 0.6 * ref for b in boxes]


def read_lines(detector, reader, gray: np.ndarray, modality: str = "print", markers: bool = True,
               junk: bool = True) -> list[dict]:
    """The page pipeline shared by PageReader and scripts/predict_pages.py: detect, join markers,
    order, straighten, read, drop junk and stray marks. Returns [{polygon, text, confidence, unsure,
    box_score}] in order; unsure: [[start, end, confidence], ...], the doubtful spans of the text."""
    from .detect.postprocess import reading_order
    from .infer import to_height, unsure_spans
    found = detector(gray)
    if markers:
        found = merge_markers(found)
    order = reading_order([q for q, _ in found])
    crops, keep = [], []
    for i in order:
        c = straighten(gray, found[i][0])
        if c is not None:
            crops.append(to_height(c))
            keep.append(i)
    res = reader.read_scored(crops, modality, rotate=PAGE_ROTATE) if crops else []
    H, W = gray.shape[:2]
    out = []
    for i, r in zip(keep, res):
        q = np.asarray(found[i][0], np.float32)
        h = max(1.0, float(q[:, 1].max() - q[:, 1].min()))
        edge = (q[:, 0].min() < -0.2 * h or q[:, 1].min() < -0.2 * h or q[:, 0].max() > W + 0.2 * h
                or q[:, 1].max() > H + 0.2 * h)
        if junk and is_junk(r["text"], r["confidence"], edge or modality in PHOTO_MODALITIES):
            continue
        out.append({"polygon": np.asarray(found[i][0], np.float32), "text": r["text"],
                    "confidence": r["confidence"], "unsure": unsure_spans(r.get("clusters") or []),
                    "box_score": round(float(found[i][1]), 4)})
    return drop_marks(out) if junk else out


def read_parts(reader, gray: np.ndarray, lines: list[dict], parts: dict, modality: str = "print", keep: float = 0.0) -> list[dict]:
    """Replace lines by parts of them ({line id: [(start, end), ...]}, shares of the length), each read on
    its own. A line whose parts give no text stays as it was, and so does one that only grew (a single part)
    when the new text is not longer or much less sure. keep: a line cut in two or more stays whole when its
    parts hold less than this share of its letters and digits. Ids and order are numbered again."""
    from .infer import to_height, unsure_spans
    jobs = []
    for ln in lines:
        q = order_quad(ln["polygon"]) if ln["id"] in parts and len(ln["polygon"]) == 4 else None
        for a, b in parts[ln["id"]] if q is not None else ():
            p = np.stack([q[0] + (q[1] - q[0]) * a, q[0] + (q[1] - q[0]) * b, q[3] + (q[2] - q[3]) * b, q[3] + (q[2] - q[3]) * a])
            c = straighten(gray, p)
            if c is not None:
                jobs.append((ln["id"], p, to_height(c)))
    res = reader.read_scored([c for _, _, c in jobs], modality) if jobs else []
    new: dict[int, list[dict]] = {}
    for (i, p, _), r in zip(jobs, res):
        if not is_junk(r["text"], r["confidence"]):
            new.setdefault(i, []).append({"polygon": np.round(p, 1).tolist(), "text": r["text"],
                                          "confidence": r["confidence"], "unsure": unsure_spans(r.get("clusters") or [])})
    for ln in lines:
        if len(parts.get(ln["id"], ())) == 1 and ln["id"] in new:
            got = new[ln["id"]][0]
            if len(got["text"]) <= len(ln["text"]) or got["confidence"] < min(0.6, (ln["confidence"] or 0) - 0.1):
                del new[ln["id"]]
        elif keep and ln["id"] in new:
            size = [sum(1 for c in t if c.isalnum()) for t in (ln["text"], "".join(x["text"] for x in new[ln["id"]]))]
            if size[1] < keep * size[0]:
                del new[ln["id"]]
    out = [x for ln in sorted(lines, key=lambda x: x["order"]) for x in new.get(ln["id"], [ln])]
    return [dict(x, id=k, order=k) for k, x in enumerate(out)]


def read_missed(reader, gray: np.ndarray, lines: list[dict], quads: list, modality: str = "print",
                sure: float = 0.6) -> list[dict]:
    """Read table cells no text line was found in and put them among the lines: after the nearest line on
    their left in the same row, else before the nearest one on their right. Unsure ones are left out."""
    from .infer import to_height, unsure_spans
    jobs = [(q, to_height(c)) for q in quads if (c := straighten(gray, q)) is not None]
    res = reader.read_scored([c for _, c in jobs], modality) if jobs else []
    out = sorted(lines, key=lambda x: x["order"])
    rank = {x["id"]: float(k) for k, x in enumerate(out)}
    extra = []
    for (q, _), r in zip(jobs, res):
        if r["confidence"] < sure or is_junk(r["text"], r["confidence"]) or not any(c.isalnum() for c in r["text"]):
            continue
        x0, y0, x1, y1 = _box({"polygon": q})
        row = [(x, _box(x)) for x in out]
        row = [(x, b) for x, b in row if min(b[3], y1) - max(b[1], y0) > 0.5 * min(b[3] - b[1], y1 - y0)]
        left = [(x0 - b[2], rank[x["id"]] + 0.5) for x, b in row if b[2] <= x0 + 2]
        right = [(b[0] - x1, rank[x["id"]] - 0.5) for x, b in row if b[0] >= x1 - 2]
        if left or right:
            at = min(left or right)[1]
        else:                                        # alone in its row: after the last line above it
            above = [(b[3], rank[x["id"]] + 0.5) for x, b in ((x, _box(x)) for x in out) if (b[1] + b[3]) / 2 < y0 and b[0] < x1 and b[2] > x0]
            if not above:
                continue
            at = max(above)[1]
        extra.append((at, x0, {"polygon": np.round(q, 1).tolist(), "text": r["text"], "confidence": r["confidence"],
                                                  "unsure": unsure_spans(r.get("clusters") or [])}))
    all_ = [(rank[x["id"]], 0.0, k, x) for k, x in enumerate(out)] + [(a, b, k, x) for k, (a, b, x) in enumerate(extra)]
    return [dict(x, id=k, order=k) for k, (*_, x) in enumerate(sorted(all_, key=lambda t: t[:3]))]


def doubled(lines: list[dict]) -> tuple[set, dict]:
    """Two line boxes in one row that share a piece of text ("Date" and "te :25-10-25"): (ids of lines that are
    whole inside the other one, {id: its box without the shared piece})."""
    from .text import clusters
    drop, again = set(), {}
    box = {x["id"]: _box(x) for x in lines}
    for a in lines:
        ax0, ay0, ax1, ay1 = box[a["id"]]
        for b in lines:
            bx0, by0, bx1, by1 = box[b["id"]]
            h = min(ay1 - ay0, by1 - by0)
            if a is b or not (ax0 <= bx0 < ax1 - 0.15 * h and bx1 > ax1) or min(ay1, by1) - max(ay0, by0) < 0.5 * h:
                continue
            if a["id"] in drop or b["id"] in drop or np.asarray(b["polygon"]).shape != (4, 2):
                continue
            s, t = clusters(re.sub(r"\s", "", a["text"])), clusters(re.sub(r"\s", "", b["text"]))
            k = next((k for k in range(min(len(s), len(t)), 0, -1) if s[-k:] == t[:k]), 0)
            weak = k == len(s) and (a["confidence"] or 0) < 0.5
            if not k or not weak and not 0.5 < (ax1 - bx0) / (k / len(t) * (bx1 - bx0)) < 2:      # the shared width must fit the shared text
                continue
            if k == len(s):
                drop.add(a["id"])
            elif k == len(t):
                drop.add(b["id"])
            else:                                    # the space beside the shared piece says which line it belongs to
                piece = r"\s*".join(map(re.escape, t[:k]))
                if re.match(rf"\s*{piece}\s", b["text"]):
                    q = np.asarray(b["polygon"], np.float32)
                    u = (ax1 - bx0) / max(1.0, bx1 - bx0)
                    again[b["id"]] = np.stack([q[0] + (q[1] - q[0]) * u, q[1], q[2], q[3] + (q[2] - q[3]) * u])
                elif re.search(rf"\s{piece}\s*$", a["text"]) and np.asarray(a["polygon"]).shape == (4, 2):
                    q = np.asarray(a["polygon"], np.float32)
                    u = (bx0 - ax0) / max(1.0, ax1 - ax0)
                    again[a["id"]] = np.stack([q[0], q[0] + (q[1] - q[0]) * u, q[3] + (q[2] - q[3]) * u, q[3]])
    return drop, {i: q for i, q in again.items() if i not in drop}


def undouble(reader, gray: np.ndarray, lines: list[dict], modality: str = "print") -> list[dict]:
    drop, again = doubled(lines)
    if not drop and not again:
        return lines
    new = {x["id"]: x for x in read_again(reader, gray, [dict(x, confidence=0.0, text="\0") for x in lines if x["id"] in again], again, modality)}
    out = []
    for x in lines:
        y = new.get(x["id"])
        if y is not None and y["confidence"] >= min(0.6, (x["confidence"] or 0) - 0.1) and y["text"] != "\0":
            x = y
        if x["id"] not in drop:
            out.append(x)
    return [dict(x, id=k, order=k) for k, x in enumerate(sorted(out, key=lambda x: x["order"]))]


def pieces(gray: np.ndarray, quad) -> list[np.ndarray]:
    """The words of a row that was found as one box over a dotted or drawn rule: the boxes of its parts, without the
    rule, left to right; [] when it is one piece of text anyway."""
    q = np.asarray(quad, np.float32).reshape(-1, 2)
    if len(q) != 4:
        return []
    w, h = int(round(np.linalg.norm(q[1] - q[0]))), int(round(np.linalg.norm(q[3] - q[0])))
    if h < 8 or w < 3 * h:
        return []
    k = 48 / h
    W, H = int(w * k), 48
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    g = cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    paper = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)), (0, 0), 8).astype(np.float32)
    dark = np.clip(paper - g, 0, None)
    ink = (dark > max(12.0, 0.35 * float(np.percentile(dark, 98)))).astype(np.uint8)
    n, lab, st, mid = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = [i for i in range(1, n) if st[i, 3] <= 9 and st[i, 2] <= 12 or st[i, 3] <= 7 and st[i, 2] > 30]
    rule: set[int] = set()
    left = list(small)
    for _ in range(3):                                        # a row can hold the rule above it and the one under it
        if not left:
            break
        pts = np.array([mid[i] for i in left])
        best: np.ndarray | None = None
        for slope in np.linspace(-0.05, 0.05, 11):            # many small dots on one (sloping) line, or a flat stroke
            y = pts[:, 1] - slope * pts[:, 0]
            for c in np.unique(np.round(y / 2) * 2):
                on = np.abs(y - c) <= 3.0
                if best is None or on.sum() > best.sum():
                    best = on
        wide = sum(st[i, 2] for i, o in zip(left, best) if o)
        if best.sum() < 8 and wide <= 0.3 * W:
            break
        rule |= {i for i, o in zip(left, best) if o}
        left = [i for i, o in zip(left, best) if not o]
    keep = np.isin(lab, [i for i in range(1, n) if i not in rule and st[i, 4] >= 6]).astype(np.uint8)
    if rule:                                                  # the tops of the next row, the feet of the one above: only the row itself
        rows = keep.sum(1).astype(np.float32)
        on = rows >= 0.08 * max(1.0, float(rows.max()))
        runs, start = [], None
        for yy in range(H + 1):
            if yy < H and on[yy] and start is None:
                start = yy
            if (yy == H or not on[yy]) and start is not None:
                runs.append((float(rows[start:yy].sum()), start, yy))
                start = None
        if len(runs) > 1:
            mass, top, bottom = max(runs)
            if mass >= 0.5 * float(rows.sum()) and bottom - top >= 12:
                keep[:max(0, top - 2)] = 0
                keep[min(H, bottom + 2):] = 0
    cols = np.flatnonzero(keep.any(0))
    if not len(cols):
        return []
    cut = np.flatnonzero(np.diff(cols) > 15)                  # a third of the box height without ink
    spans = list(zip(cols[np.r_[0, cut + 1]], cols[np.r_[cut, len(cols) - 1]]))
    back, out = np.linalg.inv(M), []
    for a, b in spans:
        rows = np.flatnonzero(keep[:, a:b + 1].any(1))
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        if y1 - y0 < 10 and b - a < 10:
            continue
        box = np.array([[[a - 2, y0 - 2], [b + 3, y0 - 2], [b + 3, y1 + 2], [a - 2, y1 + 2]]], np.float32)
        out.append(cv2.perspectiveTransform(box, back)[0])
    return out if len(out) > 1 or rule and out else []


def unstick(reader, gray: np.ndarray, lines: list[dict], modality: str = "print") -> list[dict]:
    """Rows nothing could be read from ("1  1,500  0%  1,500" over a dotted rule, in one box) are read again in parts
    (pieces); the parts replace the row when they are mostly numbers, and read well."""
    from .infer import to_height, unsure_spans
    jobs = []
    for x in lines:
        if x["confidence"] is not None and x["confidence"] < 0.05:
            ps = [(q, c) for q in pieces(gray, x["polygon"]) if (c := straighten(gray, q)) is not None]
            jobs += [(x["id"], q, to_height(c)) for q, c in ps]
    res = reader.read_scored([c for *_, c in jobs], modality) if jobs else []
    parts: dict[int, list[dict]] = {}
    sure = [(x["id"], _box(x)) for x in lines if x["confidence"] is None or x["confidence"] >= 0.3]
    for (i, q, _), r in zip(jobs, res):
        b = _box({"polygon": q})
        if any(c[0] < (b[0] + b[2]) / 2 < c[2] and c[1] < (b[1] + b[3]) / 2 < c[3] for _, c in sure):
            continue                                          # the end of a text that was read well on its own
        if r["text"].strip() and r["confidence"] >= 0.05:
            parts.setdefault(i, []).append({"polygon": np.round(q, 1).tolist(), "text": r["text"], "confidence": r["confidence"],
                                            "unsure": unsure_spans(r.get("clusters") or [])})
    out = []
    for x in sorted(lines, key=lambda x: x["order"]):
        ps = parts.get(x["id"]) or []
        numbers = sum(bool(re.fullmatch(r"[\d០-៩\s.,%$៛x×-]+", p["text"])) for p in ps)
        long = lambda t: sum(c.isalnum() for c in t)                            # noqa: E731
        good = ps and np.mean([p["confidence"] for p in ps]) > 0.5 and 2 * numbers > len(ps) and long("".join(p["text"] for p in ps)) >= long(x["text"])
        # a row of a table without lines (three parts or more, most of them read well): its parts stand, the doubtful ones too
        row = len(ps) >= 3 and 2 * sum(p["confidence"] >= 0.5 for p in ps) > len(ps) and 2 * numbers >= len(ps)
        out += ps if good or row else [x]                     # running text is left alone: in parts it only gets worse
    return [dict(x, id=k, order=k) for k, x in enumerate(out)]


HALF = re.compile(r"([^\d]{0,4}\d{1,3}\s*[.,])|([.,]?\s*\d{2,3})")       # "15,", "000", ", 000"
WHOLE_PRICE = re.compile(r"[^\d]{0,5}\d{1,3}(?:\s?[.,]\s?\d{3})+(?:[.,]\d{2})?[^\d]{0,2}")


def whole_prices(reader, gray: np.ndarray, lines: list[dict], modality: str = "print") -> list[dict]:
    """"15, 000" in wide printer letters is often found as "15," and "000", or only one of them. Each half is read
    again with its neighbour, or with the place where the other half should be, and the longer reading stays only when
    it is a whole price that ends (or begins) with the half."""
    from .extract import arabic
    from .infer import to_height, unsure_spans
    flat = {x["id"]: _box(x) for x in lines}
    jobs = []
    for x in lines:
        m = HALF.fullmatch(arabic(x["text"]).replace("o", "0").replace("O", "0").strip())
        q = np.asarray(x["polygon"], np.float32)
        if not m or len(q) != 4:
            continue
        b, right = flat[x["id"]], bool(m[1])
        h, u = b[3] - b[1], (q[1] - q[0]) / max(1.0, float(np.linalg.norm(q[1] - q[0])))
        near = None
        for y in lines:
            c = flat[y["id"]]
            gap = c[0] - b[2] if right else b[0] - c[2]
            if y is not x and -0.3 * h < gap < 3.0 * h and abs((c[1] + c[3]) - (b[1] + b[3])) < 0.9 * h and (near is None or gap < near[0]):
                near = (gap, y)
        reach, other = 2.7 * h, None
        if near is not None:
            c = flat[near[1]["id"]]
            if near[0] < 1.3 * h and re.fullmatch(r"[^\W\d_]{0,3}[\s\d.,$៛]{1,7}", arabic(near[1]["text"]).strip()):
                other, reach = near[1], near[0] + c[2] - c[0]
            else:
                reach = min(reach, near[0] - 0.15 * h)
        if reach < 0.8 * h:
            continue
        r = np.array([q[0], q[1] + u * reach, q[2] + u * reach, q[3]] if right else [q[0] - u * reach, q[1], q[2], q[3] - u * reach], np.float32)
        crop = straighten(gray, r)
        if crop is not None:
            jobs.append((x, other, r, to_height(crop), m, right))
    if not jobs:
        return lines
    new, gone = {}, set()
    for (x, other, q, _, m, right), r in zip(jobs, reader.read_scored([j[3] for j in jobs], modality)):
        t, half = arabic(r["text"]).strip(), re.sub(r"\D", "", m[0])
        d = re.sub(r"\D", "", t)
        if r["confidence"] < 0.5 or not WHOLE_PRICE.fullmatch(t) or not (d.startswith(half) if right else d.endswith(half)) or x["id"] in gone:
            continue
        new[x["id"]] = dict(x, polygon=np.round(q, 1).tolist(), text=r["text"], confidence=r["confidence"], unsure=unsure_spans(r.get("clusters") or []))
        if other is not None:
            gone.add(other["id"])
            new.pop(other["id"], None)
    out = [new.get(x["id"], x) for x in lines if x["id"] not in gone]
    return [dict(x, id=k, order=k) for k, x in enumerate(sorted(out, key=lambda x: x["order"]))]


def silent(lines: list[dict], regions: list[dict]) -> list[np.ndarray]:
    """Boxes of text regions in which no text line was found (a big "63" on a receipt)."""
    boxes = [_box(x) for x in lines] + [r["box"] for r in regions if r["label"] in ("picture", "figure", "table")]
    out = []
    for r in regions:
        x0, y0, x1, y1 = r["box"]
        if r["label"] in SILENT and r.get("score", 1.0) >= 0.5 and not r["lines"] and not any(
                (min(x1, b[2]) - max(x0, b[0])) > 0 and (min(y1, b[3]) - max(y0, b[1])) > 0.3 * min(y1 - y0, b[3] - b[1]) for b in boxes):
            out.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return out


def read_again(reader, gray: np.ndarray, lines: list[dict], quads: dict, modality: str = "print", gain: float = 0.1) -> list[dict]:
    """Read lines once more in a new box ({line id: four corners}); the surer reading stays."""
    from .infer import to_height, unsure_spans
    jobs = [(i, q, to_height(c)) for i, q in quads.items() if (c := straighten(gray, q)) is not None]
    res = reader.read_scored([c for *_, c in jobs], modality) if jobs else []
    new = {i: (q, r) for (i, q, _), r in zip(jobs, res)}
    out = []
    for x in lines:
        q, r = new.get(x["id"], (None, None))
        if r is not None and r["text"].strip() and (r["confidence"] > x["confidence"] + gain or
                                                    r["confidence"] >= 0.9 and x["text"].strip() in r["text"]):
            x = dict(x, polygon=np.round(q, 1).tolist(), text=r["text"], confidence=r["confidence"], unsure=unsure_spans(r.get("clusters") or []))
        elif r is not None and x["confidence"] < 0.2:    # unreadable both times: at least its box is whole
            x = dict(x, polygon=np.round(q, 1).tolist())
        out.append(x)
    return out


@dataclass
class Page:
    width: int
    height: int
    lines: list[dict] = field(default_factory=list)   # {id, polygon, text, confidence, unsure, order}
    source: str = "ocr"                                # "ocr" or "pdf_text"
    seconds: float = 0.0
    page_number: int | None = None                     # PDF pages, from 1
    legacy_font_suspect: bool = False
    text_layer: str = ""                               # PDF pages: "used", "partly", "broken" or "" (no text layer)
    # layout=True: {id, label, score, box, order, lines, background}, tables with `cells`, `rules` (which lines are drawn,
    # when it has no full grid: {"columns", "under": {row: "line" | "dots"}}) and, for ink nothing
    # could be read from, `unread` (boxes), captions with
    # `caption_of`, saved pictures and figures with `image`, formulas with `latex` and `latex_confidence`
    regions: list[dict] = field(default_factory=list)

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

    def to_fields(self, doc_type: str | None = None, schema: dict | None = None) -> dict:
        """The facts of the page as named fields, for receipts, invoices, letters, forms and certificates
        (preview; nary.extract). Needs layout=True. schema: your own list of fields instead (nary.extract.custom)."""
        from .extract import custom, extract
        return custom(self, schema) if schema is not None else extract(self, doc_type)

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
        """Paragraphs as blocks; with layout regions (layout=True) headings, lists, table rows and
        form fields (nary.structure)."""
        if self.regions:
            from .structure import markdown
            return markdown(self.lines, self.regions)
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


def reader_dir(repo: str = REPO, int8: bool = True) -> Path:
    """Download the reader: only the int8 model (14 MB) unless int8=False or the repo has none."""
    files = _fetch(repo, READER_REQUIRED, ("model.int8.onnx",) if int8 else ())
    if not any(f.name == "model.int8.onnx" for f in files):
        files += _fetch(repo, ("model.onnx",))
    return files[0].parent


def model_paths(model: str | Path | None, detector: str | Path | None, repo: str = REPO,
                int8: bool = True) -> tuple[Path, Path]:
    """(reader folder, detector .onnx): local paths as given, else downloaded from `repo`."""
    reader_dir_ = Path(model) if model else reader_dir(repo, int8)
    det = Path(detector) if detector else _fetch(repo, DETECTOR_REQUIRED, DETECTOR_OPTIONAL)[0]
    if det.is_dir():
        det = det / "detect.onnx"
    return reader_dir_, det


def formula_dir(repo: str = REPO) -> Path | None:
    """The formula reader's folder from the Hub, or None when the repo has none or there is no network."""
    try:
        return _fetch(repo, FORMULA_REQUIRED)[0].parent
    except Exception as e:
        if {c.__name__ for c in type(e).__mro__} & {"EntryNotFoundError", "LocalEntryNotFoundError"}:
            return None
        raise


def photo_detector_path(repo: str = REPO) -> Path | None:
    """The photo detector from the Hub, or None when the repo has none (models before v0.2.2)."""
    try:
        return _fetch(repo, PHOTO_DETECTOR_REQUIRED, PHOTO_DETECTOR_OPTIONAL)[0]
    except Exception as e:                      # missing file (older repo) or no network
        if {c.__name__ for c in type(e).__mro__} & {"EntryNotFoundError", "LocalEntryNotFoundError"}:
            return None
        raise


def read_formulas(pr, gray: np.ndarray, regions: list[dict], lines: list[dict]) -> None:
    """Gives every `formula` region its `latex` (or `latex_unsure`, when the read is not to be trusted) and
    `latex_confidence`. The formula reader knows no Khmer and makes something up for it ("x² = 4 ឬ ២ × ៤ = ៨"), so
    a region with Khmer in its text needs a surer read. Not none at all: the line reader sees Khmer in some pure maths."""
    text = {x["id"]: x["text"] for x in lines}
    todo = [r for r in regions if r["label"] == "formula" and not r.get("background")]
    reader = pr.formula_reader() if todo else None
    for r in todo if reader is not None else ():
        x0, y0, x1, y1 = r["box"]
        m = 0.06 * min(x1 - x0, y1 - y0)
        crop = gray[max(0, int(y0 - m)):int(y1 + m) + 1, max(0, int(x0 - m)):int(x1 + m) + 1]
        got = reader.read(crop) if min(crop.shape) >= 8 else {"latex": ""}
        if got["latex"]:
            least = FORMULA_KHMER if KHMER.search("".join(text.get(i, "") for i in r["lines"])) else FORMULA_LEAST
            r["latex" if got["confidence"] >= least else "latex_unsure"] = got["latex"]
            r["latex_confidence"] = got["confidence"]


class PageReader:
    """Detector + reading order + line reader, loaded once.

    Optional second detector: `photo_detector` is used for modalities in PHOTO_MODALITIES (scene,
    auto). Without it (and with PHOTO_FROM_HUB off) `detector` is used for every modality.

    layout (v0.3 beta, preview): True loads the layout detector from the Hub (layout/), a path uses
    that layout.onnx (or folder). Each page then also gets `regions`, each line its `region`, and
    to_markdown() writes headings, lists, table rows and form fields (nary.structure). The text
    itself is the same as without layout.

    formulas (with layout): regions the layout calls `formula` are read as LaTeX (33 MB more, loaded from the Hub,
    formula/, for the first page that has one). A path uses that folder, False reads them as plain text."""

    def __init__(self, model: str | Path | None = None, detector: str | Path | None = None, threads: int = 0,
                 int8: bool = True, long_side: int = 1024, repo: str = REPO, red: str | None = None,
                 photo_detector: str | Path | None = None, photo_long_side: int = PHOTO_LONG_SIDE,
                 layout: bool | str | Path = False, formulas: bool | str | Path = True):
        from .detect.infer import Detector
        from .infer import Reader
        rdir, det = model_paths(model, detector, repo, int8)
        self.red = red                     # None: red_for(modality)
        self.reader = Reader(rdir, int8=int8, threads=threads)
        self.detector = Detector(str(det), long_side, threads=threads or None)
        self._photo = photo_detector if photo_detector else ("hub" if PHOTO_FROM_HUB and not detector else None)
        self._photo_detector = None
        self._make = lambda path: Detector(str(path), photo_long_side, threads=threads or None)
        self._repo = repo
        self.layout = None
        self.formulas, self._formula = formulas, None
        self._threads = threads
        if layout:
            from .layoutdet.infer import LayoutDetector
            path = _fetch(repo, LAYOUT_REQUIRED, LAYOUT_OPTIONAL)[0] if layout is True else Path(layout)
            if path.is_dir():
                path = path / "layout.onnx"
            self.layout = LayoutDetector(str(path), LAYOUT_LONG_SIDE, threads=threads or None)

    def formula_reader(self):
        """The formula reader, loaded on first use; None when it is switched off or the Hub has none."""
        on = getattr(self, "formulas", False)
        if on and self._formula is None:
            folder = formula_dir(self._repo) if on is True else Path(on)
            if folder is None:
                self.formulas = False
                return None
            from .formula.infer import FormulaReader
            self._formula = FormulaReader(folder, threads=self._threads)
        return self._formula if on else None

    def detector_for(self, modality: str):
        """The detector used for this modality (loads the photo detector on first use)."""
        photo = getattr(self, "_photo", None)
        if modality not in PHOTO_MODALITIES or photo is None:
            return self.detector
        if self._photo_detector is None:
            path = photo_detector_path(self._repo) if photo == "hub" else Path(photo)
            if path is not None and path.is_dir():
                path = path / "detect.onnx"
            self._photo_detector = self._make(path) if path is not None else self.detector
        return self._photo_detector

    def level(self, image, modality: str = "print"):
        """A photo taken askew, turned straight: (image, degrees it was turned; 0.0 when it was left alone). Lines on a
        page more than some 4 degrees askew are often found in pieces or missed. Read the returned image, and use the
        boxes with it: page = reader.read(reader.level("receipt.jpg")[0]). The command line does this by itself."""
        from PIL import Image, ImageOps
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        im = ImageOps.exif_transpose(image) if isinstance(image, Image.Image) else Image.fromarray(image)
        a = tilt([q for q, _ in self.detector_for(modality)(to_gray(im))])
        if abs(a) < LEVEL_FROM:
            return im, 0.0
        im = im.convert("RGB")
        ground = tuple(int(v) for v in np.median(np.asarray(im).reshape(-1, 3), axis=0))
        return im.rotate(a, expand=True, resample=Image.BICUBIC, fillcolor=ground), round(a, 1)

    def ready(self, image, modality: str = "print"):
        """A photo made ready for reading: turned straight (level) and, when its text is tiny, enlarged. (image, what was
        done: "" or e.g. "turned 11 degrees, enlarged"). Use the boxes with the returned image."""
        from PIL import Image
        im, a = self.level(image, modality)
        done = [f"turned {abs(a):.0f} degrees"] if a else []
        h = text_height([q for q, _ in self.detector_for(modality)(to_gray(im))])
        if h is not None and h < SMALL_TEXT and max(im.size) <= 2000:
            im = im.convert("RGB").resize((im.width * 2, im.height * 2), Image.LANCZOS)
            done.append("enlarged")
        return im, ", ".join(done)

    def read(self, image, modality: str = "print", region: tuple[int, int, int, int] | None = None,
             red: str | None = None, layout: bool | None = None, images: str | Path | None = None,
             name: str = "") -> Page:
        """images: a folder to save the layout's pictures and figures in (save_images), as
        <name>.figure-1.png and so on; to_markdown() then links them. red: "auto" removes red stamp-like shapes, "drop" all red ink, "keep" nothing; None: this
        reader's setting, else the modality's default (RED_DEFAULT). layout: False skips the layout
        detector for this page (None: use it when the reader has one)."""
        t0 = time.perf_counter()
        red = red_for(modality, red or getattr(self, "red", None))
        gray = to_gray(image, red=red)
        layout = getattr(self, "layout", None) if layout is not False else None
        # the layout detector sees stamps (it has a stamp label), so it gets the page with red ink kept
        lgray = (to_gray(image, red="keep") if red != "keep" else gray) if layout is not None else None
        H, W = gray.shape
        full = gray
        ox = oy = 0
        if region is not None:
            x0, y0, x1, y1 = (round(v) for v in region)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                raise ValueError(f"region {region} is empty or outside the {W}x{H} image")
            gray, ox, oy = gray[y0:y1, x0:x1], x0, y0
            if lgray is not None:
                lgray = lgray[y0:y1, x0:x1]
        found = read_lines(self.detector_for(modality), self.reader, gray, modality)
        lines = [{"id": k, "polygon": np.round(ln["polygon"] + [ox, oy], 1).tolist(), "text": ln["text"],
                  "confidence": ln["confidence"], "unsure": ln.get("unsure", []), "order": k}
                 for k, ln in enumerate(found)]
        lines = unstick(self.reader, full, undouble(self.reader, full, lines, modality), modality)
        lines = whole_prices(self.reader, full, lines, modality)
        regions = []
        if layout is not None:
            from . import forms
            from .structure import (BACKGROUND_CHARS, IMAGES, attach, clean, fit_tables, grow_tables, link_captions, main_ids,
                                    mark_lists, part_footer)
            from .tables import RULE, cells, column_cuts, cuts, drawn, gaps, has_grid, loose as cut_texts, missed, short, snap, unread
            found_regions = [dict(r, box=[r["box"][0] + ox, r["box"][1] + oy, r["box"][2] + ox, r["box"][3] + oy])
                             for r in layout(lgray)]
            found_regions = part_footer(lines, snap(grow_tables(lines, clean(found_regions)), full))
            regions, lines = attach(lines, found_regions)
            parts = {}
            for r in regions:
                if r["label"] == "table":
                    parts.update(cuts([lines[i] for i in r["lines"]], r["box"], full))
                    for i, p in short([lines[i] for i in r["lines"]], r["box"], full).items():
                        parts.setdefault(i, p)
            if parts:                                # a text box over two table cells, or one that is too short
                lines = read_parts(self.reader, full, lines, parts, modality)
                regions, lines = attach(lines, found_regions)
            parts = {}
            for r in regions:
                if r["label"] == "table":
                    parts.update(column_cuts([lines[i] for i in r["lines"]], r["box"], full))
            if parts:                                # the same without drawn lines: a box over two of the table's columns
                lines = read_parts(self.reader, full, lines, parts, modality, keep=0.8)
                regions, lines = attach(lines, found_regions)
            table = {i for r in regions if r["label"] == "table" for i in r["lines"]}
            parts = forms.cuts([x for x in lines if x["id"] not in table], regions, full)
            if parts:                                # "Name ...... Sok" read as one line: the field and its answer
                lines = read_parts(self.reader, full, lines, parts, modality, keep=0.6)
                regions, lines = attach(lines, found_regions)
            extra = forms.fill(lines, regions)       # a field's other half, when the layout detector missed it
            if extra:
                found_regions = found_regions + extra
                regions, lines = attach(lines, found_regions)
            new = [q for r in regions if r["label"] == "table" for q in missed([lines[i] for i in r["lines"]], r["box"], full)]
            if new:                                  # cells with ink where the detector found no text
                lines = read_missed(self.reader, full, lines, new, modality)
                regions, lines = attach(lines, found_regions)
            for new, sure in ((silent(lines, regions), 0.8),
                              ([q for r in regions if r["label"] == "table" for q in gaps([lines[i] for i in r["lines"]], r["box"], full)], 0.9)):
                if new:                              # a region without text, a number alone in a column without lines
                    lines = read_missed(self.reader, full, lines, new, modality, sure)
                    regions, lines = attach(lines, found_regions)
            again = {i: q for r in regions if r["label"] == "table" for i, q in cut_texts([lines[i] for i in r["lines"]], r["box"], full).items()}
            if again:                                # texts whose box cuts them
                lines = read_again(self.reader, full, lines, again, modality)
            fit_tables(lines, regions, lambda r: has_grid([lines[i] for i in r["lines"]], r["box"], full))
            mark_lists(lines, regions)
            main = main_ids(lines, regions)          # a lone box on the desk or keyboard around a photo
            text = [x for x in lines if x["region"] is not None and regions[x["region"]]["label"] not in IMAGES]
            loose = [x for x in lines if x["region"] is None and len(x["text"].strip()) <= BACKGROUND_CHARS]
            pics = [r for r in regions if r["label"] in IMAGES]
            dark = around_dark(full, [_box(x) for x in loose] + [r["box"] for r in pics], [_box(x) for x in text])
            x0, y0, x1, y1 = (f([_box(x)[i] for x in text], default=0) for i, f in enumerate((min, min, max, max)))
            for x, d in zip(loose, dark):            # white text on a dark part of the page itself is no background
                b = _box(x)
                x["background"] = d and not (x0 <= (b[0] + b[2]) / 2 <= x1 and y0 <= (b[1] + b[3]) / 2 <= y1)
            off = {r["id"] for r, d in zip(pics, dark[len(loose):]) if d}
            for r in regions:
                r["background"] = r["id"] not in main or r["id"] in off
                if r["label"] == "table":
                    slip = r.pop("slip", None)
                    r["cells"] = cells([lines[i] for i in r["lines"]], r["box"], full)   # one way for every table: tables.cells
                    if slip or not has_grid([lines[i] for i in r["lines"]], r["box"], full):
                        rules = drawn(r["cells"], lines, r["box"], full, slip["lean"] if slip else 0.0)
                        if rules is not None:
                            r["rules"] = rules               # the lines the paper really has
                    used = {i for c in r["cells"] for i in c["lines"]}
                    for i in r["lines"]:             # text beside the grid is no part of the table
                        if i not in used and lines[i]["text"].strip() and not RULE.match(lines[i]["text"]):
                            lines[i]["region"], lines[i]["background"] = None, False
                    r["lines"] = [i for i in r["lines"] if lines[i]["region"] is not None]
                    other = [_box(x) for x in lines if x["region"] != r["id"] and x["text"].strip()]
                    left = [b for b in unread([lines[i] for i in r["lines"]], r["box"], full)
                            if not any(c[0] < (b[0] + b[2]) / 2 < c[2] and c[1] < b[3] and b[1] < c[3] for c in other)]
                    if left:
                        r["unread"] = left           # ink in cells without text: handwriting, mostly
            link_captions(lines, regions)
            read_formulas(self, full, regions, lines)
            if images is not None:
                save_images(image, regions, images, name)
        return Page(width=W, height=H, lines=lines, regions=regions, seconds=round(time.perf_counter() - t0, 3))

    def read_pdf(self, path: str | Path, pages: str | list[int] | None = None, dpi: int = PDF_DPI,
                 text_layer: str = "auto", modality: str = "print", red: str | None = None,
                 layout: bool | None = None, images: str | Path | None = None, name: str = "") -> list[Page]:
        """images, name: as in read(), with the page number in the file names. text_layer: "auto" (read the image, and take the
        PDF's own text for the lines where it agrees with the page), "never" (the image only) or "always" (only the
        PDF's own text where there is some, even when it is broken: fast)."""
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
                if lines and text_layer == "always":
                    page = Page(width=W, height=H, lines=lines, source="pdf_text", legacy_font_suspect=legacy, text_layer="used")
                else:
                    t0 = time.perf_counter()
                    img = pg.render(scale=scale).to_pil()
                    page = self.read(img, modality, red=red, layout=layout, images=images,
                                     name=f"{name + '.' if name else ''}p{n}")
                    if lines:
                        page.lines, page.text_layer = exact_text(page.lines, *pdf_chars(pg, scale))
                        if page.text_layer == "used":
                            page.source = "pdf_text"
                    page.legacy_font_suspect = legacy and page.text_layer == "broken"      # plain English is no old font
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


def pdf_chars(pg, scale: float) -> tuple[list[str], np.ndarray]:
    """The characters of a PDF page's text layer in their stored order, and their boxes in page pixels."""
    import ctypes

    import pypdfium2.raw as raw
    tp = pg.get_textpage()
    try:
        height, n = pg.get_height(), tp.count_chars()
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        text, boxes = [], np.zeros((n, 4), np.float32)
        for i in range(n):
            u = raw.FPDFText_GetUnicode(tp, i)
            if text and 0xDC00 <= u < 0xE000 and 0xD800 <= ord(text[-1] or " ") < 0xDC00:       # an emoji comes in two halves
                text[-1] = chr(0x10000 + ((ord(text[-1]) - 0xD800) << 10) + u - 0xDC00)
                u = None
            text.append("" if u is None else chr(u or 0xFFFD))
            if raw.FPDFText_GetCharBox(tp, i, left, right, bottom, top):
                boxes[i] = left.value * scale, (height - top.value) * scale, right.value * scale, (height - bottom.value) * scale
        return ["\ufffd" if c and 0xD800 <= ord(c) < 0xE000 else c for c in text], boxes
    finally:
        tp.close()


def exact_text(lines: list[dict], chars: list[str], boxes: np.ndarray, alike: float = 0.97) -> tuple[list[dict], str]:
    """Lines read from the image, with the PDF's own text where it can be trusted, and what was done ("used",
    "partly", "broken"). It is trusted when it says the same as the lines read with confidence: half of them at least
    `alike` and a third to the letter. Khmer lines and the others are judged apart: fonts whose Khmer is broken often
    have good Latin letters."""
    from difflib import SequenceMatcher

    from .text import normalize
    bare = lambda t: re.sub(r"[\s\u200b-\u200d.\u2026]+", "", t)                        # noqa: E731
    same = lambda a, b: SequenceMatcher(None, bare(a), bare(b), autojunk=False).ratio()  # noqa: E731
    mid = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1) if len(boxes) else np.zeros((0, 2))
    real = (boxes[:, 2] > boxes[:, 0]) | (boxes[:, 3] > boxes[:, 1]) if len(boxes) else np.zeros(0, bool)
    found, votes = {}, {True: [], False: []}
    for ln in lines:
        x0, y0, x1, y1 = _box(ln)
        text, last = "", None
        for i in np.nonzero(real & (mid[:, 0] >= x0 - 2) & (mid[:, 0] <= x1 + 2) & (mid[:, 1] >= y0) & (mid[:, 1] <= y1))[0]:
            if last is not None and any(c.isspace() for c in chars[last + 1:i]):
                text += " "
            text += chars[i]
            last = i
        khmer = bool(KHMER.search(ln["text"]))
        text = normalize(re.sub(r"\s+", " ", text).strip())
        found[ln["id"]] = khmer, text, same(text, ln["text"])
        if (ln["confidence"] or 0) >= 0.8 and len(bare(ln["text"])) > 3:
            votes[khmer].append(found[ln["id"]][2])
    ok = {k: len(v) > 1 and float(np.median(v)) >= alike and np.mean(np.array(v) == 1) >= 1 / 3 for k, v in votes.items()}
    out = []
    for ln in lines:
        khmer, text, like = found[ln["id"]]
        use = ok[khmer] and text and like >= 0.6 and bool(KHMER.search(text)) == khmer
        out.append(dict(ln, text=text, confidence=None, unsure=[]) if use else ln)
    share = np.mean([x["confidence"] is None for x in out]) if out else 0.0
    return out, "used" if share >= 0.9 else "partly" if share > 0 else "broken"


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
                          "text": t, "confidence": None, "unsure": [], "order": len(lines)})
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


def read_page(image, modality: str = "print", region=None, model=None, detector=None, threads: int = 0,
              red: str | None = None, layout: bool | str = False, images: str | Path | None = None) -> Page:
    """Read one page image (path, PIL image or numpy array). Models load once and are reused.
    red="drop" removes red ink (stamps, seals) before reading. layout=True (v0.3 beta, preview)
    adds layout regions and structured Markdown; images="out/images" also saves its pictures and
    figures there."""
    return _default(model=model, detector=detector, threads=threads, red=red,
                    layout=layout or images is not None).read(image, modality, region, images=images)


def read_pdf(path, pages=None, dpi: int = PDF_DPI, text_layer: str = "auto", model=None, detector=None,
             threads: int = 0, red: str | None = None, layout: bool | str = False,
             images: str | Path | None = None) -> list[Page]:
    """Read a PDF: its Khmer text layer where there is one, otherwise its rendered pages. layout=True
    (v0.3 beta, preview): regions and structured Markdown for the pages read from the image, and with
    images="out/images" their pictures and figures as files."""
    return _default(model=model, detector=detector, threads=threads, red=red,
                    layout=layout or images is not None).read_pdf(path, pages, dpi, text_layer, images=images)
