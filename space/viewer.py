"""The Space's result viewer: pages read by nary turned into one self-contained HTML page
(viewer.html with the data inlined), shown in an iframe. Everything interactive (boxes, hover,
tabs, downloads) runs in the browser, so a click costs no round trip to the Space.

Also the single-line result cards (plain HTML, no script).
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from nary.infer import unsure_spans
from nary.structure import FILLER, line_box, markdown_of
from nary.structure import blocks as structure_blocks

HERE = Path(__file__).parent
TEMPLATE = (HERE / "viewer.html").read_text(encoding="utf-8")
IMAGE_SIDE = 1600        # page image long side in the viewer (boxes stay in page pixels)
VIEWER_HEIGHT = 900
REPORT_URL = "https://github.com/M0nGKol/nary-ocr/issues/new"
THR = 0.9


def _jpeg(rgb: np.ndarray, side: int, quality: int) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, side / max(h, w))
    img = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _plain_blocks(page) -> list[dict]:
    """Without layout regions: the reader's paragraphs (Page.blocks) as plain blocks."""
    return [{"kind": "paragraph", "region": None,
             "lines": [{"id": x["id"], "text": x["text"], "confidence": x.get("confidence")} for x in b]}
            for b in page.blocks()]


def paper_box(rgb: np.ndarray, lines: list[dict], regions: list[dict]) -> list[float]:
    """The part of the image the document view shows: the whole page, or in a photo of a page on a desk only the
    page, taken as the area with text and regions plus a margin, when what lies around it is clearly darker."""
    H, W = rgb.shape[:2]
    boxes = [line_box(x) for x in lines] + [r["box"] for r in regions if not r.get("background")]
    if not boxes:
        return [0, 0, W, H]
    x0, y0, x1, y1 = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
    m = 0.06 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    gray = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    a, b, c, d = (int(v) for v in (x0 / W * 256, y0 / H * 256, np.ceil(x1 / W * 256), np.ceil(y1 / H * 256)))
    out = np.ones((256, 256), bool)
    out[b:d, a:c] = False
    if out.mean() < 0.08 or np.median(gray[out]) > 0.85 * np.percentile(gray[b:d, a:c], 70):
        return [0, 0, W, H]
    return [round(float(v), 1) for v in (x0, y0, x1, y1)]


def page_data(page, rgb: np.ndarray, layout: bool, number: int) -> dict:
    regions = page.regions if layout else []
    bs = structure_blocks(page.lines, regions) if regions else _plain_blocks(page)
    notices = []
    layer = getattr(page, "text_layer", "")
    if layer == "used":
        notices.append({"kind": "info", "text": "The PDF's own text agrees with what is on this page, so it is used: that text is exact and "
                                                "has no confidence."})
    elif layer in ("partly", "broken") and not page.legacy_font_suspect:
        notices.append({"kind": "info", "text": "This PDF's hidden text is broken (what you get when you copy from it), so Nary read the page "
                                                "itself" + (". Lines where the hidden text is right use it." if layer == "partly" else ".")})
    if getattr(page, "legacy_font_suspect", False):
        notices.append({"kind": "warn", "text": "This PDF's text layer looks like an old Khmer font (Limon, ABC), so the page "
                                                "was read from the image instead."})
    if layout and page.source == "ocr" and not page.regions and page.lines:
        notices.append({"kind": "info", "text": "No document layout found: lines only. Layout regions are for documents; "
                                                "a photo of a sign or a street comes out as lines."})
    low = [x for x in page.lines if x.get("confidence") is not None and x["confidence"] < 0.5]
    if page.lines and len(low) > 0.3 * len(page.lines):
        notices.append({"kind": "warn", "text": f"{len(low)} of {len(page.lines)} lines are likely wrong: the image may be "
                                                "blurry, small, tilted or handwritten. A sharper, straighter photo usually helps."})
    left = sum(len(r.get("unread") or []) for r in regions if not r.get("background"))
    if left:
        notices.append({"kind": "info", "text": f"{left} place{'s' if left > 1 else ''} with writing could not be read. The document shows "
                                                "the picture there; the text and the downloads do not have it."})
    lines = [{"id": x["id"], "order": x["order"], "text": x["text"], "confidence": x.get("confidence"),
              "unsure": x.get("unsure") or [], "polygon": [[round(float(a)), round(float(b))] for a, b in x["polygon"]], "region": x.get("region")}
             for x in sorted(page.lines, key=lambda x: x["order"])]
    shown = {x["id"] for b in bs for x in b["lines"]}
    shown |= {i for b in bs for q in b.get("pairs", []) for i in (q["key_line"], q["value_line"])}
    away = [x["id"] for x in lines if regions and x["id"] not in shown and not FILLER.match(x["text"] or "")]   # the desk around a photo
    facts = page.to_fields() if regions else None
    return {"number": number, "source": page.source, "away": away, "facts": facts if facts and facts["fields"] else None,
            "paper": paper_box(rgb, [x for x in lines if x["id"] not in away], regions), "width": page.width, "height": page.height,
            "seconds": float(page.seconds or 0.0), "image": _jpeg(rgb, IMAGE_SIDE, 82),
            "lines": lines, "regions": regions, "blocks": bs, "notices": notices, "json": page.to_dict()}


def page_markdown(page, layout: bool) -> str:
    if layout and page.regions:
        return markdown_of(structure_blocks(page.lines, page.regions))
    return page.to_markdown()


def build(pages: list, images: list[np.ndarray], name: str, layout: bool) -> str:
    """The iframe with the whole result for these pages (and their RGB images)."""
    data = {
        "name": Path(name).stem or "nary",
        "layout": bool(layout),
        "pages": [page_data(p, im, layout, p.page_number or i) for i, (p, im) in enumerate(zip(pages, images), 1)],
        "md": [page_markdown(p, layout) for p in pages],
        "report": REPORT_URL + "?title=" + quote("Wrong result on the Space") + "&body=" + quote(
            "What went wrong (and the right text, if you know it):\n\n"
            "Kind of document:\n\nPlease attach the image only if it holds nothing private.\n"),
    }
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    doc = TEMPLATE.replace("__NARY_DATA__", blob)
    return (f'<iframe title="Nary result" srcdoc="{html.escape(doc, quote=True)}" '
            f'style="width:100%;height:{VIEWER_HEIGHT}px;border:0;border-radius:12px" allow="clipboard-write"></iframe>')


EMPTY = (
    '<div style="height:420px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;'
    'border:1.5px dashed var(--block-border-color,#C9C5BD);border-radius:12px;text-align:center;padding:24px">'
    '<div style="font-size:18px;font-weight:600">Your result shows here</div>'
    '<div style="max-width:440px;opacity:.75">Upload a photo, scan or PDF (or pick a sample) and press <b>Read document</b>. '
    'You get the same page back as text you can copy, search and correct, with its fields and tables ready to download.</div></div>')


# --- single lines ---------------------------------------------------------------------------------

def _col(c: float) -> tuple[str, str]:
    return ("#166534", "#DCFCE7") if c >= THR else ("#92400E", "#FEF3C7") if c >= 0.5 else ("#991B1B", "#FEE2E2")


def _marked(r: dict) -> str:
    """The line's text with the characters the reader is least sure of underlined."""
    text, out, at = r["text"], [], 0
    for a, b, c in unsure_spans(r.get("clusters") or []):
        col = "#B91C1C" if c < 0.5 else "#B45309"
        out += [html.escape(text[at:a]), f'<span title="{c:.2f}" style="text-decoration:underline wavy {col} 1.5px;'
                f'text-underline-offset:5px;text-decoration-skip-ink:none">{html.escape(text[a:b])}</span>']
        at = b
    return "".join(out) + html.escape(text[at:])


HOW = {"print": "print", "scene": "scene", "handwriting": "handwriting", "whiteboard": "whiteboard", "generic": "generic"}


def line_cards(results: list[dict], crops: list[np.ndarray], names: list[str], asked: str) -> str:
    """One card per cropped line: the crop, the text, its confidence and how it was read."""
    n = len(results)
    low = sum(1 for r in results if 0.5 <= r["confidence"] < THR)
    bad = sum(1 for r in results if r["confidence"] < 0.5)
    head = (f'<div style="display:flex;flex-wrap:wrap;gap:8px 20px;align-items:baseline;padding:4px 2px 10px">'
            f'<span><b style="font-size:20px">{n}</b> line{"s" if n != 1 else ""}</span>'
            f'<span><b style="font-size:20px;color:#B45309">{low}</b> to check</span>'
            f'<span><b style="font-size:20px;color:#B91C1C">{bad}</b> likely wrong</span>'
            f'<span style="font-size:13px;opacity:.75">Underlined = the characters the reader is least sure of</span></div>')
    cards = []
    for r, crop, name in zip(results, crops, names):
        fg, bg = _col(r["confidence"])
        chips = [f"Read as {HOW.get(r.get('modality'), r.get('modality') or '')}"]
        if asked == "auto":
            chips.append("Auto: kept the more confident read")
        if r.get("rotation"):
            chips.append(f"Turned 90° to the {'right' if r['rotation'] == 90 else 'left'}")
        if r.get("reread"):
            chips.append("Re-read at double width (dense line)")
        note = ""
        if r["confidence"] < 0.5:
            note = "Likely wrong. A sharper crop, or the whole page in the Page mode, usually reads better."
        elif r.get("modality") == "handwriting":
            note = "Handwriting is the reader's weakest area: check this line."
        tries = r.get("tries") or []
        tries_html = ""
        if len(tries) > 1:
            rows = "".join(
                f'<div style="display:flex;gap:10px;padding:3px 6px;border-radius:6px;{"background:rgba(22,163,74,.12)" if (t["modality"], t["rotation"]) == (r.get("modality"), r.get("rotation")) else ""}">'
                f'<span style="flex:0 0 150px;opacity:.75">{html.escape(t["modality"])}{", turned " + str(t["rotation"]) + "°" if t["rotation"] else ""}</span>'
                f'<span style="flex:1">{html.escape(t["text"])}</span><b style="color:{_col(t["confidence"])[0]}">{t["confidence"]:.2f}</b></div>'
                for t in tries)
            tries_html = f'<details style="margin-top:6px"><summary style="cursor:pointer;font-size:13px">How it was read ({len(tries)} tries)</summary><div style="font-size:13px;margin-top:4px">{rows}</div></details>'
        cards.append(
            '<article style="display:flex;flex-wrap:wrap;gap:14px;padding:12px;margin-bottom:10px;border:1px solid var(--block-border-color,#E4E2DD);border-radius:12px">'
            f'<div style="flex:0 0 240px"><img src="{_jpeg(crop, 480, 85)}" alt="Cropped line {html.escape(name)}" style="max-width:240px;max-height:110px;border-radius:6px;border:1px solid var(--block-border-color,#E4E2DD)">'
            f'<div style="font-size:12px;opacity:.7;margin-top:4px">{html.escape(name)}</div></div>'
            '<div style="flex:1 1 300px;min-width:0">'
            f'<div style="display:flex;gap:10px;align-items:flex-start"><div style="flex:1;font-size:22px;line-height:1.5;word-break:break-word">{_marked(r) or "<i>(nothing read)</i>"}</div>'
            f'<span style="font-weight:700;font-size:13px;padding:3px 8px;border-radius:6px;color:{fg};background:{bg}">{r["confidence"]:.2f}</span></div>'
            '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px">'
            + "".join(f'<span style="font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--block-border-color,#E4E2DD)">{html.escape(c)}</span>' for c in chips)
            + "</div>"
            + (f'<div style="font-size:12px;margin-top:6px;padding:5px 8px;border-radius:6px;background:rgba(245,158,11,.14)">{html.escape(note)}</div>' if note else "")
            + tries_html + "</div></article>")
    return head + "".join(cards)
