"""Command line: read pages, PDFs or single line images.

    nary page.jpg                          # text in reading order
    nary page.jpg scan.png --format md     # one result per file, paragraphs as blocks
    nary report.pdf --pages 1-3 --format json --out results/
    nary sign.jpg --modality scene         # photos of signs and streets
    nary page.jpg --region 0,0,1200,400    # only that part of the page (x0,y0,x1,y1)
    nary report.pdf --format md --out out/ --images      # also save its pictures and figures in out/images/
    nary receipt.jpg --format fields       # preview: shop, date, total, ... as JSON (receipts, invoices, letters, forms, certificates)
    nary lease.jpg --format fields --schema my_fields.json        # your own list of fields
    nary line1.png line2.png --lines       # inputs are single cropped lines (the v0.1 behaviour)

Models come from the Hub (Nary-ocr/nary-ocr-small) on first use unless --model / --detector are
given. --out: a file for one input, else a folder (one <name>.<format> per input, PDF pages as
<name>.p<N>.<format>). Without --out the result is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LINE_ROTATE = 1.2      # --lines: a crop this much taller than wide is also read turned 90 degrees

EXT = {"text": "txt", "md": "md", "json": "json", "fields": "fields.json"}


def render(page, fmt: str, doc_type: str | None = None, schema: dict | None = None) -> str:
    if fmt == "fields":
        return json.dumps(page.to_fields(doc_type, schema), ensure_ascii=False, indent=1)
    return page.to_json() if fmt == "json" else page.to_markdown() if fmt == "md" else page.to_text()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nary", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images (jpg, png, ...) or PDFs")
    ap.add_argument("--format", choices=list(EXT), default="text")
    ap.add_argument("--out", help="output file (one input) or folder")
    ap.add_argument("--pages", help="PDF pages, e.g. 1-3,5 (default: all)")
    ap.add_argument("--dpi", type=int, default=200, help="PDF render resolution for pages read from the image")
    ap.add_argument("--text-layer", choices=["auto", "never", "always"], default="auto",
                    help="PDF text layer: use it where it agrees with the page (auto), never, or always (fast, often broken)")
    ap.add_argument("--modality", default="print", choices=["print", "scene", "auto", "handwriting", "whiteboard", "generic"],
                    help="auto: read every line as print and as scene and keep the more confident read (slower)")
    ap.add_argument("--region", help="x0,y0,x1,y1: read only this part of each image")
    ap.add_argument("--model", help="reader folder (default: from the Hub)")
    ap.add_argument("--detector", help="detector .onnx (default: from the Hub)")
    ap.add_argument("--photo-detector", help="detector .onnx for --modality scene/auto (default: from the Hub; "
                    "with --detector alone, --detector is used for every modality)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--fp32", action="store_true", help="the float reader instead of int8")
    ap.add_argument("--lines", action="store_true", help="inputs are single line images: print one text per line")
    ap.add_argument("--red", choices=["auto", "drop", "keep"], default=None,
                    help="red ink before reading: auto removes stamp-like shapes, drop all red, keep none "
                         "(default: auto for documents, keep for --modality scene/handwriting)")
    ap.add_argument("--layout", nargs="?", const=True, default=False, metavar="ONNX",
                    help="v0.3 beta (preview): also find layout regions (title, table, form fields, ...) and "
                         "write structured Markdown; optionally a layout.onnx (default: from the Hub)")
    ap.add_argument("--formulas", metavar="FOLDER", help="with --layout: the formula reader's folder (default: from the Hub)")
    ap.add_argument("--no-formulas", action="store_true", help="with --layout: read formulas as plain text")
    ap.add_argument("--doc-type", choices=["receipt", "invoice", "official_letter", "application_form", "certificate", "other"],
                    help="with --format fields: the kind of document (default: found from the page)")
    ap.add_argument("--schema", help='with --format fields: a JSON file with your own fields, '
                    '{"fields": {"room": {"names": ["បន្ទប់", "Room"], "type": "text"}}} (docs/FIELDS.md)')
    ap.add_argument("--no-level", action="store_true", help="do not turn a photo straight that was taken askew (boxes then fit the original)")
    ap.add_argument("--images", action="store_true",
                    help="save the page's pictures and figures as files in an images/ folder next to the output "
                         "and link them in the Markdown (needs --out, turns --layout on)")
    a = ap.parse_args(argv)
    if a.images and not a.out:
        ap.error("--images needs --out")

    schema = json.loads(Path(a.schema).read_text(encoding="utf-8")) if a.schema else None

    if a.lines:
        from .infer import Reader
        from .page import reader_dir
        model = a.model or reader_dir(int8=not a.fp32)
        reader = Reader(model, int8=not a.fp32, threads=a.threads)
        for path, r in zip(a.inputs, reader.read_scored(a.inputs, a.modality, rotate=LINE_ROTATE)):
            print(f"{path}\t{r['text']}\t{r['confidence']}")
        return

    from .page import PageReader
    pr = PageReader(a.model, a.detector, threads=a.threads, int8=not a.fp32, red=a.red,
                    photo_detector=a.photo_detector, layout=a.layout or a.images or a.format == "fields",
                    formulas=False if a.no_formulas else a.formulas or True)
    region = tuple(float(v) for v in a.region.split(",")) if a.region else None
    if region is not None and len(region) != 4:
        ap.error("--region needs four numbers: x0,y0,x1,y1")
    results: list[tuple[str, object]] = []
    one = len(a.inputs) == 1 and bool(a.out) and bool(Path(a.out).suffix) and Path(a.inputs[0]).suffix.lower() != ".pdf"
    images = (Path(a.out).parent if one else Path(a.out)) / "images" if a.images else None
    for inp in a.inputs:
        p = Path(inp)
        if not p.exists():
            ap.error(f"no such file: {inp}")
        if p.suffix.lower() == ".pdf":
            for page in pr.read_pdf(p, a.pages, a.dpi, a.text_layer, a.modality, images=images, name=p.stem):
                results.append((f"{p.stem}.p{page.page_number}", page))
        else:
            img, turned = (p, 0.0) if region or a.no_level else pr.level(p, a.modality)
            if turned:
                print(f"{p.name}: taken {abs(turned):.0f} degrees askew, turned straight; the boxes fit the turned image (--no-level: off)", file=sys.stderr)
            results.append((p.stem, pr.read(img if turned else p, a.modality, region, images=images, name=p.stem)))
    if a.out and len(results) == 1 and Path(a.out).suffix:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(render(results[0][1], a.format, a.doc_type, schema) + "\n", encoding="utf-8")
        print(f"-> {a.out}", file=sys.stderr)
    elif a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, page in results:
            (out / f"{name}.{EXT[a.format]}").write_text(render(page, a.format, a.doc_type, schema) + "\n", encoding="utf-8")
        print(f"{len(results)} result(s) -> {out}/", file=sys.stderr)
    elif a.format in ("json", "fields") and len(results) > 1:
        print(json.dumps({name: page.to_dict() if a.format == "json" else page.to_fields(a.doc_type, schema) for name, page in results},
                         ensure_ascii=False, indent=1))
    else:
        for k, (name, page) in enumerate(results):
            if len(results) > 1:
                print(("\n" if k else "") + f"==> {name} <==")
            print(render(page, a.format, a.doc_type, schema))


if __name__ == "__main__":
    main()
