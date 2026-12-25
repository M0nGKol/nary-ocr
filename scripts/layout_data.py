"""Layout training data: rendered Khmer pages -> nary.layout pages, and packing for the Hub.

    # khmer-renderer pages (labels v2) -> grey JPEG pages + layout.jsonl
    python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_train --out data/layout/rendered/train
    python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_val --out data/layout/rendered/val
    # the same validation pages as phone photos (a second, harder validation set)
    python scripts/layout_data.py photos --src data/layout/rendered/val --out data/layout/rendered/val_photo --preview 12
    # the rendered sets -> tar shards (train-000.tar, val-000.tar), upload, and back on Colab
    python scripts/layout_data.py pack --src data/layout/rendered --out data/layout_tars
    hf upload Nary-ocr/nary-layout data/layout_tars . --repo-type dataset --private
    python scripts/layout_data.py unpack --repo Nary-ocr/nary-layout --out /content/data/layout/rendered

Rendered pages: every region and non-text item (stamp, signature, ornament) becomes a region with
its label; display formulas stay regions (label formula); the text lines are kept too (polygon,
text, role, ignore) for later structure scoring. Pages are saved grey, long side --long-side, JPEG
quality 90 (the render folder's PNGs are about 10 times bigger). DocLayNet pages come from
scripts/prepare_layout.py. The Hub copy is private: DocLayNet is CDLA-Permissive-1.0, the rendered
pages are Nary's own (the renderer code stays private).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.layout import LABELS


AMOUNT = re.compile(r"[0-9០-៩][0-9០-៩,.]*\s*៛|\$\s*[0-9]|[0-9][0-9,.]*\s*\$")


def fix_receipt(regions: list[dict], lines: list[dict]) -> tuple[list[dict], int]:
    """Receipt pages from khmer-renderer: the exchange-rate line ("1$ = 4,100៛") is text, not a formula,
    and the item rows, VAT and total (each a paragraph ending in an amount) are one table, as a person
    would label them. Returns (regions, number of changes); running it twice changes nothing."""
    def ends_in_amount(r):
        idx = r.get("lines") or []
        return r["label"] == "paragraph" and len(idx) >= 2 and bool(AMOUNT.search(lines[idx[-1]].get("text", "")))
    out, run, changes = [], [], 0
    def flush():
        nonlocal changes
        if len(run) >= 2:
            pts = [pt for r in run for pt in r["polygon"]]
            x0, y0 = min(x for x, _ in pts), min(y for _, y in pts)
            x1, y1 = max(x for x, _ in pts), max(y for _, y in pts)
            out.append({"id": run[0]["id"], "label": "table", "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                        "lines": [i for r in run for i in r.get("lines", [])],
                        "rows": [r.get("lines", []) for r in run]})
            changes += len(run)
        else:
            out.extend(run)
        run.clear()
    for r in regions:
        if r["label"] == "formula":
            r = dict(r, label="paragraph"); changes += 1
        if ends_in_amount(r):
            run.append(r); continue
        flush(); out.append(r)
    flush()
    for i, r in enumerate(out):
        r["id"] = i
    return out, changes


def fix_receipts(folder: Path) -> None:
    """Apply fix_receipt to an already converted folder's layout.jsonl (images untouched)."""
    path = folder / "layout.jsonl"
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(s) for s in fh if s.strip()]
    pages = changes = 0
    for row in rows:
        if row.get("layout") == "receipt":
            row["regions"], c = fix_receipt(row["regions"], row.get("lines", []))
            pages += 1; changes += c
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    labels = Counter(r["label"] for row in rows for r in row["regions"])
    print(f"{path}: {pages} receipt pages, {changes} regions changed; regions now {dict(labels.most_common())}")


def rendered(src: Path, out: Path, long_side: int = 1024, preview: int = 0) -> dict:
    with open(src / "labels.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(s) for s in fh if s.strip()]
    (out / "images").mkdir(parents=True, exist_ok=True)
    if preview:
        (out / "previews").mkdir(exist_ok=True)
    labels, skipped, n = Counter(), Counter(), 0
    with open(out / "layout.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            img = cv2.imread(str(src / row["image"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                skipped["no image"] += 1
                continue
            s = min(1.0, long_side / max(img.shape))
            if s < 1.0:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            def scale(poly, s=s):
                return [[round(x * s, 1), round(y * s, 1)] for x, y in poly]

            regions = []
            for r in row.get("regions", []) + row.get("items", []):
                if r["label"] not in LABELS:
                    skipped[f"label {r['label']}"] += 1
                    continue
                regions.append({"id": len(regions), "label": r["label"], "polygon": scale(r["polygon"]),
                                **({"lines": r["lines"]} if "lines" in r else {}),
                                **({"cells": r["cells"]} if "cells" in r else {})})
            if not regions:
                skipped["no regions"] += 1
                continue
            lines = [{"polygon": scale(ln["polygon"]), "text": ln.get("text", ""), "role": ln.get("role"),
                      **({"ignore": True} if ln.get("ignore") else {})} for ln in row.get("lines", [])]
            if row.get("layout") == "receipt":
                regions, _ = fix_receipt(regions, lines)
            labels.update(r["label"] for r in regions)
            key = f"rendered-{out.name}-{row['key']}"
            name = f"images/{key}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rec = {"key": key, "image": name, "width": img.shape[1], "height": img.shape[0],
                   "set": f"rendered_{out.name}", "source": "rendered", "layout": row.get("layout"),
                   "style": row.get("style"), "regions": regions, "lines": lines}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n <= preview:
                from nary.layoutdet.infer import draw
                boxes = [{"label": r["label"], "box": [*np.min(r["polygon"], 0), *np.max(r["polygon"], 0)]} for r in regions]
                cv2.imwrite(str(out / "previews" / f"{key}.jpg"), draw(img, boxes), [cv2.IMWRITE_JPEG_QUALITY, 85])
    report = {"pages": n, "regions": dict(labels.most_common()), "skipped": dict(skipped), "src": str(src),
              "long_side": long_side}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{src} -> {out}: {n} pages; regions {dict(labels.most_common())}; skipped {dict(skipped)}")
    return report


def labelme(src: Path, out: Path, long_side: int = 1024) -> dict:
    """Hand-labelled real pages (labelme JSON next to each image, rectangles, labels from
    docs/layout_labels.txt) -> grey JPEG pages + layout.jsonl, like rendered(). Shape order = reading
    order; a shared group_id links a form_key to its form_value; <stem>.table<N>.csv (or .md / .html) next to
    the image = the N-th table's true content (in reading order)."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels, problems, n = Counter(), [], 0
    with open(out / "layout.jsonl", "w", encoding="utf-8") as f:
        for js in sorted(src.glob("*.json")):
            d = json.loads(js.read_text(encoding="utf-8"))
            img_path = js.with_name(Path(d.get("imagePath") or js.stem).name)
            if not img_path.exists():
                cands = [q for q in js.parent.glob(js.stem + ".*") if q.suffix.lower() in (".jpg", ".jpeg", ".png")]
                img_path = cands[0] if cands else img_path
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                problems.append(f"{js.name}: image not found"); continue
            s = min(1.0, long_side / max(img.shape))
            if s < 1.0:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            regions, fields, tables = [], {}, 0
            for sh in d.get("shapes", []):
                lab = sh.get("label", "").strip()
                if lab not in LABELS:
                    problems.append(f"{js.name}: unknown label {lab!r}"); continue
                if sh.get("shape_type", "rectangle") not in ("rectangle", "polygon"):
                    problems.append(f"{js.name}: {lab} is a {sh.get('shape_type')}, draw rectangles"); continue
                xs = [x * s for x, _ in sh["points"]]; ys = [y * s for _, y in sh["points"]]
                x0, y0, x1, y1 = (round(v, 1) for v in (min(xs), min(ys), max(xs), max(ys)))
                r = {"id": len(regions), "label": lab, "order": len(regions), "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}
                if lab == "table":
                    tables += 1
                    for ext in (".csv", ".md", ".html"):
                        tf = js.with_name(f"{js.stem}.table{tables}{ext}")
                        if tf.exists():
                            r["table_truth"] = {"format": ext[1:], "text": tf.read_text(encoding="utf-8")}
                    if "table_truth" not in r:
                        problems.append(f"{js.name}: table {tables} has no {js.stem}.table{tables}.csv")
                if lab in ("form_key", "form_value"):
                    g = sh.get("group_id")
                    if g is None:
                        problems.append(f"{js.name}: {lab} without group_id")
                    else:
                        r["group"] = g
                        fields.setdefault(g, {})[lab] = r["id"]
                regions.append(r); labels[lab] += 1
            if not regions:
                problems.append(f"{js.name}: no boxes"); continue
            for g, kv in fields.items():
                if "form_key" not in kv:
                    problems.append(f"{js.name}: group {g} has a value but no key")
            key = f"real-{js.stem}"
            name = f"images/{key}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            f.write(json.dumps({"key": key, "image": name, "width": img.shape[1], "height": img.shape[0],
                                "set": f"real_{out.name}", "source": "real", "layout": js.stem.split("-")[0],
                                "regions": regions, "fields": [{"group": g, **kv} for g, kv in sorted(fields.items())]},
                               ensure_ascii=False) + "\n")
            n += 1
    report = {"pages": n, "regions": dict(labels.most_common()), "problems": problems, "src": str(src)}
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{src} -> {out}: {n} pages; regions {dict(labels.most_common())}")
    for p_ in problems:
        print("  PROBLEM", p_)
    return report


def photos(src: Path, out: Path, long_side: int = 1024, preview: int = 0, seed: int = 7) -> dict:
    """A converted folder's pages as phone photos (nary.layoutdet.photo), fixed by the seed: a validation
    set that shows how the detector copes with photos. Text lines are not carried over."""
    import random

    from nary.layout import LABELS as names
    from nary.layoutdet.photo import photo
    from nary.layoutdet.targets import page_boxes
    ids_of = {k: i for i, k in enumerate(names)}
    (out / "images").mkdir(parents=True, exist_ok=True)
    with open(src / "layout.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(s) for s in fh if s.strip()]
    labels, n = Counter(), 0
    with open(out / "layout.jsonl", "w", encoding="utf-8") as f:
        for k, row in enumerate(rows):
            if row.get("style") == "photo":
                continue
            img = cv2.imread(str(src / row["image"]), cv2.IMREAD_GRAYSCALE)
            boxes, ids = page_boxes(row["regions"] + row.get("items", []), ids_of)
            img, boxes, ids = photo(img, boxes, ids, long_side, random.Random(f"{seed}-{k}"))
            regions = [{"id": j, "label": names[i], "polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in
                                                                ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]}
                       for j, ((x0, y0, x1, y1), i) in enumerate(zip(boxes, ids))]
            key = f"photo-{row['key']}"
            cv2.imwrite(str(out / f"images/{key}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            f.write(json.dumps({"key": key, "image": f"images/{key}.jpg", "width": img.shape[1], "height": img.shape[0],
                                "set": f"rendered_{out.name}", "source": "rendered", "layout": row.get("layout"),
                                "style": "photo", "regions": regions}, ensure_ascii=False) + "\n")
            labels.update(r["label"] for r in regions)
            n += 1
            if n <= preview:
                from nary.layoutdet.infer import draw
                (out / "previews").mkdir(exist_ok=True)
                cv2.imwrite(str(out / "previews" / f"{key}.jpg"), draw(img, [
                    {"label": r["label"], "box": [*r["polygon"][0], *r["polygon"][2]]} for r in regions]))
    report = {"pages": n, "regions": dict(labels.most_common()), "src": str(src), "seed": seed}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{src} -> {out}: {n} photo pages; regions {dict(labels.most_common())}")
    return report


def pack(src: Path, out: Path, pages_per_tar: int = 2000) -> None:
    """Every folder under src (data/layout/rendered: train, val) with a layout.jsonl -> <name>-<split>-NNN.tar (paths kept relative to src)."""
    out.mkdir(parents=True, exist_ok=True)
    for jsonl in sorted(src.rglob("layout.jsonl")):
        d = jsonl.parent
        rel = d.relative_to(src)
        tag = "-".join(rel.parts)
        with open(jsonl, encoding="utf-8") as fh:
            rows = [json.loads(s) for s in fh if s.strip()]
        for k in range(0, max(len(rows), 1), pages_per_tar):
            path = out / f"{tag}-{k // pages_per_tar:03d}.tar"
            with tarfile.open(path, "w") as t:
                if k == 0:
                    for extra in ("layout.jsonl", "report.json"):
                        if (d / extra).exists():
                            t.add(d / extra, arcname=str(rel / extra))
                for r in rows[k: k + pages_per_tar]:
                    t.add(d / r["image"], arcname=str(rel / r["image"]))
            print(f"  {path.name}: {min(pages_per_tar, len(rows) - k)} pages, {path.stat().st_size / 1e6:.0f} MB", flush=True)


def unpack(repo: str, out: Path) -> None:
    from huggingface_hub import snapshot_download
    local = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["*.tar"]))
    out.mkdir(parents=True, exist_ok=True)
    for t in sorted(local.glob("*.tar")):
        with tarfile.open(t) as tf:
            tf.extractall(out, filter="data")
        print(f"  {t.name} -> {out}", flush=True)
    for j in sorted(out.rglob("layout.jsonl")):
        with open(j, encoding="utf-8") as fh:
            print(f"{j}: {sum(1 for _ in fh)} pages")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rendered")
    r.add_argument("--src", type=Path, required=True, help="a render_pages.py output folder (labels v2)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--long-side", type=int, default=1024)
    r.add_argument("--preview", type=int, default=0)
    ph = sub.add_parser("photos", help="a converted folder -> the same pages as phone photos (a fixed validation set)")
    ph.add_argument("--src", type=Path, required=True)
    ph.add_argument("--out", type=Path, required=True)
    ph.add_argument("--long-side", type=int, default=1024)
    ph.add_argument("--preview", type=int, default=0)
    lm = sub.add_parser("labelme", help="hand-labelled real pages (labelme JSON) -> layout.jsonl")
    lm.add_argument("--src", type=Path, required=True)
    lm.add_argument("--out", type=Path, required=True)
    lm.add_argument("--long-side", type=int, default=1024)
    fx = sub.add_parser("fix-receipts", help="relabel receipts in already converted folders")
    fx.add_argument("folders", type=Path, nargs="+")
    p = sub.add_parser("pack")
    p.add_argument("--src", type=Path, default=ROOT / "data" / "layout" / "rendered")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "layout_tars")
    p.add_argument("--pages-per-tar", type=int, default=2000)
    u = sub.add_parser("unpack")
    u.add_argument("--repo", default="Nary-ocr/nary-layout")
    u.add_argument("--out", type=Path, default=Path("/content/data/layout/rendered"))
    a = ap.parse_args()
    if a.cmd == "rendered":
        rendered(a.src, a.out, a.long_side, a.preview)
    elif a.cmd == "photos":
        photos(a.src, a.out, a.long_side, a.preview)
    elif a.cmd == "labelme":
        labelme(a.src, a.out, a.long_side)
    elif a.cmd == "fix-receipts":
        for f in a.folders:
            fix_receipts(f)
    elif a.cmd == "pack":
        pack(a.src, a.out, a.pages_per_tar)
    else:
        unpack(a.repo, a.out)


if __name__ == "__main__":
    main()
