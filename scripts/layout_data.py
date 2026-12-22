"""Layout training data: rendered Khmer pages -> nary.layout pages, and packing for the Hub.

    # khmer-renderer pages (labels v2) -> grey JPEG pages + layout.jsonl
    python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_train --out data/layout/rendered/train
    python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_val --out data/layout/rendered/val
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
import sys
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nary.layout import LABELS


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
                labels[r["label"]] += 1
            if not regions:
                skipped["no regions"] += 1
                continue
            lines = [{"polygon": scale(ln["polygon"]), "text": ln.get("text", ""), "role": ln.get("role"),
                      **({"ignore": True} if ln.get("ignore") else {})} for ln in row.get("lines", [])]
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
    elif a.cmd == "pack":
        pack(a.src, a.out, a.pages_per_tar)
    else:
        unpack(a.repo, a.out)


if __name__ == "__main__":
    main()
