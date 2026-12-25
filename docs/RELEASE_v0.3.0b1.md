# Releasing v0.3.0b1 (layout preview, beta)

What ships: the layout detector `layout_small` (`Nary-ocr/nary-ocr-ckpt:layout_small/onnx`) as
`layout/` in `Nary-ocr/nary-ocr-small`, the `nary.structure` page structure, `layout=True` /
`--layout`, and the Space's "Layout (preview)" checkbox. The reader and line detector are v0.2.3's
and are not uploaded again.

No locked test is scored for this beta:
- The text path is unchanged: same reader, same line detector, and `read()` without layout gives the
  same lines as v0.2.3 (`tests/test_structure.py::test_page_without_regions_is_unchanged`, and the
  KOI receipt gives the same text with and without layout). The v0.2.3 locked results stay on the
  model card.
- The layout detector has no locked test yet: the 40 real locked pages come from the 100 hand-labelled
  pages and are scored once for v0.3.0. The model card says the layout is not yet scored on real pages.

## 1. Check and commit

```bash
cd ~/Downloads/nary-ocr && source .venv/bin/activate
ls outputs/hub/layout_small/onnx                 # layout.onnx and layout.json (downloaded on 25 Dec)
pytest -q                                        # all tests, including tests/test_structure.py
nary data/space_failures/koi_receipt.jpg --layout --format md \
  --model outputs/onnx/phase2_d_small --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
  | head -40                                     # the receipt with fields and tables, as in docs/LAYOUT.md
git add -A && git commit -m "v0.3.0b1: layout preview (nary.structure, --layout, Space checkbox)" && git push
```

## 2. Release

```bash
LAYOUT=outputs/hub/layout_small/onnx bash scripts/release.sh 0.3.0b1
```

This checks the version, changelog, Space pin and tokens, runs the tests, tags `v0.3.0b1`, snapshots
the code to the public repo (no dev history), makes the GitHub release, uploads `layout/layout.onnx`
and `layout/layout.json` to `Nary-ocr/nary-ocr-small`, updates the Space and the model card, and tags
the Hub repo `v0.3.0b1`.

## 3. Check the Space

https://huggingface.co/spaces/Mongkolek10/nary-ocr after it rebuilds (2-5 min):
1. Read an example page without "Layout (preview)": the same result as v0.2.3.
2. Tick "Layout (preview)" and read the same page: coloured region boxes, a "Regions" column in the
   summary, headings and tables in the Markdown tab, `regions` in the JSON.
3. A photo (the KOI receipt): fields as `**Key:** value`, the item table and the totals as tables.

## What to collect while testing

Save pages where the layout goes wrong (with what went wrong) in `data/space_failures/`. They are dev
material for the photo-augmented retrain, never test pages. Do not use the junior's labelled pages for
this: 40 of them become the locked test.
