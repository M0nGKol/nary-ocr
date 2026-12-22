# Layout detector (v0.3)

The line detector finds text lines. The layout detector finds the **regions** a page is made of
(title, heading, paragraph, list item, table, formula, header, footer, form key and value, caption,
footnote, picture, figure, stamp, signature, ornament), so Nary can put lines in reading order,
build tables and forms, and write JSON v2 / Markdown.

| | |
|---|---|
| Code | `src/nary/layoutdet/` (model, targets, dataset, train, metrics, infer) |
| Config | `configs/layout.yaml` |
| Data | `scripts/prepare_layout.py` (DocLayNet), `scripts/layout_data.py` (rendered pages, Hub tars) |
| Colab | `notebooks/colab_layout.ipynb` |
| Tests | `tests/test_layoutdet.py` |

## Model

CenterNet-style, anchor free, one pass, CPU sized:
- the line detector's backbone and FPN (`nary.detect.model`), plus a context block of dilated depthwise
  convolutions (dilations 2, 4, 8) at stride 32, so a cell sees most of an A4 page;
- three heads at stride 4: `heat` (one map per label, the region centre), `size` (log width and height)
  and `offset` (centre inside the cell);
- `small` has 2.5M parameters (`tiny` 0.4M). ONNX output: `layout.onnx` + `layout.json`.

Training targets are TTFNet elliptical Gaussians (`ALPHA` 0.54) on the label's heat map. Loss: focal
loss on heat, L1 on log size (weight 0.1) and offset (1.0) at centre cells only. Decoding: 3 x 3 peaks
above `post.thresh`, then class-agnostic NMS (`post.nms_iou` 0.7), because one area of a page is one
region. Score: AP@0.5 per label and their mean (mAP), plus precision and recall at `post.thresh`.

## Data

| Source | Pages | Labels | Licence |
|---|---|---|---|
| DocLayNet v1.2 (IBM) | 23,032 train (every 3rd), 1,000 val | 11 classes -> `nary.layout.DOCLAYNET` | CDLA-Permissive-1.0 |
| khmer-renderer pages (labels v2) | 6,000 train, 300 val | regions + items (stamp, signature, ornament) | Nary's own (generator code private) |
| Real Khmer pages, hand labelled | 60 dev, 40 **locked test** | all 17 | ours |

The rendered pages come from the renderer, which only releases the dataset, never the code. The
40 real test pages are a locked test set like KHOB: scored only at release.

## Steps

On the Mac, after Retrain D and the photos2 rerun:

```bash
# 1. Render (khmer-renderer, its own venv)
cd ~/Downloads/khmer-renderer && source .venv/bin/activate
export DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix)/lib
L=official=25,school=15,receipt=10,form=10,columns=15,table=10,worksheet=15
python render_pages.py --total 6000 --seed 31 --out data/pages/layout_train --layouts $L --workers 6
python render_pages.py --total 300 --seed 32 --out data/pages/layout_val --layouts $L --workers 6

# 2. Convert (nary-ocr venv): grey JPEG at long side 1024 + layout.jsonl; check a few previews by eye
cd ~/Downloads/nary-ocr && source .venv/bin/activate
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_train --out data/layout/rendered/train --preview 12
python scripts/layout_data.py rendered --src ../khmer-renderer/data/pages/layout_val --out data/layout/rendered/val

# 3. Pack only the rendered pages and upload (private). DocLayNet is converted on Colab.
python scripts/layout_data.py pack --src data/layout/rendered --out data/layout_tars
hf upload Nary-ocr/nary-layout data/layout_tars . --repo-type dataset --private
```

The tars are named `train-000.tar`, `val-000.tar` and unpack to `data/layout/{train,val}/`; the
notebook unpacks them into `/content/data/layout/rendered/`.

4. Colab: `notebooks/colab_layout.ipynb`, `STEP = 'both'`, L4, run all (about 4.5 hours).
5. Read `Nary-ocr/nary-ocr-ckpt/layout_small/dev/scores.json`, then on the Mac:

```bash
hf download Nary-ocr/nary-ocr-ckpt --include "layout_small/onnx/*" --local-dir outputs/hub
python -m nary.layoutdet.infer draw outputs/hub/layout_small/onnx/layout.onnx data/space_failures/*.png --out outputs/layout_draw
python -m nary.layoutdet.infer score outputs/hub/layout_small/onnx/layout.onnx --pages data/layout/real_dev/layout.jsonl
```

## What "good enough" means for v0.3

On the 60 real dev pages: mAP@0.5 of at least 60% over the labels that appear 10 times or more, and
paragraph, heading, table and header/footer AP each 70% or more. Stamps, signatures and pictures
matter less for reading order; they are reported but are not a gate. On rendered val the numbers will
be much higher; that is expected and is not the gate.

## Smoke test (CPU)

```bash
python -m nary.layoutdet.train trainer=cpu data.max_pages=8 data.batch_size=4 data.workers=0 \
  data.long_side=[512,640] data.val_long_side=640 schedule.max_steps=30 eval.every_n_steps=30
```

Checked on 21 Dec 2026: 8 rendered pages, 400 steps at long side 512, EMA 0.5, scored on the same
pages: mAP@0.5 100%, recall 98%. The pipeline learns; real numbers come from Colab.
