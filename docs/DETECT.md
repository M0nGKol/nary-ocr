# Detector data (Phase 1, step 3)

Training pages for the text-line detector. The detector itself (step 4) lives in `src/nary/detect/`
and is scored with the page harness (`docs/PAGES.md`) against the oracle rows there.

## Sources

Every source is a folder with `labels.jsonl` and its images (format in `src/nary/detect/data.py`).

| Source | Folder | Pages (train / val) | Lines | License | Notes |
|---|---|---|---|---|---|
| Rendered | `../khmer-renderer/data/pages/train_v1` | 19,784 / 216 | 740,199 | own | 6 layouts × 4 styles (clean, messenger, scan, photo), polygons follow perspective. Private HF: `Nary-ocr/nary-pages-train` as 14 Parquet shards; `prepare_detect.py unpack` turns them back into this folder. |
| Darayut v1 + v2 | `data/detect/darayut` | 5,952 / 591 | 150,037 | MIT | Synthetic official documents, axis-aligned boxes, made here from the Hub. |

```bash
python scripts/prepare_detect.py darayut          # about 1.4 GB, under a minute on a fast line
python scripts/prepare_detect.py stats ../khmer-renderer/data/pages/train_v1 data/detect/darayut
python scripts/prepare_detect.py check ../khmer-renderer/data/pages/train_v1 data/detect/darayut --n 12
```

Splits: Darayut keeps its own train/val. Rendered pages have no split field; 1% of them go to val
by a stable hash of the page key (`nary.detect.data.stable_val`). This val is for watching
training only. Decisions use the page dev set (`dev_rendered`, a different seed) and, at release,
KHOB.

## Box rule

A line polygon covers the whole line, top vowels and signs to subscripts, with about 5% of the box
height between ink and edge above and below. Measured on clean pages (gap / box height, median):

| Source | Above | Below |
|---|---|---|
| Rendered (clean) | 0.047 | 0.045 |
| Darayut v1 (as published) | 0.095 | 0.091 |
| Darayut v2 (as published) | 0.088 | 0.087 |

`prepare_detect.py` moves each Darayut box in by 4.5% of its height at top and bottom (`SHRINK`),
which brings it to the rendered margin. The line reader adds its own 10% padding when it crops,
as in training, so the detector should predict this tight box.

## Left out, and why

- **jonny122 newspaper pages** (CC BY 4.0, 9,344 pages, about 36 GB): many pages box each word,
  not each line, and the boxes stay axis-aligned on tilted pages. Usable later only after merging
  words into lines and keeping flat pages.
- **KhmerST photos** (MIT): only some text in each photo is labelled (one shop sign, not the one
  next to it, no Latin). Unlabelled text would be taught as background.
- **KHOB**: test set, never used for training.

## Known gap

There are no real photographed or scanned pages in training: every page is rendered, with scan
and photo effects added. KHOB Level 2 (real phone photos) will show how much that costs.

# Detector (Phase 1, step 4)

| File | What it does |
|---|---|
| `src/nary/detect/model.py` | `LineDetector`: small DBNet for grey pages. Backbone of inverted residual blocks (3×7 depthwise kernels from stride 8, so words join into lines), FPN, probability and threshold heads at full resolution. small: 1.2M parameters; tiny: 0.4M. |
| `src/nary/detect/geometry.py` | Shrink rule (training) and grow rule (inference), exact inverses for rectangles: the core is the box moved in by 0.3 × line height on every side. |
| `src/nary/detect/targets.py` | Probability, threshold and mask maps for one crop. Lines under 4 px tall are ignored. |
| `src/nary/detect/dataset.py` | Page folders → augmented 640 px crops (scale, aspect, rotation ±4°, light perspective, photometric) and validation pages (long side 1024). |
| `src/nary/detect/postprocess.py` | Probability map → line polygons; first reading order (recursive XY-cut). |
| `src/nary/detect/train.py` | Lightning + Hydra training (`configs/detect.yaml`); validation P/R/F1 at IoU 0.5. |
| `src/nary/detect/infer.py` | `Detector` (ONNX or checkpoint), `export`, `bench`. |
| `notebooks/colab_detect.ipynb` | Colab run: data, training, export, upload to `Nary-ocr/nary-ocr-ckpt/detect_small/`. |

```bash
# smoke test on the Mac (a few minutes)
python -m nary.detect.train trainer=mac data.max_pages=50 data.workers=4 schedule.max_steps=300 eval.every_n_steps=100
# after the Colab run: get the ONNX detector, then score whole pages (detector + line reader + order)
hf download Nary-ocr/nary-ocr-ckpt --include "detect_small/onnx/*" --local-dir outputs/onnx_hub
python scripts/predict_pages.py --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --model outputs/onnx/phase2_aug_small --pages data/pages/dev_rendered.jsonl --by layout style
```

Inference adds two steps after training (see docs/PAGES.md for their effect): every box loses 2 map
pixels on each side (`edge`, the soft edge of the probability map), and pages with small print get a
second, larger pass. The ONNX path (`Detector` with a `.onnx`) needs no torch.

Speed (CPU, 2 threads, A4 page at long side 1024, ONNX fp32): about 110 ms for the detector here;
the line reader takes about 1.4 s for the same page, so detection is not the bottleneck.

The plumbing was checked end to end with a 60-step CPU model (F1 0.77 on 4 validation pages): the
page run works, the numbers mean nothing yet. The oracle rows in `docs/PAGES.md` are the target.
