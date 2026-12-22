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
  next to it, no Latin). Unlabelled text would be taught as background. Used since the photo
  fine-tune below, as a partial source.
- **KHOB**: test set, never used for training.

## Photo fine-tune (detect_photo, Dec 2026)

The first detector never saw a photo: on khmerst_dev it found 62.6% of the labelled lines and cut
lines short on signs. `detect_photo` starts from `detect_small/best.ckpt` and trains 16,000 steps
(lr 5e-4) on rendered pages 40%, Darayut 15%, KhmerST train photos 25% and wild_khmer train
photos 20% (`notebooks/colab_detect.ipynb`, `STEP = 'photos'`; data from
`scripts/prepare_detect.py khmerst` / `wild_khmer`, long side at most 1600 px).

Both photo sets box only some of the text, so their rows are `partial`: the loss looks only
within 0.35 line heights of a boxed line (`nary.detect.targets.NEAR`), and boxes whose text is
`###` or empty are `ignore`. Validation does not count unmatched boxes on partial photos as false
positives. KhmerST's dev and test photos and wild_khmer's test photos are never written.
Judge it on khmerst_dev recall and line CER (and that dev_rendered and newspaper_dev do not get
worse), with `scripts/predict_pages.py`.

Result (18 Dec 2026, run `detect_photo`, v0.2.2 page code): khmerst_dev recall 63.16% -> 76.61%,
line CER 7.74% -> 7.94% over more lines, page CER (unordered) 32.65% -> 24.55%; dev_rendered page
CER 1.47% -> 1.44%; newspaper_dev F1 95.17% -> 96.06% but page CER 6.92% -> 7.14%. Run at 1280 px for photos (line CER
7.96% -> 7.15%).

**Not shipped.** Locked KHOB Level 2 (800 phone photos, scored once, 1280 px): recall 78.51% vs
79.05% for detect_small, line CER 4.64% vs 5.67%, page CER unordered 19.62% vs 16.96% (fewer label
characters inside matched boxes: about 84% vs 88%). It boxes more but longer regions, and on KHOB
those join or cut differently from the labels. Lessons for the next photo run:
- one photo dev set (155 KhmerST signs) was not enough; add wild_khmer validation photos (450) as a
  second photo dev set and require both to improve;
- vertical text (0 of 6 found on khmerst_dev): add 90-degree rotated crops;
- self-label unlabelled text in the partial photos, so whole-row boxes are not the only lesson;
- keep more document weight so boxes stay line-shaped.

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


## Photo detector v2 (`STEP = 'photos2'`, planned 18 Dec 2026)

Why: `detect_photo` won on khmerst_dev but missed the KHOB Level 2 bar (see above). Changes:
- **Second photo dev set:** `wild_khmer_dev` (450 photos in splits/wild_khmer_val.txt, built by
  `scripts/prepare_pages.py --wild-khmer`). `prepare_detect.py wild_khmer` now leaves them out of
  training. `detect_photo` had trained on them, so v2 starts again from `detect_small`.
- **Vertical text:** `data.rot90` turns partly labelled photo samples 90 degrees either way (0.15).
- **More documents in the mix:** rendered 0.50, darayut 0.15, khmerst 0.20, wild_khmer 0.15.
- **Self-labels (run 2b only):** `scripts/pseudo_detect.py` adds the document detector's boxes with
  score >= 0.8 that lie away from every label. Checked by eye on 30 wild_khmer photos: `detect_photo`
  almost never boxes unlabelled English next to Khmer (the partial-label loss treats the area just
  around a label as background, and these datasets label only Khmer); `detect_small` does, with some
  false boxes (pictures, railings) at lower scores.
- Two runs, same settings except the self-labels: `detect_photo2a` (without) and `detect_photo2b` (with).

Decide on dev sets only: wild_khmer_dev and khmerst_dev must both get better than `detect_small`
(scene pages at 1280 px), and dev_rendered and newspaper_dev must not get worse. Only then score
KHOB Level 2 once and release.
