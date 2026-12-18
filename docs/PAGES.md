# Page evaluation (Phase 1)

How a whole page is scored, and the numbers to beat. The line reader's own scores stay in
`docs/RETRAIN.md`; this file is about pages: finding the lines, reading them and putting them in order.

## Files

| File | What it does |
|---|---|
| `src/nary/pages.py` | Scores predicted pages against ground truth (`python -m nary.pages`). |
| `scripts/prepare_pages.py` | Builds page files in `data/pages/` from rendered pages and from KHOB. |
| `scripts/predict_pages.py` | Reads pages and scores them. `--oracle` uses the ground-truth line boxes (best case for the reader). |
| `tests/test_pages.py` | Matching, scoring, leaders, prepare and crop tests. |

## Page sets

| Set | File | Pages | Lines | Use |
|---|---|---|---|---|
| dev_rendered | `data/pages/dev_rendered.jsonl` | 100 | 3,382 | Day-to-day dev set (khmer-renderer `dev_v1`, seed 2026). |
| khob_l1 | `data/pages/khob_l1.jsonl` | 58 | 1,803 | Test only, at release. Full pages, reading order (2 messenger pages excluded: the photo shows a different page). |
| khob_l2 | `data/pages/khob_l2.jsonl` | 800 | 2,215 | Test only, at release. Photos, partly annotated. |
| newspaper_dev | `data/pages/newspaper_dev.jsonl` | 41 | see below | Dev. jonny122 newspaper layouts (another renderer: many fonts, tilt, bending, photo backgrounds), the 0.5% kept out of training. One-column pages are in reading order; two-column pages are not (labelled row by row across columns), so only order-free scores there. |
| khmerst_dev | `data/pages/khmerst_dev.jsonl` | 155 | see below | Dev. KhmerST validation photos (shop signs, streets), partly labelled, no reading order: detection recall and line CER are the numbers to watch. |

```bash
# rendered dev pages (folder from khmer-renderer: render_pages.py --total 100 --seed 2026)
python scripts/prepare_pages.py --rendered ../khmer-renderer/data/pages/dev_v1
# KHOB (builds the files only; nothing is scored)
python scripts/prepare_pages.py --khob ../khob-dataset
```

```bash
# newspaper and KhmerST dev pages: reads about 4 GB (newspaper) and downloads about 17 GB (KhmerST,
# one 500 MB file at a time, each deleted after use); images land in data/pages_src/<set>/images
python scripts/prepare_pages.py --newspaper --khmerst
python scripts/predict_pages.py --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --model outputs/onnx/<reader> --pages data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl \
    --by set columns effect word_boxes
```

Newspaper pages box either lines or words. On word-boxed pages (`word_boxes`), words on one row are
joined into a line: a rotated box around them, and the text taken from the article with its own
spaces. Those word boxes were drawn axis-aligned and drift off the text on tilted or bent pages
(`approx_boxes`), so detection and order-free scores on such pages are rough; the in-order page CER
does not depend on the boxes.

Image paths in page files are relative to this repo (`../khob-dataset/...`), so keep the datasets next to `nary-ocr`.

KHOB is the locked test set. `predict_pages.py` refuses any `khob_*` file unless `--release` is given.
Run it once per release, never to choose between models.

## Scoring

A predicted line matches a ground-truth line when their polygons overlap with IoU ≥ 0.5 (greedy, each
line once). Metrics are summed over pages, then divided.

| Metric | Meaning |
|---|---|
| precision / recall / F1 | Line detection at IoU 0.5 |
| line CER | Errors on matched lines only (the reader alone) |
| page CER, unordered | Reading errors + missed lines + extra lines, order ignored |
| page CER, ordered | Page text in reading order vs ground truth, lines joined by a newline. The headline number. |
| order agreement | Share of matched line pairs in the right order (1.0 = same order) |
| s/page | Wall time per page on the machine that ran it |

Flags on a page or line:
- `ignore` (line): no text is visible there (KHOB blank crops). Not a miss, and a prediction on it is not extra.
- `partial` (page): not every line is annotated (KHOB L2). Extra predictions are not counted against the model.
- `ordered` (page): false when the label order is not a reading order (photos). No ordered CER then.

### Dot leaders

Forms and worksheets have fill-in lines such as `ចម្លើយ៖ ..........`. A run of 60 dots is 60 characters,
so one such line can outweigh a whole paragraph, and the reader often drops long dot runs. Every
summary is written twice:

- `leaders: keep`: the labels exactly as written.
- `leaders: collapse`: a run of 4 or more `.`, `_`, `…`, `·` or `‥` counts as one `…` on both sides.

Quote `collapse` as the headline (it is about the text people care about) and keep `keep` beside it so
dot handling does not get worse unnoticed. Rescore an existing run with `--rescore`.

## Commands

```bash
# best case: ground-truth boxes, exact crops
python scripts/predict_pages.py --oracle --model outputs/onnx/phase2_aug_small \
    --pages data/pages/dev_rendered.jsonl --by layout style
# best case with detector-like crop noise (same jitter as training box_jitter)
python scripts/predict_pages.py --oracle --jitter 0 --model outputs/onnx/phase2_aug_small \
    --pages data/pages/dev_rendered.jsonl --by layout style
# score any prediction file
python -m nary.pages --gt data/pages/dev_rendered.jsonl --pred outputs/pages/<run>/dev_rendered.jsonl \
    --by layout style --leaders collapse
```

Outputs go to `outputs/pages/<run>/`: `<set>.jsonl` (predictions), `<set>.summary.keep.json`,
`<set>.summary.collapse.json` and `<set>.summary.md`.

## Results

Reader `phase2_aug_small`, ONNX int8, 2 CPU threads, dev_rendered (100 pages, 3,382 lines).
Oracle runs use ground-truth boxes, so detection and order are perfect by construction.

| Run | Page CER (collapse) | Page CER (keep) | s/page |
|---|---|---|---|
| oracle | 1.08% | 3.01% | 1.39 |
| oracle, jittered crops | 1.06% | 2.98% | 1.47 |

By layout, ordered page CER with leaders collapsed (oracle / jittered):

| Layout | Pages | Lines | Oracle | Jittered |
|---|---|---|---|---|
| columns | 15 | 1,223 | 0.53% | 0.60% |
| form | 14 | 202 | 0.27% | 0.27% |
| official | 24 | 548 | 0.27% | 0.40% |
| receipt | 14 | 254 | 0.42% | 0.34% |
| school | 20 | 375 | 4.81% | 4.34% |
| table | 13 | 780 | 0.99% | 0.95% |

By style (collapse, oracle): clean 0.95%, messenger 1.13%, photo 1.17%, scan 1.08%.

What this says:
- Box noise costs almost nothing now: the `box_jitter` training in Run A carried over to pages.
- The school layout is the weak spot, and almost all of it is one line type: the header
  `ឈ្មោះសិស្ស៖ ........ ថ្នាក់ទី៖ ១១ក`. Its CER is 19% even with dots collapsed, because the reader
  does not just miss the dots, it loses the words around them (read as `ឈ្មោះ..` or `.ទី`). School
  body lines are 2.7%, titles 0%. So long dot runs break the reader; fix it in training (dot-leader
  lines in the line renderer), not in the metric.
- These are rendered pages. Real pages (KHOB, at release) will be harder; this is the ceiling for the
  reader, not a forecast.

The next row in this table is the first real page reader (detector boxes + reading order), compared
against the oracle row above.

### Page reader (16 Dec 2026)

Detector `detect_small` + reader `phase2_aug_small`, ONNX, dev_rendered, dots collapsed:

| Run | Detection F1 | Line CER | Page CER, order ignored | Page CER, in order |
|---|---|---|---|---|
| oracle (true boxes, true order) | 100% | 1.08% | 1.08% | 1.08% |
| first page reader (XY-cut order) | 97.07% | 1.14% | 1.42% | 12.93% |
| + box edge trim + new reading order | 99.91% | 1.17% | 1.18% | 2.97% |
| + header blocks (17 Dec, reader `phase2_edudoc_small`) | 99.91% | 0.60% | 0.60% | 1.49% |

- **Header blocks** (`order.py` rules 3 and 4): an official letter's date block is read after the
  ministry block, and an exam's name line after the duration and score. School 7.28% -> 0.80%,
  official 3.09% -> 0.72% in order.
- **Box edge trim** (`postprocess.boxes(edge=2.0)`): detected boxes were about 4 map pixels too wide
  and too tall whatever their size; one-character table cells then missed the IoU 0.5 match. Table
  recall 88.1% -> 99.7%.
- **Reading order** (`nary.detect.order`): tables, receipts and label/value forms are read row by
  row, text columns column by column; gutters that lean in photos are found; a byline across both
  columns is cut off first. By layout (in order): columns 14.1% -> 1.6%, table 56.8% -> 5.7%,
  receipt 13.8% -> 0.4%, form 10.4% -> 0.3%, official 0.4% -> 3.1%, school 8.2% -> 7.5%.
  Remaining: the motto line centred above the left header block, exam headers, photographed tables.
- **Second detector pass** (`Detector`, small print): never triggers on rendered pages; see
  docs/EDUDOC.md for real pages.


## Speed (17 Dec 2026)

`scripts/bench_pages.py`: seconds per page, warm sessions, first 30 pages of each dev set, measured
in the cloud workspace (2 x86 cores; the MacBook is faster: about 0.7-1.2 s per page in the runs
above). Reader `phase2_edudoc_small` int8, float detector, re-read threshold 0.6 (now 0.75):

| Pages | Size | Lines | 1 thread p50 (p95) | 2 threads p50 (p95) | Time in detect / order / read |
|---|---|---|---|---|---|
| dev_rendered | 1180 x 1641 | 39 | 2.23 s (7.34) | 1.39 s (4.73) | 8% / 3% / 89% |
| newspaper_dev | 800 x 1085 | 30 | 5.08 s (9.26) | 3.54 s (6.50) | 4% / 1% / 94% |
| khmerst_dev photos | 3468 x 4624 | 19 | 1.90 s (3.31) | 1.12 s (1.92) | 65% / 1% / 34% |

- Reading takes most of the time on documents. The 2x re-read of dense lines was the big cost: at
  the old threshold (0.6) it read a third of newspaper lines twice and kept the second read for 1.5%
  of them. Threshold 0.75: newspaper line CER 3.22% (0.6: 3.24%, no re-read: 3.23%) and reading time
  86 s instead of 155 s for the 41 pages. Default is now 0.75 (`nary.infer.Reader(dense=0.75)`).
- Photos spend most of their time in the detector because of the second pass at 2048 px.
- **int8 detector: not used.** Static quantisation (`scripts/quantize_detector.py`, QDQ, per-channel,
  calibrated on 70 dev pages) gave a 1.5 MB model but was slower on this CPU (264 vs 242 ms per
  rendered page, 1 thread) and lost accuracy: newspaper F1 94.35% -> 93.43%, photo recall 62.6% ->
  61.1% (rendered pages 99.91% -> 99.97%). The float detector (4.7 MB, about 0.25 s per A4 page on one
  thread) stays. Re-check int8 on the MacBook's ARM CPU before v0.3 if speed matters there.

## v0.2.1 page fixes (17 Dec 2026)

Same models as v0.2.0 (reader `phase2_edudoc_small`, detector `detect_small`); only the pipeline
around them changed, all in `nary.page.read_lines`, which `PageReader` and `scripts/predict_pages.py`
now share. Dev sets only (dots collapsed; int8 reader, 2 threads).

- **Junk lines:** a line is dropped when it reads as nothing, or when it is unsure (< 0.05), at most
  3 characters and has no Khmer letter or digit (an ornament read as "tb"). A first rule without
  the letter/digit test also dropped real short lines ("1", "៣", "ជា", table numbering) and was
  rejected.
- **List markers:** a small square box (①, a bullet) is joined to the line right of it on the same
  row (gap <= 0.5 x its height, line 0.6-1.6 x as tall), so it no longer clips the first letter.
  A looser first rule (gap 0.8, any height) chained newspaper word boxes across rows and was rejected.
- **Re-read threshold per modality:** 0.75 for documents, 0.6 for scene and handwriting
  (`nary.infer.DENSE`).
- **Red stamps:** `red="auto"` removes red ink that forms stamp-like shapes (about square, at least
  6% of the page's short side, after joining nearby ink) and keeps red text lines; `red="drop"`
  removes all red ink. Default: auto for documents, keep for photos and handwriting
  (`nary.page.RED_DEFAULT`). Tested on 50 dev_rendered pages with a synthetic red stamp over text
  (`dev_stamped`, made for this test and not kept).

| Dev set | v0.2.0 | v0.2.1 |
|---|---|---|
| dev_rendered: detection P / R / F1 | 99.91 / 99.91 / 99.91% | 99.97 / 99.70 / 99.84% |
| dev_rendered: page CER in order | 1.45% | 1.46% (red auto 1.47%) |
| newspaper_dev: detection P / R / F1 | 92.70 / 96.05 / 94.35% | 94.15 / 96.05 / 95.09% |
| newspaper_dev: page CER in order | 6.94% | 6.91% (red auto 6.93%) |
| khmerst_dev: recall / line CER | 62.57% / 8.42% | 62.57% / 8.37% |

The dev_rendered recall dip is only empty reads being dropped (boxes over table cells that the
reader read as nothing); no line text changed on any dev_rendered page.

| Red ink option | dev_stamped page CER | dev_rendered page CER | newspaper_dev page CER | khmerst_dev recall / line CER |
|---|---|---|---|---|
| keep | 3.86% | 1.46% | 6.91% | 62.57% / 8.37% |
| drop (all red) | 1.48% | 1.47% | 6.94% | 59.65% / 10.80% |
| auto (stamp shapes) | 1.48% | 1.47% | 6.93% | 61.70% / 8.36% |

On a real stamped Ministry of Interior letter, auto brought back most of the printed line under
the stamp ("...នីភ្នំពេញ, ថ្ងៃទី ១១"; keep read only "ថ្ងៃទី ១១").


## v0.2.2 page fixes (17-18 Dec 2026)

Same reader; dev sets only (dots collapsed, int8 reader, 2 threads in the cloud workspace,
so seconds are slower than on the Mac).

- **Detector pass merge** (`nary.detect.infer.merge_passes`): when the 2048 px second pass splits a
  first-pass line into pieces, the whole first-pass line is kept. A first try (drop second-pass boxes
  covered by the union of first-pass boxes) cost photos 3 points of recall and was replaced.
- **Vertical text:** `Reader.read_scored(..., rotate=R)` also reads a crop more than R times as tall
  as wide turned 90 degrees both ways; a turned read must beat the upright one by 0.1 confidence
  (`ROTATE_GAIN`). Pages use R = 2.5 (`PAGE_ROTATE`), `--lines` and the Space 1.2. No dev-set
  change and no measurable time cost (no dev line is that tall).
- **Edge specks:** a box that runs more than 0.2 line heights off the image and reads as dots or
  dashes only is dropped (`is_junk(at_edge=True)`); newspaper precision 94.15% -> 94.31%.
- **Photo detector** (`detect_photo`, docs/DETECT.md): used for scene and auto pages only. Scored on
  the Mac with the v0.2.2 code (dots collapsed):

  | Dev set | detect_small | detect_photo |
  |---|---|---|
  | khmerst_dev: recall / line CER / page CER unordered | 63.16% / 7.74% / 32.65% | **76.61%** / 7.94% / **24.55%** |
  | dev_rendered: F1 / page CER in order | 99.84% / 1.47% | 99.85% / 1.44% |
  | newspaper_dev: F1 / line CER / page CER in order | 95.17% / 5.35% / 6.92% | 96.06% / 5.74% / 7.14% |

  With `--modality auto` as well, khmerst_dev: recall 76.61%, line CER 7.62%, page CER unordered
  24.29% (cloud workspace run).

  Detector input size for photos (khmerst_dev, scene): 1024 px recall 76.61% / line CER 7.96%;
  **1280 px 76.90% / 7.15%** (1.6x the detector time); 1600 px 75.15% / 9.02%. Photos use 1280
  (`nary.page.PHOTO_LONG_SIDE`); documents stay at 1024.

  The khmerst line CER is over more lines (the newly found ones are harder). On newspapers, lines
  found by both detectors read 5.35% vs 5.47%: the photo boxes are about 2% taller and sit a little
  higher, and more lines are found; the ordered page CER is 0.22 points worse. Rule: no dev source
  may get worse, so `print` pages keep detect_small and only `scene`/`auto` use detect_photo
  (`nary.page.PHOTO_MODALITIES`).
  **Locked test (KHOB Level 2, scored once with --release, 18 Dec 2026, 1280 px):** recall 78.51%
  (v0.2.0 document detector 79.05%), line CER 4.64% (5.67%), page CER unordered 19.62% (16.96%),
  i.e. about 84% of label characters in matched lines vs 88%. It missed the release bar (recall
  >= 79.05%), so v0.2.2 ships without it (`PHOTO_FROM_HUB = False`). khmerst_dev did not predict
  KHOB L2: the next photo detector is also judged on wild_khmer validation photos.
- **auto text type:** read as print and as scene, keep the more confident line. Red ink is kept in
  auto (stamp removal cost photo recall: 63.16% -> 62.28% with it on).

| Dev set | v0.2.1 | v0.2.2 | v0.2.2, `--modality auto` |
|---|---|---|---|
| dev_rendered: detection F1 / page CER in order | 99.84% / 1.46% | 99.84% / 1.47% | - |
| newspaper_dev: detection F1 / page CER in order | 95.09% / 6.91% | 95.17% / 6.92% | 95.13% / 6.91% (2.4x slower) |
| khmerst_dev: recall / line CER | 62.57% / 8.37% | 63.16% / 7.74% | 63.16% / **7.15%** |

