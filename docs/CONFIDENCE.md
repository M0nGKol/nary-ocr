# Line confidence (Phase 1, step 7)

Every line the reader returns carries a `confidence`: the chance that the whole line is read right
(same characters as the truth, spaces ignored, dot runs collapsed). The agent in Phase 5 uses it to
decide which lines to check again, so it has to mean what it says: of the lines at 0.9, about 9 in 10
should be right.

## How it is computed

`nary.infer.Reader.read_scored()` returns per line `{"text", "confidence", "scores", "reread"}`.
`scores` come from the CTC frames of the read that was kept:

| Score | Meaning |
|---|---|
| `mean` | mean top probability of the character (non-blank) frames |
| `min` | lowest top probability of a character frame |
| `path` | mean log top probability over all frames |
| `chars` | number of characters read |

`scripts/calibrate.py` fits a small logistic model on these and stores it in the model folder's
`nary.json` under `"calibration"`; `Reader` applies it. Without it, `confidence` is the raw `mean`,
which is not calibrated (it is far too sure).

```bash
python scripts/calibrate.py collect --model outputs/onnx/phase2_edudoc_small \
    --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --pages data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl
python scripts/calibrate.py fit --model outputs/onnx/phase2_edudoc_small --write
```

Lines come from the page reader (detected boxes, matched to true lines at IoU 0.5) on the dev pages
only. Test pages (KHOB, KhmerEduDoc tests) are refused. Pages are split into a fit half and a check
half by a hash of their key; the model with the lowest log loss on the check half is refitted on all
lines. Re-run both commands for every new reader: the calibration belongs to one model.

## Results (17 Dec 2026, reader `phase2_edudoc_small`)

4,736 lines: dev_rendered 3,379, newspaper_dev 1,143, khmerst_dev 214; 81.9% read right.
Check half (2,384 lines):

| Confidence | Log loss | ECE | AUROC | Lines at >= 0.9 | Of those, right |
|---|---|---|---|---|---|
| raw `mean` (uncalibrated) | 0.525 | 0.142 | 0.826 | 94% | 86.1% |
| `min` | 0.368 | 0.025 | 0.794 | 42% | 94.6% |
| `min` + `mean` | 0.349 | 0.020 | 0.818 | 44% | 95.1% |
| **`min` + `mean` + `chars`** (kept) | **0.336** | **0.020** | **0.834** | 42% | 95.5% |
| `min` + `mean` + `path` + `chars` | 0.338 | 0.020 | 0.832 | 43% | 95.2% |

Reliability (kept model, check half): 0.9–1.0 → 95.5% right (1,000 lines), 0.8–0.9 → 88.9%,
0.7–0.8 → 77.9%, 0.6–0.7 → 69.5%, below 0.5 → 16.3% right (7.7% of lines).

By set (all lines): dev_rendered ECE 0.031, newspaper_dev 0.062, khmerst_dev 0.128 (only 214 lines;
photos are the least reliable, treat their confidence as a rough guide).

## Results (21 Dec 2026, reader `phase2_d_small`, v0.3)

4,738 lines: dev_rendered 3,379, newspaper_dev 1,143, khmerst_dev 216; 82.9% read right.
Check half (2,386 lines):

| Confidence | Log loss | ECE | AUROC | Lines at >= 0.9 | Of those, right |
|---|---|---|---|---|---|
| raw `mean` (uncalibrated) | 0.502 | 0.136 | 0.838 | 94% | 86.9% |
| `min` | 0.342 | 0.027 | 0.822 | 48% | 95.1% |
| `min` + `mean` | 0.333 | 0.027 | 0.831 | 48% | 95.1% |
| **`min` + `mean` + `chars`** (kept) | **0.318** | 0.031 | **0.846** | 48% | 95.6% |
| `min` + `mean` + `path` + `chars` | 0.321 | 0.029 | 0.840 | 49% | 94.9% |

Against `phase2_edudoc_small`: lower log loss (0.318 vs 0.336) and higher AUROC (0.846 vs 0.834), so
the confidence separates right from wrong lines better; more lines reach 0.9 (48% vs 42%) at the same
accuracy (95.6% vs 95.5%). ECE on the check half is 0.031 (was 0.020), but every set is better
calibrated on its own: dev_rendered 0.029 (0.031), newspaper_dev 0.057 (0.062), khmerst_dev 0.109
(0.128; 216 lines, photos still the least reliable).

## What did not help

- **Re-reading unsure lines.** On newspaper_dev, lines under 0.9 (922 of 1,143) were read again with
  a 25% taller crop and at 1.5x width, keeping the new read only when its confidence was higher.
  Line CER: 3.24% as read, 3.25% with the taller crop, 3.30% at 1.5x width, 3.30% taking the most
  confident of the three. Kept: the existing rule only (dense lines are read again at 2x width).
- **Splitting long lines.** Error does not grow with width on the dev pages: line CER by crop width
  (48 px high) 0–256: 2.05%, 256–512: 1.32%, 512–768: 2.78%, 768–1024: 1.55%, 1024–1280: 1.30%; and
  dense lines (>= 0.6 characters per CTC frame) are read better (1.67%) than sparse ones. No splitting
  for now; check again on real scans when line-level truth exists for them.

## Inside a line (v0.3.0b3)

`read_scored()` also returns `clusters`: `[[cluster, confidence], ...]`, one entry per Khmer cluster or other
character, joined = the line's text. The confidence is the top probability of the cluster's best CTC frame (the
lowest one when a cluster was spelled out in several units). It needs no calibration. 81,000 clusters of the
dev pages (dev_rendered, newspaper_dev, khmerst_dev), aligned to the truth, check half (40,701 clusters, 97.6%
right): ECE 0.0007, AUROC 0.980. By set: dev_rendered ECE 0.001, newspaper_dev 0.003, khmerst_dev 0.020.

| Marked when under | Clusters marked | Of those, wrong | Wrong ones found |
|---|---|---|---|
| 0.5 | 1.4% | 64% | 37% |
| **0.7 (`nary.infer.UNSURE`)** | 2.7% | 54% | 60% |
| 0.9 | 5.4% | 38% | 84% |

`PageReader` keeps only the marked spans, as `unsure` on each line: `[[start, end, confidence], ...]`, character
offsets into `text`. Limit: a character the reader left out cannot be marked; the line's own `confidence` is
the hint for that.
