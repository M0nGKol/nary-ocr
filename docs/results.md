# Results

All numbers on KHOB come from `python -m nary.evaluate` with `text_clean` labels, unless a
row says otherwise. "KHOB CER" is the official KHOB formula; "Std CER" is total edits /
total label characters after normalization.

## Baselines (scored here, same crops and same scorer)

| Model | Params | KHOB CER | Std CER | PDF | Messenger | Scanner | Scanner app | Day | Night |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tesseract 5 (khm+eng) |  | 40.83% | 38.33% | 23.37% | 23.93% | 39.61% | 50.17% | 41.33% | 52.63% |
| Chakkhu | 18.6M | 5.76% | 3.66% | 2.74% | 2.91% | 3.14% | 3.62% | 4.73% | 12.70% |
| Tesseract 5 (khm+eng), `text` labels |  | 42.92% | 41.91% | 28.72% | 29.45% | 43.94% | 53.72% | 41.33% | 52.63% |
| Chakkhu, `text` labels | 18.6M | 8.92% | 9.27% | 9.66% | 10.16% | 10.21% | 10.63% | 4.73% | 12.70% |

Task columns are KHOB CER per task, over all 4,018 crops. Level 1 tasks 2-4 are cropped with
boxes aligned to each picture, and two Messenger pages that show a different letter are left
out (see `scripts/prepare_khob.py`). Std CER uses `nary.text.normalize()`, which puts every
Khmer cluster into one order (after SIL's khnormal).
Predictions: `python scripts/run_baselines.py`, then `python -m nary.evaluate` on
`outputs/baselines/<model>.tsv`.

- Tesseract 5.5.5, `lang=khm+eng`, `--psm 7`, the Homebrew `tesseract-lang` traineddata.
- Chakkhu: `INGMUYLEANG/chakkhu-ocr` at revision `e3c8ff8`, CPU, the default `read()` (beam 4, CTC
  weight 0.5, **no** word checker).

Chakkhu against its model card. The card does not say which CER formula it uses; its numbers
are closest to our Std CER (the per-line KHOB formula gives 5.76% overall, as it weighs short
lines more), so that is compared here:

| | All | PDF | Messenger | Scanner | Scanner app | Day | Night |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chakkhu card (reader only, its own scoring) | 3.89% | 2.01% | 2.47% | 2.28% | 3.08% | 4.62% | 10.11% |
| Chakkhu, scored here (Std CER, `text_clean`) | 3.66% | 1.62% | 1.96% | 2.17% | 2.76% | 4.11% | 10.72% |
| Difference (here − card), points | -0.23 | -0.39 | -0.51 | -0.11 | -0.32 | -0.51 | +0.61 |

## Nary runs

| Run | Config | Data | KHOB CER | Std CER | Notes |
| --- | --- | --- | --- | --- | --- |
| **Nary Small, int8 ONNX (release)** | `phase2` | Phase 1 + Phase 2 | **5.86%** | **4.06%** | `predict.py --onnx outputs/onnx/phase2_small --all`; reader re-reads dense lines (below). 95% interval 5.00-6.97% |
| Nary Small, fp32, re-read rule | `phase2` | Phase 1 + Phase 2 | 5.87% | 4.05% | `predict.py --ckpt ...phase2_small/last.ckpt --all --stretch-retry 2` |
| Nary Small, fp32, plain reading | `phase2` | Phase 1 + Phase 2 | 6.51% | 5.13% | no re-read |
| Bootstrap Tiny | `bootstrap` | — | 7.84% | | used to score training lines |

Per subset, release model (KHOB CER): PDF 2.97%, Messenger 3.13%, scanner 3.43%, scanner app
5.04%, day 4.05%, night 13.05%. Text not seen in training (by `scripts/leak_check.py`): 8.06%.

Other test sets, release model (KHOB CER): khmerst 5.47%, wild_khmer 14.62%, thareah 23.37%,
soyvitou_hw 5.45%.

**Re-read rule.** A line whose CTC frames are 60% or more non-blank is read again at twice the
width, never squeezed, and that read is kept only if it is longer and its mean top probability
over non-blank frames is at least as high. It lifts KHOB from 6.51% to 5.87%. The "longer" test
was chosen on wild_khmer and the "as sure" test on newspaper training lines; KHOB was run after
each change, so a small selection effect is possible.

**CPU** (Apple-silicon Mac, 12 cores, int8, one read): 9 ms at 256 px, 18 ms at 512 px, 53 ms at
1280 px with all cores; 30 / 64 / 187 ms on one core (`scripts/bench_cpu.py`).
