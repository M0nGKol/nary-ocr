# Retrain before the Page Reader (v0.2 prep)

Two Phase 2 runs from `phase1a`, each changing one thing, judged on dev sets. Not released on its own:
the winner becomes the line reader inside the Page Reader.

| Run | Config | Change vs `phase2` | Cost (L4) |
| --- | --- | --- | --- |
| A | `experiment=phase2_aug` | detector-style crops (`box_jitter: 0.5`) + scanner-app look (`scan: 0.25`) | about 4.3 h, 12 units |
| B | `experiment=phase2_aug_math` | A + filtered khmer-math-textbook_v2 lines in the printed slice | about 4.3 h, 12 units |

Same data, schedule, learning rate, start point and validation as `phase2`, so val numbers compare.

## 0. Get the code onto Colab

```bash
python -m pytest -q          # on the Mac: 162 passed, 1 skipped
git add -A && git commit -m "Retrain prep: box-jitter and scan augmentation, math-textbook v2 source, dev sets"
git push                     # colab_train.ipynb clones nary-ocr-dev
```

## 1. Baseline on dev sets (release checkpoint)

Dev sets are the validation lines training already uses, written as images. Use them for every decision.
KHOB and the other locked test sets stay untouched until release.

```bash
python scripts/make_devsets.py --shard-root /content/data/shards
CKPT=Nary-ocr/nary-ocr-ckpt:phase2_small/last.ckpt
python scripts/predict.py --ckpt $CKPT --dev                 # clean crops
python scripts/predict.py --ckpt $CKPT --dev --box-jitter 0  # the same lines, cropped as a detector might
```

Write both `summary_dev.json` numbers into the results table below. The gap between them is how much a
detector's crops cost today.

## 2. Run A

In `colab_train.ipynb`: `STEP = 'phase2'` and replace the experiment with `phase2_aug`, or run:

```bash
python -m nary.train experiment=phase2_aug trainer=l4 data_root=/content/data \
  checkpoint.dir=/content/checkpoints checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt progress_bar=false
```

Then repeat step 1 with `CKPT=Nary-ocr/nary-ocr-ckpt:phase2_aug_small/last.ckpt`.

**Keep A if:** jittered dev CER drops clearly and clean dev CER is no worse than about +0.1 points.
The scan augmentation cannot be judged on dev (no scanner-app lines there): it is kept if it does not
hurt dev, and its real effect shows on KHOB scanner-app at release.

## 3. Prepare khmer-math-textbook_v2 (for run B)

Its labels are not reliable: in a checked sample of 36 lines, about 15 did not match the picture
(misspelt words, Khmer digits for Latin ones, cut-off labels). So it goes through the same agreement
filter as newspaper and wild_khmer, with the release model and a strict threshold.

```bash
# shards (about 36k lines survive the LaTeX and text-book filters, of 112k)
python scripts/prepare_datasets.py --source math_textbook_v2 --out /content/shards --push
# needs labels/text_book.jsonl.gz in the shards repo; if missing: python scripts/collect_labels.py --out data/labels --push

# score every line with the release model, keep only close agreement
python scripts/score_lines.py --ckpt Nary-ocr/nary-ocr-ckpt:phase2_small/last.ckpt \
  --sources math_textbook_v2 --shard-root /content/data/shards --out /content/scores_v2
python scripts/make_keep_lists.py --scores /content/scores_v2 --out /content/keep_v2 --select --filter-max-cer 0.05
```

Check `/content/keep_v2/audit.md` and `math_textbook_v2_dropped.tsv` by eye, then copy only
`math_textbook_v2.txt.gz` into the keep folder (`keep/` in the shards repo). Do not use `--push` here: it
would replace the shared `keep/report.json` and `keep/audit.md` with this run's. Put the kept train-line count
into `configs/experiment/phase2_aug_math.yaml` (`math_textbook_v2: ...`). It only weights the two sources
inside the printed slice.

## 4. Run B

```bash
python -m nary.train experiment=phase2_aug_math trainer=l4 data_root=/content/data \
  checkpoint.dir=/content/checkpoints checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt progress_bar=false
```

Repeat step 1 with its checkpoint. **Keep B over A if** `dev_text_book` improves and no other dev set gets
worse.

## 5. Results

| Checkpoint | dev CER (clean) | dev CER (box jitter 0) | Notes |
| --- | --- | --- | --- |
| phase2_small (release) | | | baseline |
| phase2_aug_small | | | |
| phase2_aug_math_small | | | |

KHOB (`predict.py --all`) runs once, on the winner, when the Page Reader is released.

## Not in this retrain

Dense-line splitting, confidence calibration, synthetic names/numbers/IDs (khmer-renderer), and the
orientation check: next, one at a time. Night photos and free handwriting: Phase 3.

## Retrain C (`experiment=phase2_edudoc`)

One run, three changes after `phase2_aug` (details in the config):

| Change | Data | Share of every batch |
|---|---|---|
| Real scanned book and textbook lines, pseudo-labelled (exact agreement of page reader and Gemini transcript) | KhmerEduDoc, local only, `edudoc_pseudo` | printed slice 15% -> 25% (with text_book) |
| Fill-in lines with dot leaders | khmer-renderer `--mix leader=1`, `Nary-ocr/nary-leaders`, `nary_leaders` | 3% |
| `data.leaders: collapse`: every run of 4+ dots / underscores / ellipses is trained as one "…" | all sources | - |
| Replay to make room | phase 1 sources | 53% -> 40% |

Why collapse: the reader cannot write a long dot run. CTC needs a blank frame between two equal units,
so n dots need 2n - 1 frames, and one frame is 8 image columns at 48 px height, more than a dot's
width. Such lines failed the "label fits the line" check and were dropped from training, so the
reader never saw a fill-in line and lost the words around the dots (school pages: 17.4% line CER
with dots kept, 5.2% with dots collapsed). Page scores are quoted with leaders collapsed
(`nary.pages`, the same rule: `nary.text.collapse_leaders`).

Leak check before training (`scripts/overlap_check.py`, lines of 25+ characters, at least 60% Khmer
letters): text_book shares no line with the KhmerEduDoc dev pages, 1 line (0.07% of characters) with
test A and none with test B; the newspaper set covers 0.9% of dev characters (common phrases, no
page over 19%). Pseudo-labelling skips every book of the dev and test pages.

```bash
# khmer-renderer: fill-in lines -> Nary-ocr/nary-leaders (own data, private)
python render.py --total 30000 --mix leader=1 --out data/render_leaders --seed 7 --workers 6
python make_shards.py --src data/render_leaders --out data/shards_leaders --name nary-leaders --val 1000
hf upload Nary-ocr/nary-leaders data/shards_leaders . --repo-type dataset --private
# nary-ocr: training shards
python scripts/prepare_datasets.py --source nary_leaders --push
python scripts/pseudo_edudoc.py --shards 0-19 --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --model outputs/onnx/phase2_aug_small --out data/pseudo/edudoc --workers 6
python scripts/prepare_datasets.py --source edudoc_pseudo --out data/shards        # never --push
```
Then set `edudoc_pseudo` and `nary_leaders` in the config to the kept train line counts
(`data/shards/<source>/report.md`).

### Retrain C results (17 Dec 2026)

Page reader (detector `detect_small` + reader, ONNX int8), ordered page CER with dot runs collapsed:

| Dev set | Run A `phase2_aug_small` | Retrain C `phase2_edudoc_small` |
|---|---|---|
| KhmerEduDoc dev, mismatch=False (text only) | 14.50% | 14.38% |
| dev_rendered (dots kept) | 2.91% (4.84%) | 2.91% (4.70%) |
| newspaper_dev (one-column pages) | 7.21% | 6.97% |
| khmerst_dev, line CER on matched lines | 7.83% | 8.31% |

- Dot leaders fixed: school lines are read at 0.82% CER. The school pages' remaining 7.28% (in order)
  is the reading order of the exam header blocks, not reading.
- KhmerEduDoc moved little: the pseudo-labels keep only lines the old reader already read exactly,
  so they add robustness more than new skills; most remaining error there is transcript style, page
  furniture and tables.
- khmerst_dev: about 214 matched lines, so the +0.5 pt is within noise. Detector recall on these
  photos is 62.6% for both readers (the detector never saw scene photos).
- Decision: `phase2_edudoc_small` is the v0.2 line reader (CC BY-NC 4.0, credit CADT-IDRI).
