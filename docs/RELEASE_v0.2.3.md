# Releasing v0.2.3 (maths reader + photo detector)

Decided on dev sets before this (docs/RETRAIN.md "Retrain D results", docs/CONFIDENCE.md, the v0.3
plan): reader `phase2_d_small` (int8, calibrated), document detector `detect_small` (unchanged),
photo detector candidate `detect_photo2b` (scene/auto pages, 1280 px). The locked tests are scored
**once**, with these settings; nothing is tuned after seeing them.

## Rule for the photo detector (fixed before scoring)

`detect_photo2b` ships only if, on the locked KHOB Level 2 photos, it finds at least as many lines
as v0.2.0 did: **recall >= 79.05%**, and the page text is not worse: **page CER unordered <= 16.96%**
(v0.2.0's number; `detect_photo` failed both in v0.2.2). If it fails, v0.2.3 ships the new reader
only, and KHOB Level 2 is scored once more with `detect_small` for the model card.

## 1. Freeze

```bash
cd ~/Downloads/nary-ocr && source .venv/bin/activate
pytest -q && git status --short        # all tests pass; only the release edits are uncommitted
git add -A && git commit -m "v0.2.3: release prep (placeholders)"
```

## 2. Score the locked tests (once)

```bash
READER=outputs/onnx/phase2_d_small
DET=outputs/onnx_hub/detect_small/onnx/detect.onnx
PHOTO=outputs/onnx_hub/detect_photo2b/onnx/detect.onnx
# documents: KHOB Level 1 and the KhmerEduDoc test sets (document detector)
python scripts/predict_pages.py --release --detector $DET --model $READER --tag v023 \
    --pages data/pages/khob_l1.jsonl --by set task
python scripts/predict_pages.py --release --detector $DET --model $READER --tag v023 \
    --pages data/pages/khmeredudoc_test_a.jsonl data/pages/khmeredudoc_test_b.jsonl --by set mismatch
python scripts/predict_pages.py --release --oracle --model $READER --tag v023 \
    --pages data/pages/khob_l1.jsonl --by task
# photos: KHOB Level 2 with the photo detector candidate
python scripts/predict_pages.py --release --detector $PHOTO --long-side 1280 --model $READER --tag v023 \
    --pages data/pages/khob_l2.jsonl
# lines: KHOB crops and the other line test sets
python scripts/predict.py --onnx $READER --all
```

Only if the photo rule fails: `python scripts/predict_pages.py --release --detector $DET --model $READER
--tag v023 --pages data/pages/khob_l2.jsonl`.

Send the printed tables (or `outputs/pages/*v023*/*.summary.md` and the `predict.py` summary).
They fill the `TBD_` placeholders in docs/MODEL_CARD.md, CHANGELOG.md and space/app.py, and decide
`PHOTO_FROM_HUB` in src/nary/page.py (and its test in tests/test_page.py).

## 3. Release

After the placeholders are filled and committed (`release.sh` refuses while any `TBD_` is left):

```bash
# with the photo detector:
READER=outputs/onnx/phase2_d_small PHOTO_DETECTOR=outputs/onnx_hub/detect_photo2b/onnx bash scripts/release.sh 0.2.3
# without it:
READER=outputs/onnx/phase2_d_small bash scripts/release.sh 0.2.3
```

`release.sh` tags the current Hub files as `v0.2.2` before replacing the reader, uploads the four
reader files (never `calibration_lines.jsonl`), the photo detector to `detector_photo/`, the Space
and the model card, and tags the Hub repo `v0.2.3`.

## 4. Check

- Fresh venv: `pip install "nary[pdf] @ git+https://github.com/M0nGKol/nary-ocr@v0.2.3"`, then
  `nary some_page.jpg` with no `--model` downloads the new reader; a worksheet with x², ① and ≤
  reads them.
- The Space (2-5 min rebuild): a worksheet page, and a sign photo with **scene**.

## Result (22 Dec 2026)

`detect_photo2b` on KHOB Level 2: recall 77.43%, line CER 5.10%, page CER 21.31% unordered. It fails
both parts of the rule, so v0.2.3 ships the new reader only (`PHOTO_FROM_HUB` stays False) and KHOB
Level 2 is scored once more with `detect_small`. Other locked results are in CHANGELOG.md.
KHOB Level 2 with `detect_small` (scored once): recall 78.51%, line CER 4.89%, page CER 16.23% unordered.
