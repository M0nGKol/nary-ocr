# Releasing v0.2 (page reader)

Everything before step 2 is already done on the dev sets. The test sets are scored **once**, in
step 2, with the final settings; nothing is changed after seeing them (if something is broken,
fix it, note it in the model card, and say the test was run twice).

Final settings: reader `phase2_edudoc_small` (int8, calibrated, re-read threshold 0.75), detector
`detect_small` (float ONNX), reading order with header blocks.

## 1. Freeze

```bash
cd ~/Downloads/nary-ocr && source .venv/bin/activate
pytest -q && git status --short        # clean, all tests pass
```

## 2. Score the locked tests (once)

```bash
DET=outputs/onnx_hub/detect_small/onnx/detect.onnx
READER=outputs/onnx/phase2_edudoc_small
# pages: KHOB and the KhmerEduDoc test sets
python scripts/predict_pages.py --release --detector $DET --model $READER \
    --pages data/pages/khob_l1.jsonl data/pages/khob_l2.jsonl --by set task
python scripts/predict_pages.py --release --detector $DET --model $READER \
    --pages data/pages/khmeredudoc_test_a.jsonl data/pages/khmeredudoc_test_b.jsonl --by set mismatch
# best case on KHOB L1 (true boxes): the oracle row
python scripts/predict_pages.py --release --oracle --model $READER --pages data/pages/khob_l1.jsonl --by task
# lines: KHOB crops and the other line test sets, as in v0.1
python scripts/predict.py --onnx $READER --all
# speed on this Mac (dev pages)
python scripts/bench_pages.py --model $READER --detector $DET \
    --pages data/pages/dev_rendered.jsonl data/pages/newspaper_dev.jsonl data/pages/khmerst_dev.jsonl --threads 1 0
```

Send the summaries (outputs/pages/<run>/*.summary.md, outputs/preds/<run>/summary.json,
outputs/bench_pages.json); the TBDs in docs/MODEL_CARD_v0.2.md come from them.

## 3. Weights on the Hub (Nary-ocr/nary-ocr-small)

Keep v0.1 reachable first, then upload v0.2: reader files at the top (as in v0.1), detector in
`detector/`, model card as README.md.

```bash
hf repos tag create Nary-ocr/nary-ocr-small v0.1.0            # the current files, before replacing them
mkdir -p release/detector
cp $READER/model.onnx $READER/model.int8.onnx $READER/nary.json $READER/vocab.json release/
cp $DET outputs/onnx_hub/detect_small/onnx/detect.json release/detector/
cp docs/MODEL_CARD_v0.2.md release/README.md                 # after filling the TBDs
hf upload Nary-ocr/nary-ocr-small release . --commit-message "v0.2: page reader"
hf repos tag create Nary-ocr/nary-ocr-small v0.2.0
```

Check that `nary.json` holds `"calibration"` and that `release/` has no calibration line files or
anything from KhmerEduDoc (crops and transcripts are never uploaded; the weights are fine under
its terms, CC BY-NC 4.0 with credit).

Then on a clean environment: `pip install "nary[pdf] @ git+..."` and `nary some_page.jpg` with no
--model / --detector: it must download both and read the page.

## 4. Code on GitHub (M0nGKol/nary-ocr, public)

The public repo gets a snapshot, never the dev history:

```bash
cd ~/Downloads && git clone https://github.com/M0nGKol/nary-ocr.git nary-ocr-public && cd nary-ocr-public
git rm -rq . && git -C ../nary-ocr archive HEAD | tar -x     # tracked files only: no data, outputs or history
grep -rIlE "hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}" . --exclude-dir=.git && echo "TOKEN FOUND - stop"
git add -A && git commit -m "v0.2.0: page reader (detector, reading order, calibrated confidence, read_page, PDF, CLI)"
git tag v0.2.0 && git push && git push --tags
```

Bump the version first in the dev repo (pyproject.toml `version = "0.2.0"`, src/nary/__init__.py
`__version__ = "0.2.0"`), and copy docs/MODEL_CARD_v0.2.md over docs/MODEL_CARD.md.

## 5. Space, paper, changelog

- Space: take a full page or PDF, draw the line boxes coloured by confidence, tabs for text,
  Markdown and JSON.
- Paper: the page-reader section (method: detector, order rules, calibration; results: the tables
  from step 2, the oracle row, speed).
- Changelog: v0.2.0 — page reader; reader retrained (Retrain C); dot leaders; calibrated confidence;
  `--lines` for the old CLI mode.
