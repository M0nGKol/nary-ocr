# Nary OCR

A small, CPU-first Khmer OCR model trained from scratch, and the first step toward an
open-source Khmer document AI model.

**Status: v0.1.** Nary OCR Small reads the KHOB benchmark at 5.86% CER (int8 ONNX on CPU),
level with Chakkhu (5.76%) at less than half its size. Weights:
[Nary-ocr/nary-ocr-small](https://huggingface.co/Nary-ocr/nary-ocr-small) (CC BY-NC 4.0).
Results: [docs/results.md](docs/results.md).

```bash
pip install git+https://github.com/M0nGKol/nary-ocr
hf download Nary-ocr/nary-ocr-small --local-dir nary-ocr-small
nary line.png --lines --model nary-ocr-small      # one text line per image
```

- Reads one cropped line of Khmer text (with English and numbers) and returns the text.
- Outputs whole Khmer character clusters, so stacked subscripts and vowels written before
  the consonant are handled as one unit.
- Small (8.0M parameters for reading; 14 MB as int8 ONNX) runs on a laptop CPU in about 10-50 ms per line.
- One model for printed documents, scene photos and handwriting, with a modality hint.

## Read whole pages (v0.2)

```python
import nary
page = nary.read_page("letter.jpg")      # path, PIL image or numpy array
print(page.to_text())                    # lines in reading order; page.to_markdown(), page.to_json()
for line in page.lines:                  # {id, polygon, text, confidence, order}
    print(line["confidence"], line["text"])
pages = nary.read_pdf("report.pdf", pages="1-3")   # needs pip install pypdfium2
```

```bash
nary letter.jpg --format md
nary report.pdf --pages 1-3 --format json --out results/
nary sign.jpg --modality scene
nary letter.jpg --region 0,0,1200,400    # only part of the page
```

A small detector finds the lines, `nary.detect.order` puts them in reading order (columns, tables,
forms, letter headers), and the line reader reads each one. `confidence` is the chance that the line
is read right ([docs/CONFIDENCE.md](docs/CONFIDENCE.md)). PDF pages with a Khmer text layer use it
directly; other pages, and text layers that look like legacy fonts (Limon, ABC), are read from the
image. Page scores: [docs/PAGES.md](docs/PAGES.md). Until v0.2 is published, pass `--model` and
`--detector` (local folders) as the Hub repo does not have the detector yet.

## Setup

### Mac

```bash
git clone https://github.com/M0nGKol/nary-ocr && cd nary-ocr
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # torch from PyPI includes MPS on Apple Silicon
pytest
```

### Colab

Open `notebooks/colab_train.ipynb`. It clones this repo, installs it without reinstalling
Colab's torch, downloads the shards to `/content/data`, trains one experiment, and releases
the GPU when it finishes.

## Training

Every run is one experiment config; the trainer config picks the hardware. On Colab,
`notebooks/colab_train.ipynb` runs each GPU step by name (set `STEP`), in this order:

| Step | Experiment | GPU | Output |
|---|---|---|---|
| Bootstrap | `bootstrap` + `scripts/score_lines.py` + `scripts/make_keep_lists.py` | L4 | keep lists: the best 3M Chanrith lines; newspaper and wild_khmer lines whose label matches the image |
| Ablations | `ablation_base`, `ablation_a2_stride4`, `ablation_a4_decoder`, `ablation_a5_plain` | L4 | `scripts/ablation_table.py` |
| Decoder LM | `decoder_lm`, then `ablation_a6_decoder_lm` | L4 | the decoder, pretrained on Khmer text; A6 tells whether that pretraining helps |
| Phase 1a, 1b, 2 | `phase1a`, `phase1b`, `phase2` | A100 | the model |

```bash
# Mac: the 50-line overfit check on the 1,000-line trial shards (CER reaches 0)
python -m nary.train experiment=overfit50 trainer=mac data.shard_root=outputs/prepare_limit1000

# Colab: Phase 1a on an A100, checkpoints mirrored to a private Hub repo (resumes from it)
python -m nary.train experiment=phase1a trainer=a100 data_root=/content/data \
    checkpoint.dir=/content/checkpoints checkpoint.hub_repo=Nary-ocr/nary-ocr-ckpt

# Any machine: read and score KHOB and every test set with a checkpoint
python scripts/predict.py --ckpt Nary-ocr/nary-ocr-ckpt:phase2_small/last.ckpt --all
```

Before a paid GPU run, `scripts/loader_speed.py` (or `notebooks/colab_loader_speed.ipynb`)
checks the data loader reaches 3,000 lines/s. `scripts/make_skip_lists.py` writes the keys
past the 100-copy text cap (`splits/skip/`), and `scripts/prepare_decoder_text.py` builds the
Khmer text for the decoder's language-model pretraining.

## Layout

```text
src/nary/          text rules, vocabulary, data loading, model, training, evaluation, export
configs/           Hydra configs: model (small, tiny), data (phase1, phase2),
                   trainer (a100, l4, mac), experiment (overfit50, phase1a, phase1b, phase2)
scripts/           dataset preparation, splits, vocabulary, leak filter, KHOB preparation,
                   loader speed test, CPU benchmark
splits/            locked test-set keys (committed)
notebooks/         the Colab runner
docs/              model card, data credits, results
```

## Evaluation

KHOB (Khmer OCR Benchmark, EKYC Solutions) is the main test set. `scripts/prepare_khob.py`
turns the official download into 4,018 line crops, fixing the problems found in the labels
and images: Level 1 tasks 2-4 are aligned to their PDF page, and two Messenger pages that show
a different letter are left out (see the script's docstring). Every model is scored two ways:

```bash
python -m nary.evaluate --pred preds.tsv --labels data/khob/labels.jsonl --worst worst50.tsv
```

1. **KHOB official CER**: the formula in KHOB's own `scripts/evaluate.py`, for comparison
   with other published KHOB results.
2. **Standard CER**: total edits divided by total label characters, after normalization.

Both come with a 95% interval that resamples whole documents (every capture of a KHOB page
together), and `--pred-b other.tsv` compares two systems on the same resamples.
`scripts/leak_check.py --corpus data/decoder_text data/labels` reports how much test-set text
also occurs in the training text, including partial overlaps the build filters do not catch.

### CPU model

```bash
python -m nary.export --ckpt Nary-ocr/nary-ocr-ckpt:phase2_small/last.ckpt --out outputs/onnx/phase2_small
python scripts/bench_cpu.py --model outputs/onnx/phase2_small --shards data/shards --sources newspaper
nary line.png --lines --model outputs/onnx/phase2_small
```

The export keeps only the CTC path (the decoder is a training aid), folds the compositional
head into one matrix, and writes float32 and int8 ONNX files; `bench_cpu.py` gives milliseconds
per line by width and thread count, and the int8 accuracy cost on real lines.

## Data

See [docs/DATA.md](docs/DATA.md) for every dataset used, its license, and why.

## License

Code: MIT (see LICENSE). Weights: CC BY-NC 4.0, because one training source, wild_khmer, is
CC BY-NC 4.0 (used with its author's written permission). docs/DATA.md lists every source's license.
The Khmer normalization in `src/nary/text.py` follows SIL's khnormal (MIT); its notice is kept there.

## Citation

```bibtex
@software{chan2026nary,
  author = {Chan Ekmongkol},
  title  = {Nary OCR: a small Khmer OCR model trained from scratch},
  year   = {2026},
  url    = {https://github.com/M0nGKol/nary-ocr}
}
```
