# KhmerEduDoc: real pages for testing and training

[CADT-IDRI/KhmerEduDoc](https://huggingface.co/datasets/CADT-IDRI/KhmerEduDoc) (gated) has 65,000
real scanned Khmer pages from MoEYS textbooks and 5000-Years books, each with one transcript in
reading order written by Gemini, and two small sets checked by people. There are no line boxes.

| Split | Pages | Labels | Use here |
|---|---|---|---|
| train | 61,750 | Gemini | pseudo-labelled training lines (step 3) |
| validation | 3,250 | Gemini | 300 pages as the dev set `khmeredudoc_dev` |
| test_setA | 60 | people | locked test `khmeredudoc_test_a` (10 pages with LaTeX) |
| test_setB | 100 | people | locked test `khmeredudoc_test_b` (documents from 1952 to 2003) |

**Terms** (agreed when access was granted): non-commercial research and education only; never
re-upload the pages or transcripts anywhere (derived crops and shards included); don't rebuild whole
books; cite the dataset; the original PDFs belong to MoEYS, 5000-Years and their publishers.
So: everything built from it stays on your own disks, `prepare_datasets.py` refuses `--push` for it,
and any model trained on it is CC BY-NC 4.0 with a model card that credits CADT-IDRI and says the
labels came from Gemini.

## 1. Real-page benchmark

```bash
python scripts/prepare_pages.py --khmeredudoc      # about 470 MB: 1 validation shard + both test sets
python scripts/predict_pages.py --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --model outputs/onnx/phase2_aug_small --pages data/pages/khmeredudoc_dev.jsonl
```

The pages are text-only, so only the page CER in reading order is scored, with all whitespace removed
on both sides: the transcripts join each paragraph into one line, and spaces are not comparable.
Missing text, extra text, reading errors and order errors all count. Two cautions:
- the dev labels are Gemini's, not checked; part of the "error" is Gemini's;
- transcripts turn charts into text ("2017-2018: សរុប 383 ...") and tables into cell rows, which a
  line reader cannot match exactly. Dev pages with LaTeX are left out; tables are kept.

The test sets are locked like KHOB: `predict_pages.py` refuses them without `--release`.

Dev pages whose transcript belongs to another page are listed in
`splits/khmeredudoc_dev_mismatch.txt` (7 of 300, each checked) and marked `"mismatch": true`; report
`--by mismatch` and quote the `mismatch=False` row. First run, before the order and detector fixes:
17.8% on all 300 pages, 16.0% on the 293 clean ones.

Small print: when a page was shrunk to fit the detector and more than 20% of its ink lies outside
the lines found, the detector runs again at up to twice the size and the passes are merged. On the
first 150 dev pages this happens on 31 (photos and figures also have ink outside lines, so some
second passes find nothing new; each costs about 0.3 to 0.6 s). On edudoc-dev-00157 (a two-page
spread with a small-print table) it finds 539 lines instead of 55.

First result (16 Dec 2026, detector `detect_small` + `phase2_aug_small`, 1.2 s per page on the Mac):
ordered page CER 17.8% (dots collapsed), median page 9.2%, a quarter of pages under 3%. The error is
concentrated: the worst 30 pages hold 55% of it. What the worst pages show:
- the transcript belongs to another page (at least 7 of 300 dev pages, e.g. edudoc-dev-00068 shows
  the អារម្ភកថា page but its transcript is the បុព្វកថា page; edudoc-dev-00226 the same): the page
  reader reads them well and still scores 80% or worse. Treat the dev number as a trend, not a
  precise score; the human-checked test sets do not have this problem;
- tables (37.5% on the 56 table pages vs 13.7% without): reading order and cell rows;
- fill-in pages with long dotted lines (the dot-leader weakness seen on rendered school pages);
- two-page spreads with small print: at long side 1024 the text is too small to find; the detector
  needs a larger input for such pages.

## 2. Possible overlap with training data

`text_book` (krotreaksmey/khmer-text-book) may come from the same MoEYS textbooks. Before trusting dev
numbers, check for shared lines between `text_book` and the KhmerEduDoc dev transcripts.

## 3. Pseudo-labelled training lines (retrain C)

```bash
# pilot: 100 pages of one shard, look at the yield and the kept lines first
python scripts/pseudo_edudoc.py --shards 0 --limit 100 --detector outputs/onnx_hub/detect_small/onnx/detect.onnx \
    --model outputs/onnx/phase2_aug_small --out data/pseudo/edudoc_pilot --workers 4
# then about 10,000 pages (26 of the 160 train files, about 5 GB to download)
python scripts/pseudo_edudoc.py --shards 0-25 --detector ... --model ... --out data/pseudo/edudoc --workers 6
python scripts/prepare_datasets.py --source edudoc_pseudo --out data/shards     # local only, no --push
```

How a line is labelled: the page reader reads the page; its lines, joined, are aligned with the
transcript character by character; each line gets the stretch of transcript text aligned with it. A
line is kept when that text and the reader's own reading say the same thing, spaces aside, on a page that aligned well (page
CER at most 35%). The label is Gemini's text. Lines where they disagree are dropped: in the pilot
(100 pages) the reader was often the one that matched the image there (Gemini changed place names,
a decree number and spellings), so Gemini's text is not a safe label for them. Pages with LaTeX or
tables, and all pages of books in the dev and test sets, are skipped; 1% of books are validation.

Limits: lines both readers get wrong in the same way stay wrong; agreeing lines are ones the reader
already reads right, so they teach real scans and fonts rather than new characters. Judge the result
on `khmeredudoc_dev` and, at release, on `test_setB` (old documents).

Pilot (shard 0, 100 pages, 16 Dec 2026, CER filter 0.15 before the change to exact agreement):
80 pages gave lines, 873 lines kept (74% of them exact agreement), crops about 106 px high;
48 table pages, 18 held-out-book pages and 1 maths page skipped.

Then train `experiment=phase2_edudoc` (configs/experiment/phase2_edudoc.yaml) after setting the
`edudoc_pseudo` weight to the kept train line count and copying the shards to
`/content/data/shards/edudoc_pseudo` on Colab.
