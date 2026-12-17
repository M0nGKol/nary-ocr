# Data and evaluation rules

The full rules behind the data scripts and the scorer, moved here from the scripts' docstrings so the code stays short. Change them here and in the code together.

## `scripts/prepare_datasets.py`

```text
Download Hub datasets and write them as normalized, leak-filtered WebDataset line shards.

    python scripts/prepare_datasets.py --source khmerst --out data/shards [--limit 1000] [--push]
    python scripts/prepare_datasets.py --list

Output, per source, in OUT/NAME/: {train,val}-NNNNNN.tar shards of about 10,000 lines
(KEY.webp grey, 48 px high + KEY.json: key, text, source, id, modality, width, clusters),
report.json / report.md (lines in, lines out, every drop reason with its count),
contact_sheet.html (60 random lines with their labels) and state.json (for resuming: rerun
the same command after a stop; with --push the state is also read back from the Hub).

Rules (decided in the plan):
- Every label: nary.text.normalize(). Drop lines with characters outside vocab + fallback
  (nary.vocab.default_fallback(); vocabulary units are built from these characters).
- krotreaksmey/khmer-text-book: drop lines with \ ^ _ { or } inside $...$; strip $ in the rest.
  Validation lines are those whose page is in splits/textbook_val.txt. Identical text (page
  headers such as "Page N") at most 20 copies.
- jonny122 newspaper: crop each LabelMe polygon (text in attributes.text_content or
  description), straighten 4-point polygons; pages in a seeded random order, cap 300k lines.
  Pages styled "dark" with "extreme" effects are dropped (too faded to read). About 0.5% of
  pages are validation. Lines whose box misses the text are removed later, by agreement
  with the bootstrap model.
- SoyVitou/KhmerSynthetic1M: about 0.2% of lines (by id) are validation.
- vichetkao/wild_khmer: text is JSON regions; bbox_2d is [top, left, bottom, right] on a 0-1000
  scale of the EXIF-rotated photo. Only its train split is read; its test split is locked.
- KhmerST: crop line polygons; only photos in splits/khmerst_{train,val}.txt.
- krotreaksmey/khmer-math-textbook_v2 (pinned): the khmer-text-book LaTeX rules; a line whose text is
  already in khmer-text-book is dropped (the text-book copy is the checked one). Names that are
  khmer-text-book ids follow splits/textbook_val.txt pages; crop_NNNNNN names (no page) are 2% val
  by file + name. Identical text at most 20 copies. Its labels are unreliable (about 15 of 36 wrong
  in a checked sample), so it is used only through a keep list (agreement with the release model,
  docs/RETRAIN.md).
- edudoc_pseudo: CADT-IDRI/KhmerEduDoc (gated; CC BY-NC 4.0 for the transcripts, page images owned by
  MoEYS / 5000-years). Read from local parquet written by scripts/pseudo_edudoc.py (NARY_EDUDOC_PSEUDO,
  default data/pseudo/edudoc), never from the Hub: the dataset's terms forbid re-uploading pages or
  transcripts, so --push is refused for this source and its shards stay on your own disks (Mac,
  Colab, your Drive). Lines are pseudo-labelled: the page reader's line read against the Gemini
  transcript, kept only when they agree exactly apart from spaces (page CER <= 0.35); the label is the
  transcript text. Disagreeing lines are dropped: Gemini's text is often the wrong one there (pilot, 16 Dec 2026).
  Books in the KhmerEduDoc dev and test page sets are skipped; 1% of books are validation.
  Any model trained on it is non-commercial (CC BY-NC 4.0) and its model card credits CADT-IDRI and
  says the labels came from Gemini.
- nary-synth: identical text capped at 100 copies.
- Chanrith: a seeded 5M-line subset (100 of its train files); its val files feed validation.
- Every line is checked against every leak index (splits/*_hashes.tsv, data/khob/); hits drop.
Also dropped, with counts: multi-line labels, empty labels, vertical crops, tiny crops, lines
wider than 1,600 px at 48 px high (the loader's limit), locked test lines, val beyond 20,000.
Not used: krotreaksmey/khmer-math-textbook v1 (about 30% wrong labels in a checked sample; its
lines shared with khmer-text-book have corrected labels there; v2 above replaces it), mormleapsovann/kscript-khmer-ocr,
rinabuoy/khmer_math, deepcopy/MathWriting-human.
```

## `scripts/prepare_khob.py`

```text
Turn the KHOB benchmark (LabelMe JSON + images) into line crops for evaluation.

Get the official download first (Google Drive link in
https://github.com/EKYCSolutions/khmer-ocr-benchmark-dataset), unzip it so that the folder
holds khob-level-1-edit/ and level-2/, then run inside that folder:

Usage:  python3 prepare_khob.py            (all tasks)
        python3 prepare_khob.py L2-night   (one task only; then run with --merge)
        python3 prepare_khob.py --merge    (combine per-task files, write the contact sheet)
Output: crops/images/*.png, crops/labels.jsonl, crops/contact_sheet.png

Rules found by inspecting the data:
  - Level 2 night photos carry an EXIF rotation; the labels were drawn on the upright image.
  - Level 1 tasks 3 and 4 are rescaled scans; label coordinates use the JSON's imageWidth/Height.
  - Level 1 tasks 2-4 keep their boxes in task-1 (PDF) coordinates, but their pictures are
    shifted, scaled and skewed against the PDF: cropping them directly cuts the wrong line.
    Each such page is registered to its task-1 page (SIFT + RANSAC homography, ECC affine as
    fallback) and its boxes are mapped onto its own picture. Pages that fail registration, or
    whose picture shows a different page (task-2 goc_3 and goc_4), are left out: 4,018 lines.
    An overlay per page (mapped boxes on the picture) goes to $ALIGN_DIR (crops/khob_align).
  - imagePath inside the JSON is unreliable (Windows paths); images are matched by file name.
  - Level 1 TIFFs are RGBA; they are flattened onto white.
  - "text" keeps each label exactly as given. "text_clean" fixes two problems in the labels:
    most Level 1 labels contain a literal backslash-t ("\t") where the page shows a space,
    and a few contain zero-width spaces. Score with text_clean.
  - "blank_crop" marks crops that are empty in the image (the page version has no text there).
```

## `scripts/make_splits.py`

```text
Lock validation and test splits: written once, committed to git, never changed.

    python scripts/make_splits.py            # every split + a leak index for every test split
    python scripts/make_splits.py --force    # overwrite existing files (changes locked splits!)

Writes splits/NAME.txt, one id per line (sorted), seeded with 0:
  khmerst_{train,val,test}      KrorngAI/KhmerST photos (row number in its train split), 80/10/10
  thareah_{train,val,test}      Thareah/khmer-handwriting's own splits ("validation/12.jpg")
  soyvitou_hw_{train,val,test}  SoyVitou/khmer-handwritten-dataset-4.2k lines ("trainset-00012"),
                                85/5/10 over all three files; it has no writer ids, so by line
  wild_khmer_test               vichetkao/wild_khmer's official test photos ("test-00012")
  wild_khmer_val                5% of its train photos ("train-00012")
  textbook_val                  pages of krotreaksmey/khmer-math-textbook + khmer-text-book with
                                2% of their lines (see prepare_datasets.textbook_page)
and, for every test split, its line crops in data/testsets/NAME/ and a leak index
splits/NAME_hashes.tsv (scripts/leak_filter.py). The KHOB index is copied to
splits/khob_hashes.tsv so the leak filter has it on machines without data/khob/.
Ids depend on the dataset revisions pinned in prepare_datasets.REV.
```

## `scripts/leak_filter.py`

```text
Keep test lines out of training data.

Index a locked test set, then check candidate training samples against it. A sample is
flagged when (1) its file bytes match exactly (sha1), (2) its image looks the same (16x16
difference hash within a Hamming distance; catches re-cropped copies such as KHOB-LEVEL2),
or (3) its normalized text equals a test line of at least --min-text characters.

    # build the index of a test set (already done for KHOB: data/khob/khob_hashes.tsv)
    python scripts/leak_filter.py index --labels data/khob/labels.jsonl --out data/khob/khob_hashes.tsv
    # check a folder of candidate images (+ optional labels.jsonl with key/text)
    python scripts/leak_filter.py check --index data/khob/khob_hashes.tsv --images DIR [--labels L.jsonl]

Short boilerplate (e.g. "ព្រះរាជាណាចក្រកម្ពុជា") is common to every official letter, so text
matches below --min-text characters are not counted as leaks.
```

## `src/nary/evaluate.py`

```text
Score OCR predictions on KHOB (or any labels.jsonl with key/text/text_clean/task fields).

Two metrics, always reported side by side:

1. KHOB official: the formula in EKYC Solutions' scripts/evaluate.py. Per line it is
   edit distance / (len(prediction) + insertions), with Levenshtein.editops(prediction,
   label), averaged over lines, case-insensitive. It is what other KHOB results use.
2. Standard CER: total edit distance / total label characters, after nary.text.normalize()
   on both sides, case-sensitive. It matches the training metric and most papers.

Usage:
    python -m nary.evaluate --pred preds.tsv --labels data/khob/labels.jsonl
    preds.tsv has one "key<TAB>prediction" line per crop.
```
