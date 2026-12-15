# Locked splits

Lists of keys that must never be used for training or for choosing settings.
They are written once and committed, so anyone can test on exactly the same lines.

| File | What |
| --- | --- |
| `khob_test.txt` | KHOB (Khmer OCR Benchmark, EKYC Solutions): 4,018 cropped lines, Levels 1 and 2 (Level 1 tasks 2-4 aligned to the PDF page; two Messenger pages that show a different letter left out). Crops in data/khob/ (git-ignored), rebuilt with scripts/prepare_khob.py |
| `khmerst_{train,val,test}.txt` | KrorngAI/KhmerST photos (row number in its train split, 5 digits), 80/10/10 |
| `thareah_{train,val,test}.txt` | Thareah/khmer-handwriting's own splits (`validation/498.jpg`) |
| `soyvitou_hw_{train,val,test}.txt` | SoyVitou/khmer-handwritten-dataset-4.2k lines (`trainset-00012`), 85/5/10 over its three files; it has no writer ids, so the split is by line |
| `wild_khmer_test.txt` | vichetkao/wild_khmer's official test photos (`test-00012`) |
| `wild_khmer_val.txt` | 5% of wild_khmer's train photos (`train-00012`) |
| `textbook_val.txt` | Pages of krotreaksmey/khmer-text-book holding 2% of its lines (math-textbook is no longer used). A page is the page number when the line id has one (`page_0109`), else the book and a block of 25 consecutive line numbers (`vinheasamathG12#31`); both repos share ids, so a line is val in both or in neither |
| `*_hashes.tsv` | Leak indexes (scripts/leak_filter.py) of every test split; `khob_hashes.tsv` is a copy of data/khob/khob_hashes.tsv so machines without data/khob/ have it. Training data is checked against all of them. `wild_khmer_test_hashes.tsv` has no text column (wild_khmer labels are CC BY-NC); the full file sits in data/splits_private/ (git-ignored) and scripts use it when present (`nary.hashes`) |

All written by `scripts/make_splits.py` (seed 0), which refuses to overwrite a file without
`--force`. Row-number ids depend on the dataset revisions pinned in
`scripts/prepare_datasets.py` (`REV`). The test-split crops behind the indexes are in
data/testsets/ (git-ignored), rebuilt by the same script.

Note: 12 of the 2,802 wild_khmer test lines have an empty label; scoring skips them.
