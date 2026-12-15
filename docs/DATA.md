# Data

Every dataset Nary uses, its license, and why it is used. This table is also the credit
section of the model card.

## Phase 1: pretraining (about 5.75M lines per epoch)

| Dataset | License | Lines used | Why it is used |
| --- | --- | --- | --- |
| [Chanrith123333/khmer_english_ocr_image_line](https://huggingface.co/datasets/Chanrith123333/khmer_english_ocr_image_line) | CC BY 4.0 | 3.0M of 12.1M | The largest open Khmer-English line set; main source of font, length and mixed-script variety |
| [nary-synth](https://huggingface.co/datasets/Nary-ocr/nary-synth) (own) | CC BY-SA 4.0 | 1.01M (identical text capped at 100 copies) | Official documents, school material, receipts, forms and math, with HarfBuzz shaping and 9 visual styles |
| [SoyVitou/KhmerSynthetic1M](https://huggingface.co/datasets/SoyVitou/KhmerSynthetic1M) | Apache-2.0 | 1.0M | A second generator, so the model doesn't overfit one renderer's look |
| [jonny122/khmer-newspaper-layout-dataset](https://huggingface.co/datasets/jonny122/khmer-newspaper-layout-dataset) | CC BY 4.0 | 226k of 300k (about half are single-word crops; any text past 100 copies skipped) | Newspaper typography, real news text, paper texture and perspective |
| [KimkosalYon/khmer-ocr-200k-siemreap-arial](https://huggingface.co/datasets/KimkosalYon/khmer-ocr-200k-siemreap-arial) | MIT | 200k | Printed lines in common document fonts |
| [LazyGreed/khmer_img2txt_200K](https://huggingface.co/datasets/LazyGreed/khmer_img2txt_200K) | MIT | 200k | Another independent synthetic source |
| [Sokheng/khmer-synthetic-ocr-v1-100k](https://huggingface.co/datasets/Sokheng/khmer-synthetic-ocr-v1-100k) | CC BY 4.0 | 100k | Another independent synthetic source |
| [SoyVitou/62k-images-khmer-printed-dataset](https://huggingface.co/datasets/SoyVitou/62k-images-khmer-printed-dataset) | MIT | 62.7k | More printed lines |
| [krotreaksmey/khmer-text-book](https://huggingface.co/datasets/krotreaksmey/khmer-text-book) | MIT | about 20k of 53k | Real textbook lines; lines with complex LaTeX labels dropped |

## Phase 2: fine-tuning mix

| Slice | Datasets | License | Share of each batch |
| --- | --- | --- | --- |
| Replay | The Phase 1 pool | as above | 53% |
| Real printed | krotreaksmey/khmer-text-book (filtered, about 20k lines) | MIT | 15% |
| Scene | [KrorngAI/KhmerST](https://huggingface.co/datasets/KrorngAI/KhmerST) (80% of photos); [vichetkao/wild_khmer](https://huggingface.co/datasets/vichetkao/wild_khmer) train split, cleaned | MIT; CC BY-NC 4.0, used with written permission from the author | 20% |
| Handwriting | [Thareah/khmer-handwriting](https://huggingface.co/datasets/Thareah/khmer-handwriting) train; [SoyVitou/khmer-handwritten-dataset-4.2k](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) (85%) | MIT | 12% |

## Test sets (never trained on, never used to choose settings)

| Test set | Size | Measures | Credit |
| --- | --- | --- | --- |
| [KHOB](https://github.com/EKYCSolutions/khmer-ocr-benchmark-dataset), Levels 1 and 2 | 4,018 lines | Government documents (PDF, Messenger, scanner, scanner app) and street photos (day, night) | EKYC Solutions with Prudential Life Assurance Cambodia and Paragon International University, MIT |
| KhmerST, last 10% of photos | about 150 photos | Scene text | Nom et al., ACCV 2024 |
| wild_khmer test split | 1,000 photos | Scene text | vichetkao |
| [CADT-IDRI/khmer-sala-ocr-16k](https://huggingface.co/datasets/CADT-IDRI/khmer-sala-ocr-16k) test split | to check after access | To check | CADT, CC BY-NC 4.0 (evaluation only) |
| Thareah test split + 10% of SoyVitou handwriting | 289 + about 420 | Handwriting | Thareah, SoyVitou |
| [SoyVitou/KhmerSynthetic1M-Testset](https://huggingface.co/datasets/SoyVitou/KhmerSynthetic1M-Testset) | 10,000 | Sanity check only | SoyVitou |

## Text for the decoder

| Dataset | License |
| --- | --- |
| [sailor2/sea-commoncrawl](https://huggingface.co/datasets/sailor2/sea-commoncrawl), Khmer part | ODC-BY |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 20231101.km | CC BY-SA 4.0 (Wikipedia) |
| [nphearum/khmer-raw-text-3M-v2](https://huggingface.co/datasets/nphearum/khmer-raw-text-3M-v2) | only if its license is confirmed |

## Not used, on purpose

| Dataset | Reason |
| --- | --- |
| mormleapsovann/kscript-khmer-ocr | Single handwritten characters, not lines |
| rinabuoy/khmer_math | No Khmer text, LaTeX labels, no license |
| deepcopy/MathWriting-human | Non-commercial, LaTeX labels |
| seanghay/khmer-hanuman-100k, Netra-Lab sets, deepcopy/khmer-text-recognition, KiteAether/c_khmer_gemma_ocr_train | No license tag |
| SoyVitou/KHOB-LEVEL2 | A copy of KHOB Level 2, which is a test set |
| krotreaksmey/khmer-math-textbook | About 30% wrong labels in a checked sample; its lines shared with khmer-text-book have corrected labels there |
