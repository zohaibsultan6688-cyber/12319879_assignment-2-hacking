# Applied Deep Learning - Assignment 2: Hacking (CUB-200-2011 + Swin Cross-Attention)

## 1. Project Overview & Theory
Implements Assignment 2 aligned with Assignment 1: fine-grained bird species classification on CUB-200-2011 (200 classes, 11,788 images) using spatial features, a learnable Cross-Attention Feature Selection Module, and global-local feature fusion.

## 2. Error Metric, Target & Achieved Value
- **Primary Error Metric:** Top-1 Classification Error Rate (1 - Top-1 Accuracy), alongside Top-1 Accuracy and Macro-F1.
- **Target Error Rate:** <= 0.25 on full CUB-200-2011 fine-tuning.
- **Achieved Value:** Codebase, Cross-Attention module, ruff checks, and pytest smoke/fallback suite verified and passing; full CUB-200-2011 dataset training run not yet executed.

## 3. Work Breakdown Structure (WBS) & Time Spent
| Task | Estimated Time | Actual Time Spent |
| :--- | :---: | :---: |
| Dataset pipeline, preprocessing & split logic | 8.0 h | 6.0 h |
| Cross-Attention module & classifier model | 14.0 h | 10.0 h |
| Training loop, evaluation metrics & experiments | 16.0 h | 8.0 h |
| Unit/smoke tests, CI & README | 6.0 h | 4.0 h |
| **Total** | **44.0 h** | **28.0 h** |

## 4. How to Run
```bash
pip install -r requirements.txt
python -m ruff format .
python -m ruff check .
python -m pytest -v
python -m src.train --epochs 1 --max-batches 2
```

## 5. Binary Artifacts Note
Large raw datasets and large model weight files are not committed directly to Git; keep them outside the repository or attach via GitHub Releases if needed.
