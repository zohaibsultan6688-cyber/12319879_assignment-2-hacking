# Applied Deep Learning - Assignment 2: Hacking (CUB-200-2011 + Swin Cross-Attention)

## 1. Project Overview & Architectural Summary
This repository implements Assignment 2 aligned with Assignment 1 for fine-grained bird species classification on **CUB-200-2011** (200 classes, 11,788 images) using a **Swin Transformer-Tiny** spatial backbone, a learnable **Cross-Attention Feature Selection Module**, and global-local feature fusion.

- **Data Pipeline & Leakage Prevention:** Uses the official CUB-200-2011 train/test split with a deterministic 90/10 stratified train/validation split (`seed=42`), ImageNet mean/std normalization, and training-only augmentations (such as random resized cropping, horizontal flip, color jitter, and random erasing) so evaluation splits stay free of augmentation leakage.
- **Architecture & Cross-Attention Design:** Spatial feature representations are projected to a 512-dimensional embedding space (`embed_dim=512`), where 4 learnable query tokens attend to spatial regions via multi-head cross-attention (`num_heads=8`) to highlight fine-grained local cues. Global pooled features (`512`) and flattened cross-attended local features (`4 x 512 = 2048`) are concatenated (`2560` dims) and passed through the classification head (`2560 -> 1024 -> 200`). When pretrained Swin weights or local CUB-200-2011 files are unavailable, safe fallback paths (`ResNet-50` / `LightweightSpatialBackbone` and fallback/smoke tensors) keep execution deterministic.
- **Loss & Optimization:** Uses Cross-Entropy Loss with label smoothing (`0.1`) to reduce overconfidence on fine-grained classes, paired with `AdamW` optimization (`weight_decay=0.05`).
- **Environment & CI:** Verified locally on Python 3.14, with `ruff` and `pytest` automated via `.github/workflows/ci.yml`.
- **Repository Structure:**
  - `src/data_pipeline.py`: Dataset loading, split handling, transforms, and DataLoader creation.
  - `src/cross_attention.py`: `CrossAttentionFeatureSelectionModule` implementation.
  - `src/model.py`: Backbone construction, fallback spatial backbone, and `SwinCrossAttentionClassifier`.
  - `src/train.py` & `src/evaluate.py`: Training loop and Top-1 Accuracy, Top-1 Error Rate, and Macro-F1 evaluation.
  - `tests/test_pipeline.py` & `.github/workflows/ci.yml`: Unit/smoke tests and CI workflow.

## 2. Error Metric, Target & Achieved Value
- **Primary Error Metric:** Top-1 Classification Error Rate (`1 - Top-1 Accuracy`), tracked alongside Top-1 Accuracy and Macro-F1.
- **Target Error Rate:** `<= 0.25` on full CUB-200-2011 fine-tuning.
- **Achieved Value:** Full 3-epoch CUB-200-2011 run (batch size 16, pretrained) completed with Train Loss `5.2167`, Validation Top-1 Accuracy `0.0150` (Error `0.9850`, Macro-F1 `0.0072`), and Test Top-1 Accuracy `0.0133` (Test Error Rate `0.9867`, Test Macro-F1 `0.0068`); target `<= 0.25` error rate was not reached within 3 epochs.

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
