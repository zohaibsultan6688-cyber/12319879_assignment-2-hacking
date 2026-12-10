# Applied Deep Learning — Assignment 2: Hacking

## 1. Project Overview
This project implements a modular binary classification pipeline in PyTorch (`src/data_pipeline.py`, `src/model.py`, `src/evaluate.py`, `src/train.py`) along with unit and smoke tests (`tests/test_pipeline.py`) and a GitHub Actions workflow (`.github/workflows/ci.yml`). Starting from a baseline neural network, iterative architectural improvements, regularization, and training data augmentation were evaluated to improve generalization.

- **Environment:** Python 3.14 on Windows
- **Tools & Libraries:** PyTorch, scikit-learn, NumPy, pytest, ruff

---

## 2. Theory & Engineering Decisions
1. **Data Pipeline & Leakage Prevention (`src/data_pipeline.py`):**
   - A synthetic binary classification dataset (`2000` samples, `20` features) is generated with a fixed random seed (`random_seed=42`) so experiments are reproducible.
   - The dataset is split using stratification into train (`70%`), validation (`15%`), and test (`15%`) subsets. `StandardScaler` is fit exclusively on the training features and then applied to validation and test features to prevent data leakage.
   - Training data augmentation (`augment_training_data_with_gaussian_noise`) adds Gaussian noise ($\sigma = 0.05$) to create additional training examples and improve robustness against minor input perturbations.
2. **Baseline Model (`BaselineFeedForwardNetwork` in `src/model.py`):**
   - A single-hidden-layer feedforward network (`32` hidden units with `ReLU` activation) outputs a raw logit and is trained with `BCEWithLogitsLoss` and `AdamW` (`lr=1e-3`, `weight_decay=0.0`, `batch_size=64`, `20` epochs) to establish a baseline reference.
3. **Iterative Model Improvements (`OptimizedFeedForwardNetwork` & `src/train.py`):**
   - **Experiment 2 (`2_deeper_regularized_mlp`):** Expands to a two-hidden-layer network (`128 -> 64`) with `BatchNorm1d`, `ReLU`, and `Dropout` (`p=0.25`), trained with `weight_decay=1e-4` for `35` epochs to capture non-linear decision boundaries while controlling overfitting.
   - **Experiment 3 (`3_optimized_mlp_with_augmentation`):** Retains the `BatchNorm1d` and `Dropout` architecture (`dropout=0.20`), enables Gaussian noise augmentation on the training split, and uses `lr=8e-4`, `weight_decay=5e-4`, and `batch_size=32` over `45` epochs to further improve generalization.
4. **Evaluation & Thresholding (`src/evaluate.py`):**
   - Raw model logits are clipped to `[-50.0, 50.0]` for numerical stability, converted into probabilities via the sigmoid function, and thresholded at `0.5` to produce binary class predictions (`0` or `1`).
   - Performance is measured using **F1-Score** and **Classification Error Rate** (`1 - accuracy`).
5. **Testing & CI (`tests/test_pipeline.py` & `.github/workflows/ci.yml`):**
   - Unit and smoke tests validate data splitting and scaling, noise augmentation, probability thresholding, metric calculation, and a 1-epoch training pass.
   - `.github/workflows/ci.yml` runs `ruff check .` and `pytest -v` automatically on pushes and pull requests targeting `main` or `master`.

---

## 3. Error Metric, Target & Achieved Value
- **Error Metric:** Binary F1-Score and Classification Error Rate (`1 - accuracy`)
- **Target Value:** `F1-Score >= 0.90` (`Classification Error <= 0.10`)
- **Achieved Value (Experiment 3):** **Test F1-Score = `0.9697`** and **Test Error = `0.0267`**

| Experiment | Train F1 | Validation F1 | Test F1 | Test Error |
| :--- | :---: | :---: | :---: | :---: |
| 1. Baseline MLP (`1_baseline_mlp`) | `0.9124` | `0.8722` | `0.9189` | `0.0700` |
| 2. Deeper Regularized MLP (`2_deeper_regularized_mlp`) | `0.9811` | `0.9474` | `0.9630` | `0.0333` |
| 3. Optimized MLP + Augmentation (`3_optimized_mlp_with_augmentation`) | `0.9968` | `0.9506` | `0.9697` | `0.0267` |

---

## 4. Work Breakdown Structure (WBS) & Time Spent
| Task | Estimated Time | Actual Time Spent |
| :--- | :---: | :---: |
| Project folders, data loading, splitting & scaling | 3.0 h | 2.5 h |
| Baseline model, evaluation metrics & training script | 4.0 h | 3.5 h |
| Deeper network, regularization, augmentation & tuning | 5.0 h | 4.5 h |
| Unit/smoke tests, CI workflow & `README.md` | 4.0 h | 3.5 h |
| **Total** | **16.0 h** | **14.0 h** |

---

## 5. How to Run
```bash
pip install -r requirements.txt
python -m ruff format .
python -m ruff check .
python -m pytest -v
python -m src.train
```

---

## 6. Binary Artifacts Note
Large raw datasets and saved model weights are not pushed directly to Git; large files should be kept outside the repository or attached via GitHub Releases if needed.
