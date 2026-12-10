import os
from pathlib import Path

BASE = Path(".")
for folder in [".github/workflows", "src", "tests"]:
    os.makedirs(BASE / folder, exist_ok=True)

FILES = {
    "requirements.txt": "numpy==1.26.4\nscikit-learn==1.5.2\ntorch==2.4.1\npytest==8.3.3\nruff==0.6.9\n",
    "src/__init__.py": '"""Applied Deep Learning Assignment 2 project package."""\n',
    "src/data_pipeline.py": """from dataclasses import dataclass
from typing import Tuple
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetSplits:
    train_features: np.ndarray
    train_targets: np.ndarray
    validation_features: np.ndarray
    validation_targets: np.ndarray
    test_features: np.ndarray
    test_targets: np.ndarray


def load_raw_dataset(
    number_of_samples: int = 2000,
    number_of_features: int = 20,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    features, targets = make_classification(
        n_samples=number_of_samples,
        n_features=number_of_features,
        n_informative=14,
        n_redundant=4,
        n_classes=2,
        weights=[0.55, 0.45],
        flip_y=0.03,
        random_state=random_seed,
    )
    return features.astype(np.float32), targets.astype(np.float32)


def preprocess_and_split_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_seed: int = 42,
) -> DatasetSplits:
    holdout_fraction = validation_fraction + test_fraction
    x_train, x_temp, y_train, y_temp = train_test_split(
        features, targets, test_size=holdout_fraction, stratify=targets, random_state=random_seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=test_fraction / holdout_fraction,
        stratify=y_temp,
        random_state=random_seed,
    )
    scaler = StandardScaler()
    return DatasetSplits(
        train_features=scaler.fit_transform(x_train).astype(np.float32),
        train_targets=y_train.astype(np.float32),
        validation_features=scaler.transform(x_val).astype(np.float32),
        validation_targets=y_val.astype(np.float32),
        test_features=scaler.transform(x_test).astype(np.float32),
        test_targets=y_test.astype(np.float32),
    )


def augment_training_data_with_gaussian_noise(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    noise_standard_deviation: float = 0.05,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    noise = rng.normal(0.0, noise_standard_deviation, size=train_features.shape).astype(np.float32)
    return np.vstack([train_features, train_features + noise]), np.concatenate(
        [train_targets, train_targets]
    )
""",
    "src/model.py": """import torch
from torch import nn


class BaselineFeedForwardNetwork(nn.Module):
    def __init__(self, input_dimension: int, hidden_units: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(input_tensor).squeeze(-1)


class OptimizedFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        input_dimension: int,
        first_hidden_units: int = 128,
        second_hidden_units: int = 64,
        dropout_probability: float = 0.25,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, first_hidden_units),
            nn.BatchNorm1d(first_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=dropout_probability),
            nn.Linear(first_hidden_units, second_hidden_units),
            nn.BatchNorm1d(second_hidden_units),
            nn.ReLU(),
            nn.Dropout(p=dropout_probability),
            nn.Linear(second_hidden_units, 1),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(input_tensor).squeeze(-1)
""",
    "src/evaluate.py": """from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def postprocess_logits_to_predictions(
    logits: np.ndarray,
    decision_threshold: float = 0.5,
) -> np.ndarray:
    if not 0.0 < decision_threshold < 1.0:
        raise ValueError("Decision threshold must lie strictly between 0.0 and 1.0.")
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    return (probabilities >= decision_threshold).astype(np.int64)


def compute_evaluation_metrics(
    true_targets: np.ndarray,
    predicted_labels: np.ndarray,
) -> Dict[str, float]:
    binary_targets = true_targets.astype(np.int64)
    accuracy = float(accuracy_score(binary_targets, predicted_labels))
    return {
        "f1_score": float(f1_score(binary_targets, predicted_labels, zero_division=0)),
        "accuracy": accuracy,
        "classification_error": 1.0 - accuracy,
    }
""",
    "src/train.py": """from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import (
    DatasetSplits,
    augment_training_data_with_gaussian_noise,
    load_raw_dataset,
    preprocess_and_split_dataset,
)
from src.evaluate import compute_evaluation_metrics, postprocess_logits_to_predictions
from src.model import BaselineFeedForwardNetwork, OptimizedFeedForwardNetwork


@dataclass
class ExperimentConfiguration:
    experiment_name: str
    use_optimized_architecture: bool
    use_data_augmentation: bool
    learning_rate: float
    weight_decay: float
    training_batch_size: int
    number_of_epochs: int
    dropout_probability: float = 0.25


def predict_logits(model: nn.Module, feature_matrix: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(feature_matrix)).numpy()


def train_and_evaluate_experiment(
    splits: DatasetSplits,
    configuration: ExperimentConfiguration,
    random_seed: int = 42,
) -> Dict[str, float]:
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    train_x, train_y = splits.train_features, splits.train_targets
    if configuration.use_data_augmentation:
        train_x, train_y = augment_training_data_with_gaussian_noise(
            train_x, train_y, 0.05, random_seed
        )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=configuration.training_batch_size,
        shuffle=True,
    )
    model: nn.Module = (
        OptimizedFeedForwardNetwork(
            train_x.shape[1], dropout_probability=configuration.dropout_probability
        )
        if configuration.use_optimized_architecture
        else BaselineFeedForwardNetwork(train_x.shape[1])
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=configuration.learning_rate, weight_decay=configuration.weight_decay
    )
    for _ in range(configuration.number_of_epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    tr_m = compute_evaluation_metrics(
        splits.train_targets,
        postprocess_logits_to_predictions(predict_logits(model, splits.train_features)),
    )
    va_m = compute_evaluation_metrics(
        splits.validation_targets,
        postprocess_logits_to_predictions(predict_logits(model, splits.validation_features)),
    )
    te_m = compute_evaluation_metrics(
        splits.test_targets,
        postprocess_logits_to_predictions(predict_logits(model, splits.test_features)),
    )
    return {
        "train_f1": tr_m["f1_score"],
        "validation_f1": va_m["f1_score"],
        "test_f1": te_m["f1_score"],
        "test_error": te_m["classification_error"],
    }


def run_all_experiments() -> List[Dict[str, float]]:
    features, targets = load_raw_dataset(2000, 20)
    splits = preprocess_and_split_dataset(features, targets)
    configs = [
        ExperimentConfiguration("1_baseline_mlp", False, False, 1e-3, 0.0, 64, 20),
        ExperimentConfiguration("2_deeper_regularized_mlp", True, False, 1e-3, 1e-4, 64, 35, 0.25),
        ExperimentConfiguration(
            "3_optimized_mlp_with_augmentation", True, True, 8e-4, 5e-4, 32, 45, 0.20
        ),
    ]
    results = []
    for cfg in configs:
        metrics = train_and_evaluate_experiment(splits, cfg)
        print(
            f"[{cfg.experiment_name}] "
            f"Train F1: {metrics['train_f1']:.4f} | "
            f"Val F1: {metrics['validation_f1']:.4f} | "
            f"Test F1: {metrics['test_f1']:.4f} | "
            f"Test Error: {metrics['test_error']:.4f}"
        )
        results.append(metrics)
    return results


if __name__ == "__main__":
    run_all_experiments()
""",
    "tests/__init__.py": "",
    "tests/test_pipeline.py": """import numpy as np
import pytest
from src.data_pipeline import (
    augment_training_data_with_gaussian_noise,
    load_raw_dataset,
    preprocess_and_split_dataset,
)
from src.evaluate import compute_evaluation_metrics, postprocess_logits_to_predictions
from src.train import ExperimentConfiguration, train_and_evaluate_experiment


def test_preprocess_and_split():
    x, y = load_raw_dataset(200, 10, 7)
    splits = preprocess_and_split_dataset(x, y, 0.15, 0.15, 7)
    assert splits.train_features.shape == (140, 10)


def test_augment():
    xa, ya = augment_training_data_with_gaussian_noise(
        np.ones((20, 5), dtype=np.float32), np.zeros(20, dtype=np.float32), 0.05, 42
    )
    assert xa.shape == (40, 5)


def test_postprocess():
    assert (
        postprocess_logits_to_predictions(np.array([-2.0, 0.0, 2.0], dtype=np.float32)).tolist()
        == [0, 1, 1]
    )


def test_metrics():
    metrics = compute_evaluation_metrics(np.array([1, 0, 1, 0]), np.array([1, 0, 0, 0]))
    assert metrics["accuracy"] == pytest.approx(0.75)


def test_smoke():
    x, y = load_raw_dataset(120, 8, 1)
    splits = preprocess_and_split_dataset(x, y)
    metrics = train_and_evaluate_experiment(
        splits, ExperimentConfiguration("smoke", True, True, 1e-3, 1e-4, 32, 1), 1
    )
    assert 0.0 <= metrics["test_f1"] <= 1.0
""",
    ".github/workflows/ci.yml": """name: CI

on:
  push:
    branches: [ main, master ]
  pull_request:
    branches: [ main, master ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: ruff check .
      - run: pytest -v
""",
}

for rel_path, content in FILES.items():
    target = BASE / rel_path
    target.write_text(content, encoding="utf-8")

print("DONE_ALL_FILES")
