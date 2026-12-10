import numpy as np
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
    xa, _ya = augment_training_data_with_gaussian_noise(
        np.ones((20, 5), dtype=np.float32), np.zeros(20, dtype=np.float32), 0.05, 42
    )
    assert xa.shape == (40, 5)


def test_postprocess():
    assert postprocess_logits_to_predictions(
        np.array([-2.0, 0.0, 2.0], dtype=np.float32)
    ).tolist() == [0, 1, 1]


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
