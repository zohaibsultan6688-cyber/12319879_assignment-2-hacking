from dataclasses import dataclass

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
) -> dict[str, float]:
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
        model.parameters(),
        lr=configuration.learning_rate,
        weight_decay=configuration.weight_decay,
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
        postprocess_logits_to_predictions(
            predict_logits(model, splits.validation_features)
        ),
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


def run_all_experiments() -> list[dict[str, float]]:
    features, targets = load_raw_dataset(2000, 20)
    splits = preprocess_and_split_dataset(features, targets)
    configs = [
        ExperimentConfiguration("1_baseline_mlp", False, False, 1e-3, 0.0, 64, 20),
        ExperimentConfiguration(
            "2_deeper_regularized_mlp", True, False, 1e-3, 1e-4, 64, 35, 0.25
        ),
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
