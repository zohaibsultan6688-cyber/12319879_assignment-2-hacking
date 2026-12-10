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
) -> dict[str, float]:
    binary_targets = true_targets.astype(np.int64)
    accuracy = float(accuracy_score(binary_targets, predicted_labels))
    return {
        "f1_score": float(f1_score(binary_targets, predicted_labels, zero_division=0)),
        "accuracy": accuracy,
        "classification_error": 1.0 - accuracy,
    }
