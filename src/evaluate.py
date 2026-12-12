from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EvaluationMetrics:
    loss: float
    top1_accuracy: float
    top1_error_rate: float
    macro_f1: float


def compute_classification_metrics(
    loss: float, targets: np.ndarray, logits: np.ndarray
) -> EvaluationMetrics:
    preds = np.argmax(logits, axis=1)
    acc = float(np.mean(preds == targets))
    return EvaluationMetrics(
        loss=float(loss),
        top1_accuracy=acc,
        top1_error_rate=float(1.0 - acc),
        macro_f1=float(f1_score(targets, preds, average="macro", zero_division=0)),
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> EvaluationMetrics:
    model.eval()
    loss_sum, count = 0.0, 0
    ys, ls = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += float(criterion(out, y).item()) * y.shape[0]
            count += y.shape[0]
            ys.append(y.cpu().numpy())
            ls.append(out.cpu().numpy())
    if count == 0:
        return EvaluationMetrics(0.0, 0.0, 1.0, 0.0)
    return compute_classification_metrics(
        loss_sum / count, np.concatenate(ys), np.concatenate(ls)
    )
