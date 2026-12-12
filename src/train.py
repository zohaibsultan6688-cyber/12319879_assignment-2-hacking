from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from src.data_pipeline import NUM_BIRD_CLASSES, DataConfig, create_dataloaders
from src.evaluate import EvaluationMetrics, evaluate_model
from src.model import SwinCrossAttentionClassifier


@dataclass
class TrainConfig:
    epochs: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    label_smoothing: float = 0.1
    num_queries: int = 4
    embed_dim: int = 512
    num_heads: int = 8
    use_pretrained: bool = False
    max_batches_per_epoch: int | None = None


def set_random_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    opt: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    model.train()
    loss_sum, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        loss_sum += float(loss.item()) * y.shape[0]
        count += y.shape[0]
    return loss_sum / max(count, 1)


def run_training_pipeline(
    d_cfg: DataConfig, t_cfg: TrainConfig
) -> tuple[float, EvaluationMetrics, EvaluationMetrics, bool]:
    set_random_seed(d_cfg.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_l, va_l, te_l, real_cub = create_dataloaders(d_cfg)
    model = SwinCrossAttentionClassifier(
        NUM_BIRD_CLASSES,
        t_cfg.num_queries,
        t_cfg.embed_dim,
        t_cfg.num_heads,
        use_pretrained=t_cfg.use_pretrained,
    ).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=t_cfg.label_smoothing)
    opt = torch.optim.AdamW(
        model.parameters(), lr=t_cfg.learning_rate, weight_decay=t_cfg.weight_decay
    )
    tr_loss = 0.0
    va_m = EvaluationMetrics(0.0, 0.0, 1.0, 0.0)
    for _ in range(t_cfg.epochs):
        tr_loss = train_one_epoch(
            model, tr_l, crit, opt, device, t_cfg.max_batches_per_epoch
        )
        va_m = evaluate_model(model, va_l, crit, device, t_cfg.max_batches_per_epoch)
    te_m = evaluate_model(model, te_l, crit, device, t_cfg.max_batches_per_epoch)
    return tr_loss, va_m, te_m, real_cub


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default="data/CUB_200_2011")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-queries", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--max-batches", type=int, default=None)
    a = p.parse_args()
    tr_loss, va_m, te_m, real_cub = run_training_pipeline(
        DataConfig(
            data_root=Path(a.data_root), batch_size=a.batch_size, random_seed=a.seed
        ),
        TrainConfig(
            a.epochs,
            a.lr,
            num_queries=a.num_queries,
            use_pretrained=a.pretrained,
            max_batches_per_epoch=a.max_batches,
        ),
    )
    print(f"Dataset Mode: {'CUB-200-2011' if real_cub else 'Fallback/Smoke Tensors'}")
    print(f"Train Loss: {tr_loss:.4f}")
    print(
        f"Val Top-1 Acc: {va_m.top1_accuracy:.4f} | Val Error: {va_m.top1_error_rate:.4f} | Val Macro-F1: {va_m.macro_f1:.4f}"
    )
    print(
        f"Test Top-1 Acc: {te_m.top1_accuracy:.4f} | Test Error: {te_m.top1_error_rate:.4f} | Test Macro-F1: {te_m.macro_f1:.4f}"
    )


if __name__ == "__main__":
    main()
