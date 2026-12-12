from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_BIRD_CLASSES = 200


@dataclass
class DataConfig:
    data_root: Path = Path("data/CUB_200_2011")
    image_size: int = 224
    batch_size: int = 16
    validation_fraction: float = 0.10
    random_seed: int = 42
    num_workers: int = 0
    synthetic_samples: int = 64


def build_transforms(
    image_size: int = 224, is_training: bool = False
) -> transforms.Compose:
    if is_training:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(0.25),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class Cub200Dataset(Dataset):
    def __init__(
        self, samples: list[tuple[Path, int]], transform: transforms.Compose
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        p, y = self.samples[idx]
        with Image.open(p) as im:
            return self.transform(im.convert("RGB")), y


def has_cub200_dataset(root: Path) -> bool:
    return (
        (root / "images.txt").exists()
        and (root / "train_test_split.txt").exists()
        and (root / "image_class_labels.txt").exists()
        and (root / "images").exists()
    )


def _load_cub(root: Path) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    paths = {
        l.split()[0]: Path(l.split()[1])
        for l in (root / "images.txt").read_text(encoding="utf-8").splitlines()
        if len(l.split()) >= 2
    }
    splits = {
        l.split()[0]: int(l.split()[1])
        for l in (root / "train_test_split.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if len(l.split()) >= 2
    }
    labels = {
        l.split()[0]: int(l.split()[1]) - 1
        for l in (root / "image_class_labels.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if len(l.split()) >= 2
    }
    tr, te = [], []
    for k, rp in paths.items():
        if k in splits and k in labels:
            (tr if splits[k] == 1 else te).append((root / "images" / rp, labels[k]))
    return tr, te


def create_dataloaders(
    cfg: DataConfig,
) -> tuple[DataLoader, DataLoader, DataLoader, bool]:
    if has_cub200_dataset(cfg.data_root):
        tr_all, te_all = _load_cub(cfg.data_root)
        idx = torch.randperm(
            len(tr_all), generator=torch.Generator().manual_seed(cfg.random_seed)
        ).tolist()
        v_n = max(1, int(len(idx) * cfg.validation_fraction))
        v_set = set(idx[:v_n])
        tr_s = [s for i, s in enumerate(tr_all) if i not in v_set]
        va_s = [s for i, s in enumerate(tr_all) if i in v_set]
        return (
            DataLoader(
                Cub200Dataset(tr_s, build_transforms(cfg.image_size, True)),
                cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
            ),
            DataLoader(
                Cub200Dataset(va_s, build_transforms(cfg.image_size, False)),
                cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
            ),
            DataLoader(
                Cub200Dataset(te_all, build_transforms(cfg.image_size, False)),
                cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
            ),
            True,
        )
    rng = np.random.default_rng(cfg.random_seed)
    n = max(cfg.synthetic_samples, 12)
    x = rng.normal(0.0, 1.0, (n, 3, cfg.image_size, cfg.image_size)).astype(np.float32)
    y = rng.integers(0, NUM_BIRD_CLASSES, (n,), dtype=np.int64)
    a, b = int(n * 0.7), min(max(int(n * 0.7) + 1, int(n * 0.85)), n - 1)
    bs = min(cfg.batch_size, 8)
    return (
        DataLoader(
            TensorDataset(torch.from_numpy(x[:a]), torch.from_numpy(y[:a])),
            bs,
            shuffle=True,
        ),
        DataLoader(
            TensorDataset(torch.from_numpy(x[a:b]), torch.from_numpy(y[a:b])),
            bs,
            shuffle=False,
        ),
        DataLoader(
            TensorDataset(torch.from_numpy(x[b:]), torch.from_numpy(y[b:])),
            bs,
            shuffle=False,
        ),
        False,
    )
