from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from src.cross_attention import CrossAttentionFeatureSelectionModule
from src.data_pipeline import (
    NUM_BIRD_CLASSES,
    DataConfig,
    build_transforms,
    create_dataloaders,
)
from src.evaluate import compute_classification_metrics
from src.model import SwinCrossAttentionClassifier
from src.train import TrainConfig, run_training_pipeline


def test_preprocess_and_dataloader_shapes() -> None:
    img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8), mode="RGB")
    assert build_transforms(224, True)(img).shape == (3, 224, 224)
    assert build_transforms(224, False)(img).shape == (3, 224, 224)
    tr_l, va_l, te_l, _ = create_dataloaders(
        DataConfig(image_size=224, batch_size=4, random_seed=42, synthetic_samples=24)
    )
    x, y = next(iter(tr_l))
    assert x.shape[1:] == (3, 224, 224) and y.ndim == 1
    assert len(va_l.dataset) > 0 and len(te_l.dataset) > 0


def test_cross_attention_and_classifier_forward() -> None:
    attn = CrossAttentionFeatureSelectionModule(768, 512, 4, 8)
    assert attn(torch.randn(2, 768, 7, 7)).shape == (2, 512 + 4 * 512)
    model = SwinCrossAttentionClassifier(
        NUM_BIRD_CLASSES, 4, 512, 8, use_pretrained=False
    )
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, NUM_BIRD_CLASSES)


def test_postprocess_and_metrics() -> None:
    t = np.array([0, 1, 2, 3], dtype=np.int64)
    l = np.array(
        [
            [5.0, 0.1, 0.2, 0.0],
            [0.1, 4.5, 0.2, 0.1],
            [0.0, 0.2, 4.8, 0.1],
            [0.2, 0.1, 0.0, 5.1],
        ],
        dtype=np.float32,
    )
    m = compute_classification_metrics(0.25, t, l)
    assert (
        np.isclose(m.top1_accuracy, 1.0)
        and np.isclose(m.top1_error_rate, 0.0)
        and np.isclose(m.macro_f1, 1.0)
    )


def test_smoke_single_epoch_training() -> None:
    tr_loss, va_m, te_m, _ = run_training_pipeline(
        DataConfig(image_size=224, batch_size=4, random_seed=42, synthetic_samples=20),
        TrainConfig(
            1, 1e-3, num_queries=4, use_pretrained=False, max_batches_per_epoch=2
        ),
    )
    assert (
        isinstance(tr_loss, float)
        and 0.0 <= va_m.top1_error_rate <= 1.0
        and 0.0 <= te_m.top1_error_rate <= 1.0
    )
