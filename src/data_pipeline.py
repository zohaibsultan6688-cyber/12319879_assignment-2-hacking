from dataclasses import dataclass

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
) -> tuple[np.ndarray, np.ndarray]:
    features, targets = make_classification(
        n_samples=number_of_samples,
        n_features=number_of_features,
        n_informative=max(2, int(number_of_features * 0.6)),
        n_redundant=max(1, int(number_of_features * 0.2)),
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
        features,
        targets,
        test_size=holdout_fraction,
        stratify=targets,
        random_state=random_seed,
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
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    noise = rng.normal(0.0, noise_standard_deviation, size=train_features.shape).astype(
        np.float32
    )
    return np.vstack([train_features, train_features + noise]), np.concatenate(
        [train_targets, train_targets]
    )
