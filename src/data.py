"""Dataset discovery, validation, transforms, and deterministic loaders."""
from __future__ import annotations

from pathlib import Path
import math

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from .config import IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, RANDOM_SEED


def build_transform():
    """Use one canonical preprocessing pipeline for train, evaluation, and inference."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def load_datasets(data_dir: str | Path):
    """Load ImageFolder train/test splits and enforce identical class mappings."""
    data_dir = Path(data_dir)
    train_dir, test_dir = data_dir / "train", data_dir / "test"
    for split_dir in (train_dir, test_dir):
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split not found: {split_dir}. Expected train/<class>/ and test/<class>/."
            )

    transform = build_transform()
    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
    if not train_dataset.classes:
        raise ValueError("No class folders found in the training dataset.")
    if train_dataset.classes != test_dataset.classes:
        missing_test = sorted(set(train_dataset.classes) - set(test_dataset.classes))
        extra_test = sorted(set(test_dataset.classes) - set(train_dataset.classes))
        raise ValueError(
            "Train/test class folders do not match. "
            f"Missing in test: {missing_test}; extra in test: {extra_test}."
        )
    if len(train_dataset) < 2:
        raise ValueError("At least two training images are required to create train/validation splits.")
    if len(test_dataset) == 0:
        raise ValueError("The test dataset contains no supported images.")
    return train_dataset, test_dataset


def create_loaders(data_dir: str | Path, batch_size: int = 64, num_workers: int = 0,
                   validation_fraction: float = 0.15):
    # Validate types as well as ranges before constructing DataLoaders.
    # bool is an int subclass in Python, but is not a meaningful batch size.
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(float(validation_fraction))
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be a finite number between 0 and 1.")

    train_dataset, test_dataset = load_datasets(data_dir)
    val_size = max(1, int(round(len(train_dataset) * validation_fraction)))
    train_size = len(train_dataset) - val_size
    if train_size < 1:
        raise ValueError("Training split is too small for the requested validation fraction.")

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_dataset.classes
