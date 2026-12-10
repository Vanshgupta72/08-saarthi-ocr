"""Training and evaluation loops."""
from __future__ import annotations

from pathlib import Path
import math
import os
import tempfile

import torch
from torch import nn

from .config import DEFAULT_MODEL_PATH, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD
from .data import create_loaders
from .model import DevnagriCNN


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot run an epoch on an empty data loader.")
    return total_loss / total_samples, total_correct / total_samples


def _save_checkpoint_atomic(checkpoint, save_path: str | Path):
    """Write a checkpoint fully before replacing the previous valid file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{save_path.name}.",
        suffix=".tmp",
        dir=save_path.parent,
    )
    os.close(file_descriptor)

    try:
        torch.save(checkpoint, temporary_path)
        # Same-directory replacement is atomic on supported local filesystems.
        os.replace(temporary_path, save_path)
    except BaseException:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def train_model(data_dir, epochs=10, learning_rate=0.001, batch_size=64,
                num_workers=0, save_path=DEFAULT_MODEL_PATH):
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(float(learning_rate)) or learning_rate <= 0):
        raise ValueError("learning_rate must be a finite positive number.")

    train_loader, val_loader, _, classes = create_loaders(
        data_dir, batch_size=batch_size, num_workers=num_workers
    )
    device = get_device()
    model = DevnagriCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val_loss = float("inf")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint_atomic({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "mean": NORMALIZE_MEAN,
                "std": NORMALIZE_STD,
                "architecture": "DevnagriCNN-v2",
            }, save_path)

    print(f"Best validation checkpoint saved to: {save_path}")
    return save_path


def load_checkpoint(model_path, device=None):
    device = device or get_device()
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Train the model first.")

    # weights_only prevents arbitrary Python object deserialization from checkpoints.
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    required = {"model_state_dict", "classes", "image_size", "mean", "std"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(
            "Unsupported checkpoint format. Retrain using this project version; "
            "legacy raw state_dict files do not contain the required class mapping."
        )
    classes = checkpoint["classes"]
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(name, str) or not name.strip() for name in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("Checkpoint has invalid or duplicate class metadata.")

    image_size = checkpoint["image_size"]
    if (isinstance(image_size, bool) or not isinstance(image_size, int)
            or not 1 <= image_size <= 1024):
        raise ValueError("Checkpoint has invalid image-size metadata.")

    normalized_metadata = {}
    for key in ("mean", "std"):
        values = checkpoint[key]
        if not isinstance(values, (list, tuple)) or len(values) != 1:
            raise ValueError(f"Checkpoint has invalid {key} metadata.")
        value = values[0]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Checkpoint has invalid {key} metadata.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Checkpoint has invalid {key} metadata.")
        normalized_metadata[key] = float(value)

    if normalized_metadata["std"] <= 0:
        raise ValueError("Checkpoint standard deviation must be positive.")

    model = DevnagriCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, device


def evaluate_model(data_dir, model_path=DEFAULT_MODEL_PATH, batch_size=64, num_workers=0):
    _, _, test_loader, classes = create_loaders(
        data_dir, batch_size=batch_size, num_workers=num_workers
    )
    model, checkpoint, device = load_checkpoint(model_path)
    if classes != checkpoint["classes"]:
        raise ValueError("Dataset class order differs from the model checkpoint. Refusing misleading evaluation.")
    criterion = nn.CrossEntropyLoss()
    loss, accuracy = run_epoch(model, test_loader, criterion, device)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    return {"loss": loss, "accuracy": accuracy}
