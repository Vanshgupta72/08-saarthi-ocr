from datetime import datetime
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.model import DevnagriCNN
from src.data import create_loaders, load_datasets
from src.engine import _save_checkpoint_atomic, load_checkpoint
from src.predict import predict_single


def _make_split(root: Path, split: str, classes=("अ", "आ"), count=2):
    for class_name in classes:
        folder = root / split / class_name
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            Image.new("L", (24, 24), color=(index + 1) * 50).save(folder / f"{index}.png")


def test_model_output_shape_and_forward():
    model = DevnagriCNN(num_classes=46)
    output = model(torch.randn(3, 1, 32, 32))
    assert output.shape == (3, 46)


def test_train_test_imagefolder_loads_and_class_mapping_matches(tmp_path):
    _make_split(tmp_path, "train")
    _make_split(tmp_path, "test")
    train, test = load_datasets(tmp_path)
    assert train.classes == test.classes == ["अ", "आ"]
    assert len(train) == len(test) == 4


def test_mismatched_class_folders_rejected(tmp_path):
    _make_split(tmp_path, "train", classes=("अ", "आ"))
    _make_split(tmp_path, "test", classes=("अ", "इ"))
    with pytest.raises(ValueError, match="do not match"):
        load_datasets(tmp_path)


def test_missing_split_rejected(tmp_path):
    (tmp_path / "train").mkdir()
    with pytest.raises(FileNotFoundError):
        load_datasets(tmp_path)


def test_checkpoint_roundtrip_preserves_class_order(tmp_path):
    path = tmp_path / "model.pth"
    model = DevnagriCNN(2)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["आ", "अ"],
        "image_size": 32,
        "mean": (0.5,),
        "std": (0.5,),
    }, path)
    loaded, checkpoint, device = load_checkpoint(path, torch.device("cpu"))
    assert checkpoint["classes"] == ["आ", "अ"]
    assert loaded.training is False


def test_atomic_checkpoint_save_writes_loadable_file(tmp_path):
    path = tmp_path / "nested" / "model.pth"
    payload = {"classes": ["अ", "आ"], "epoch": 3}

    _save_checkpoint_atomic(payload, path)

    assert torch.load(path, weights_only=True) == payload
    assert list(path.parent.glob(".model.pth.*.tmp")) == []


def test_failed_checkpoint_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "model.pth"
    path.write_bytes(b"previous-valid-checkpoint")

    def fail_save(*args, **kwargs):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr("src.engine.torch.save", fail_save)

    with pytest.raises(OSError, match="simulated disk write failure"):
        _save_checkpoint_atomic({"epoch": 4}, path)

    assert path.read_bytes() == b"previous-valid-checkpoint"
    assert list(tmp_path.glob(".model.pth.*.tmp")) == []


def test_prediction_uses_checkpoint_classes(tmp_path):
    model_path = tmp_path / "model.pth"
    image_path = tmp_path / "sample.png"
    model = DevnagriCNN(2)
    # Force class index 0 to win, proving inference uses checkpoint metadata.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[-1].bias[0] = 5.0
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["विशेष-अ", "विशेष-आ"],
        "image_size": 32,
        "mean": (0.5,),
        "std": (0.5,),
    }, model_path)
    Image.new("RGB", (40, 40), "white").save(image_path)
    result = predict_single(image_path, model_path)
    assert result["character"] == "विशेष-अ"
    assert result["class_index"] == 0
    assert 0 <= result["confidence"] <= 1


def test_missing_checkpoint_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train the model first"):
        load_checkpoint(tmp_path / "missing.pth", torch.device("cpu"))


@pytest.mark.parametrize("bad_learning_rate", [float("nan"), float("inf"), 0, -0.1, True])
def test_train_rejects_invalid_learning_rate_before_dataset_access(tmp_path, bad_learning_rate):
    from src.engine import train_model

    with pytest.raises(ValueError, match="finite positive"):
        train_model(tmp_path / "missing-data", learning_rate=bad_learning_rate)


def test_checkpoint_rejects_invalid_normalization_metadata(tmp_path):
    path = tmp_path / "invalid-model.pth"
    model = DevnagriCNN(2)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["अ", "आ"],
        "image_size": 32,
        "mean": (0.5,),
        "std": (float("nan"),),
    }, path)
    with pytest.raises(ValueError, match="invalid std metadata"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("bad_std", [None, "not-a-number", True])
def test_checkpoint_rejects_malformed_normalization_metadata(tmp_path, bad_std):
    path = tmp_path / "invalid-metadata.pth"
    model = DevnagriCNN(2)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["अ", "आ"],
        "image_size": 32,
        "mean": (0.5,),
        "std": (bad_std,),
    }, path)
    with pytest.raises(ValueError, match="invalid std metadata"):
        load_checkpoint(path, torch.device("cpu"))


def test_checkpoint_requires_at_least_two_classes(tmp_path):
    path = tmp_path / "one-class.pth"
    model = DevnagriCNN(1)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["अ"],
        "image_size": 32,
        "mean": (0.5,),
        "std": (0.5,),
    }, path)
    with pytest.raises(ValueError, match="class metadata"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("bad_image_size", [0, -1, 1025, True, 32.0])
def test_checkpoint_rejects_invalid_image_size_metadata(tmp_path, bad_image_size):
    path = tmp_path / "invalid-size.pth"
    model = DevnagriCNN(2)
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": ["अ", "आ"],
        "image_size": bad_image_size,
        "mean": (0.5,),
        "std": (0.5,),
    }, path)
    with pytest.raises(ValueError, match="image-size metadata"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": True}, "batch_size must be a positive integer"),
        ({"batch_size": 1.5}, "batch_size must be a positive integer"),
        ({"batch_size": 0}, "batch_size must be a positive integer"),
        ({"num_workers": True}, "num_workers must be a non-negative integer"),
        ({"num_workers": 1.5}, "num_workers must be a non-negative integer"),
        ({"num_workers": -1}, "num_workers must be a non-negative integer"),
        ({"validation_fraction": float("nan")}, "validation_fraction must be a finite number"),
        ({"validation_fraction": float("inf")}, "validation_fraction must be a finite number"),
        ({"validation_fraction": True}, "validation_fraction must be a finite number"),
    ],
)
def test_create_loaders_rejects_invalid_parameters_before_dataset_access(
    tmp_path, kwargs, message
):
    with pytest.raises(ValueError, match=message):
        create_loaders(tmp_path / "missing-dataset", **kwargs)
