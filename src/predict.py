"""Single-image inference using the exact class mapping saved with the model."""
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

from .config import IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, DEFAULT_MODEL_PATH
from .engine import load_checkpoint


def predict_single(image_path, model_path=DEFAULT_MODEL_PATH):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    model, checkpoint, device = load_checkpoint(model_path)
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((checkpoint["image_size"], checkpoint["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(tuple(checkpoint["mean"]), tuple(checkpoint["std"])),
    ])
    try:
        with Image.open(image_path) as image:
            image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Cannot read image: {image_path}") from exc

    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
        confidence, index = probabilities.max(dim=0)
    classes = checkpoint["classes"]
    return {
        "character": classes[index.item()],
        "class_index": index.item(),
        "confidence": confidence.item(),
    }
