"""Shared project configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "devnagri"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "devnagri_cnn.pth"
IMAGE_SIZE = 32
NORMALIZE_MEAN = (0.5,)
NORMALIZE_STD = (0.5,)
RANDOM_SEED = 42
