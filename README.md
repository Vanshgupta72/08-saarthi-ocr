# Saarthi OCR — Devanagari Character Classifier

[![CI](https://github.com/Vanshgupta72/08-saarthi-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/08-saarthi-ocr/actions/workflows/ci.yml)

A PyTorch CNN for **single-character image classification** of Devanagari
digits/characters. This is a character classifier, not a full-page OCR engine:
it does not detect text regions, segment lines/words, or reconstruct sentences.

## Key engineering fixes

- The class-to-index mapping is saved inside each checkpoint and reused at
  inference time. No separate hardcoded character list can silently mislabel output.
- Train, validation, test, and prediction use the same grayscale/resize/normalize
  preprocessing pipeline.
- Training uses a deterministic validation split and saves the best checkpoint
  by validation loss; the test set is held out for final evaluation.
- Dataset split/class validation catches missing folders and inconsistent classes.
- Device selection supports CUDA when available and CPU otherwise.
- Prediction reports the checkpoint's character, class index, and softmax confidence.

## Inference and training workflow

```mermaid
flowchart TD
    A[Character image dataset] --> B[ImageFolder class mapping]
    B --> C[Grayscale and resize preprocessing]
    C --> D[Train / validation split]
    D --> E[CNN training]
    E --> F[Best validation-loss checkpoint]
    F --> G[Held-out test evaluation]
    F --> H[Single-character prediction]
    H --> I[Class label and softmax score]
```

The checkpoint stores the class mapping used during training. The workflow classifies one supplied character image; it does not locate or segment text on a page.

## Requirements

- Python 3.10+
- PyTorch and a matching torchvision build
- Pillow

Create and activate a virtual environment first:

**Windows PowerShell**

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a PyTorch/torchvision pair appropriate for your operating system and
CUDA version using the official PyTorch installation selector, then install:

```bash
python -m pip install -r requirements.txt
```

If pip selects an incompatible CPU/CUDA wheel pair, install the matching
PyTorch and torchvision builds from the official PyTorch instructions.

## Dataset layout

The default dataset directory is `data/devnagri/`:

```text
data/
  devnagri/
    train/
      class_1/
        image_001.png
      class_2/
        image_002.png
    test/
      class_1/
      class_2/
```

Each class must be a subfolder. `torchvision.datasets.ImageFolder` sorts
folder names alphabetically; the exact mapping is captured in the checkpoint.
Both splits must contain the same class folders. The training split is further
divided into training and validation subsets (default validation fraction 15%).
Supported formats are those supported by Pillow.

**Important:** use the actual dataset's class-folder names as the source of
truth. Do not assume the original hardcoded 46-character list matches your
dataset. Keep the dataset's source, license, and attribution with your records.

## Train

From the repository root:

```bash
python main.py --train --epochs 10 --batch-size 64 --learning-rate 0.001
```

Optional arguments:

- `--data-dir PATH` — dataset root (default `data/devnagri`)
- `--model-path PATH` — checkpoint output (default `models/devnagri_cnn.pth`)
- `--num-workers N` — data-loader workers (default 0; often safest on Windows)

The best validation-loss checkpoint is saved to `models/devnagri_cnn.pth`.

## Evaluate on held-out test data

```bash
python main.py --evaluate
```

Evaluation refuses to continue if the current dataset's sorted class mapping
differs from the checkpoint mapping.

## Predict one character image

```bash
python main.py --predict "path/to/character.png"
```

Example with custom checkpoint:

```bash
python main.py --predict "path/to/character.png" --model-path "models/devnagri_cnn.pth"
```

The returned confidence is the model's softmax score, not a guarantee that
the prediction is correct or calibrated.

## Run tests

```bash
python -m pip install pytest
python -m pytest -q
```

Tests use generated temporary images and a small model checkpoint; they do
not require the full Devanagari dataset or GPU.

## Project structure

```text
.
├── src/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── engine.py
│   ├── predict.py
│   └── cli.py
├── tests/
├── legacy/
├── data/
├── models/
├── main.py
├── requirements.txt
└── QUALITY_REPORT.md
```

## Scope and limitations

- This is single-character classification, not end-to-end OCR.
- Real accuracy depends on dataset quality, class balance, handwriting/font
  variation, image preprocessing, and evaluation design.
- The uploaded archive did not include the dataset, so no real training or
  dataset-level accuracy claim is made.
- Legacy raw `state_dict` checkpoints do not include class metadata. Retrain
  with this version to create a safe metadata-bearing checkpoint.
