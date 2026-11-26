# Engineering Quality Report

## Original project review
The archive contained one PyTorch script, a minimal README, requirements, and
empty data placeholder. The script defined a CNN, loaded ImageFolder train/test
folders, trained, evaluated, and predicted a single image.

## Critical issue fixed
Training used `train.classes` (alphabetically sorted ImageFolder folders), but
prediction defaulted to a separate hardcoded `CLASS_NAMES` list. These lists
can have different ordering or content, making output labels incorrect even
when the predicted class index is correct. The new checkpoint stores the
authoritative class list and inference reads it from that checkpoint.

## Changes
- Modularized configuration, data loading, model, training/evaluation, inference,
  and CLI.
- Added class-folder consistency checks and actionable missing/empty dataset errors.
- Added deterministic train/validation split; test set remains held out.
- Saves the best validation-loss checkpoint with class mapping and preprocessing
  metadata.
- Reuses the same preprocessing metadata for prediction.
- Added CPU/CUDA device selection, batch-size/epoch validation, and prediction
  confidence reporting.
- Preserved the original script at `legacy/saarthi_ocr_project_original.py`.
- Added tests, README, dependency bounds, `.gitignore`, and model placeholder.

## Verification performed
- Python syntax compilation.
- Unit tests using generated temporary images.
- CNN forward-pass shape test.
- Checkpoint save/load and class-order preservation test.
- Single-image inference test with a synthetic checkpoint.
- CLI help, clean archive extraction, and ZIP integrity.

## Not verified
- The uploaded archive did not include the Devanagari dataset.
- Full training, convergence, real test accuracy, and generalization are not
  verified.
- No GPU-specific performance or CUDA training was benchmarked.
- No OCR page/line segmentation or text reconstruction is implemented.
