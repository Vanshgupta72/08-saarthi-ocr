# Contributing

Contributions that improve model correctness, reproducibility, documentation, and tests are welcome.

## Development checks

1. Create and activate a Python virtual environment.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Run tests: `python -m pytest -q`.

## Pull requests

- Explain the change and the data/model assumptions behind it.
- Add tests for preprocessing, inference, checkpoint validation, or failure cases as appropriate.
- Do not commit private datasets, trained weights, credentials, or personal images.
- Update documentation when supported inputs, model outputs, or limitations change.
- Report whether validation used a real dataset and hardware or only synthetic/unit-test inputs.

The documented scope is character-level Devanagari classification, not full-page OCR. Keep claims aligned with validated behaviour.
