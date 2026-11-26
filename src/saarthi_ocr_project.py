"""Backward-compatible entry point for the original script path."""
try:
    from .cli import main
except ImportError:  # Supports: python src/saarthi_ocr_project.py from repository root.
    from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
