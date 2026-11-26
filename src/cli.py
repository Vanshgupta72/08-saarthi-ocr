"""CLI entry point."""
import argparse
import sys

from .config import DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH
from .engine import train_model, evaluate_model
from .predict import predict_single


def build_parser():
    parser = argparse.ArgumentParser(description="Saarthi OCR: Devanagari single-character classifier.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help="Dataset root containing train/ and test/ class folders.")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH),
                        help="Checkpoint path (default: models/devnagri_cnn.pth).")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--train", action="store_true", help="Train the CNN.")
    actions.add_argument("--evaluate", action="store_true", help="Evaluate on the held-out test split.")
    actions.add_argument("--predict", metavar="IMAGE", help="Classify one image.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.train:
            train_model(args.data_dir, args.epochs, args.learning_rate,
                        args.batch_size, args.num_workers, args.model_path)
        elif args.evaluate:
            evaluate_model(args.data_dir, args.model_path, args.batch_size, args.num_workers)
        else:
            result = predict_single(args.predict, args.model_path)
            print(f"Predicted: {result['character']}")
            print(f"Class index: {result['class_index']}")
            print(f"Model confidence: {result['confidence']:.2%}")
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
