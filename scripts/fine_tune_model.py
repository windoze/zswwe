#!/usr/bin/env python3
import argparse
from pathlib import Path

from src.fine_tuning import create_fine_tuning_dataset, prepare_for_fine_tuning


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune model on failure samples.")
    parser.add_argument("--model-path", required=True, help="Path to base Keras model.")
    parser.add_argument("--failures-dir", default="failures", help="Directory of failure samples.")
    parser.add_argument(
        "--synthetic-dir", default="dataset/train", help="Synthetic data directory for regularization."
    )
    parser.add_argument("--output-dir", default="models", help="Output directory.")
    parser.add_argument("--epochs", type=int, default=5, help="Fine-tuning epochs.")
    parser.add_argument("--freeze-layers", type=int, default=5, help="Number of layers to freeze.")
    args = parser.parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model_path)
    model = prepare_for_fine_tuning(model, freeze_layers=args.freeze_layers)

    ds = create_fine_tuning_dataset(args.failures_dir, args.synthetic_dir, batch_size=8)
    history = model.fit(ds, epochs=args.epochs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "fine_tuned.keras"
    model.save(output_path)
    print(f"Saved fine-tuned model to {output_path}")
    print(f"Final loss: {history.history['loss'][-1]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
