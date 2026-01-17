#!/usr/bin/env python3
import argparse
from pathlib import Path

from src.config import ModelConfig, load_config
from src.data_pipeline import create_dataset
from src.model import create_ds_cnn_model
from src.training import evaluate_hard_negatives, train_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train DS-CNN wake word model.")
    parser.add_argument("--config", help="Path to config JSON/YAML.", default=None)
    parser.add_argument("--data-dir", default="dataset", help="Dataset directory.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--output-dir", default="models", help="Output directory.")
    parser.add_argument(
        "--hard-negatives-dir",
        default="data/augmented/hard_negatives",
        help="Directory for hard negative evaluation.",
    )
    args = parser.parse_args()

    config = load_config(args.config) if args.config else ModelConfig()

    train_ds = create_dataset(args.data_dir, batch_size=args.batch_size, subset="train")
    val_ds = create_dataset(args.data_dir, batch_size=args.batch_size, subset="val")
    test_ds = create_dataset(args.data_dir, batch_size=args.batch_size, subset="test")

    model = create_ds_cnn_model(
        input_shape=config.input_shape,
        num_classes=config.num_classes,
        base_filters=config.base_filters,
        num_blocks=config.num_blocks,
        dropout_rate=config.dropout_rate,
    )

    history = train_model(
        model,
        train_ds,
        val_ds,
        config=config,
        epochs=args.epochs,
        output_dir=args.output_dir,
        run_name="wake_word",
    )
    print("Training complete.")
    print(f"Final loss: {history.history['loss'][-1]:.4f}")

    test_metrics = model.evaluate(test_ds, verbose=0)
    print(f"Test metrics: {test_metrics}")

    try:
        report = evaluate_hard_negatives(model, Path(args.hard_negatives_dir))
        print(f"Hard negative FPR: {report['fpr']:.3f}")
    except Exception as exc:
        print(f"Hard negative evaluation skipped: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
