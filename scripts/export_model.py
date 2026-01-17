#!/usr/bin/env python3
import argparse
from pathlib import Path

from src.data_pipeline import create_dataset
from src.export import convert_to_tflite, validate_tflite


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Keras model to TFLite.")
    parser.add_argument("--model-path", default="models/wake_word.keras", help="Keras model path.")
    parser.add_argument("--output-dir", default="models", help="Output directory for TFLite files.")
    parser.add_argument("--data-dir", default=None, help="Dataset directory for validation.")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    float_path = output_dir / "wake_word.tflite"
    quant_path = output_dir / "wake_word_quant.tflite"

    convert_to_tflite(model_path, float_path, quantize=False)
    convert_to_tflite(model_path, quant_path, quantize=True)

    if args.data_dir:
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path)
        test_ds = create_dataset(args.data_dir, batch_size=1, shuffle=False, subset="test")
        samples = [features.numpy() for features, _ in test_ds.take(5)]
        float_report = validate_tflite(float_path, model, samples)
        quant_report = validate_tflite(quant_path, model, samples)
        print(f"Float TFLite diff: {float_report}")
        print(f"Quant TFLite diff: {quant_report}")
    else:
        print("Validation skipped (no data-dir provided).")

    print(f"Exported: {float_path}, {quant_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
