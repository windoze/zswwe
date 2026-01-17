#!/usr/bin/env python3
import argparse
import time
import select
import sys

from src.audio_input import AudioInputStream
from src.failure_logger import FailureLogger
from src.inference import WakeWordDetector
from src.ring_buffer import RingBuffer
from src.sliding_window import SlidingWindowProcessor
from src.smoothing import DetectionSmoother


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-time wake word inference.")
    parser.add_argument("--model-path", default="models/wake_word.tflite", help="TFLite model path.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate.")
    parser.add_argument("--chunk-size", type=int, default=1600, help="Chunk size in samples.")
    parser.add_argument("--interval-ms", type=int, default=100, help="Sliding window interval.")
    parser.add_argument("--threshold", type=float, default=0.8, help="Detection threshold.")
    parser.add_argument("--consecutive", type=int, default=2, help="Consecutive windows required.")
    parser.add_argument("--cooldown", type=int, default=2, help="Cooldown windows after trigger.")
    parser.add_argument("--dry-run", action="store_true", help="Run without microphone input.")
    parser.add_argument("--max-iterations", type=int, default=0, help="Stop after N iterations.")
    parser.add_argument("--stats-interval", type=int, default=50, help="Iterations between stats output.")
    parser.add_argument("--failure-dir", default="failures", help="Directory to store failure audio.")
    args = parser.parse_args()

    buffer = RingBuffer(args.sample_rate)
    smoother = DetectionSmoother(
        threshold=args.threshold, consecutive_required=args.consecutive, cooldown_windows=args.cooldown
    )

    def on_detect(score: float) -> None:
        print(f"WAKE WORD DETECTED! score={score:.3f}")

    logger = FailureLogger(args.failure_dir, sample_rate=args.sample_rate)

    if args.dry_run:
        class DummyDetector:
            def predict(self, features):
                return 0.0

        detector = DummyDetector()
        stream = None
    else:
        detector = WakeWordDetector(args.model_path)
        stream = AudioInputStream(sample_rate=args.sample_rate, chunk_size=args.chunk_size)
        stream.start()

    processor = SlidingWindowProcessor(
        detector,
        buffer,
        smoother,
        sample_rate=args.sample_rate,
        window_interval_ms=args.interval_ms,
        callback=on_detect,
    )

    iterations = 0
    latencies = []
    print("Press 'F' + Enter to log false negative, 'N' + Enter to log false positive.")
    try:
        while True:
            if stream:
                chunk = stream.read()
                if chunk is not None:
                    buffer.push(chunk)
            else:
                import numpy as np

                buffer.push(np.zeros(args.chunk_size, dtype=np.float32))

            start = time.perf_counter()
            processor.process()
            latencies.append(time.perf_counter() - start)
            iterations += 1
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.readline().strip().lower()
                if key == "f":
                    path = logger.log_false_negative(buffer.get())
                    print(f"Saved false negative to {path}")
                elif key == "n":
                    path = logger.log_false_positive(buffer.get())
                    print(f"Saved false positive to {path}")
            if args.stats_interval and iterations % args.stats_interval == 0:
                avg_ms = sum(latencies) / len(latencies) * 1000.0 if latencies else 0.0
                latencies.clear()
                cpu_str = ""
                try:
                    import psutil

                    cpu = psutil.cpu_percent(interval=None)
                    cpu_str = f", cpu={cpu:.1f}%"
                except Exception:
                    cpu_str = ""
                print(f"stats: avg_latency_ms={avg_ms:.2f}{cpu_str}")
            if args.max_iterations and iterations >= args.max_iterations:
                break
            time.sleep(args.interval_ms / 1000.0)
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        if stream:
            stream.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
