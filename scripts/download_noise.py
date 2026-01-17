#!/usr/bin/env python3
import argparse
import os
import tarfile
import urllib.request
from typing import Optional


DEFAULT_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def extract_background_noise_stream(url: str, output_dir: str, limit: Optional[int]) -> int:
    extracted = 0
    os.makedirs(output_dir, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                if "_background_noise_" not in member.name:
                    continue
                if not member.name.lower().endswith(".wav"):
                    continue
                file_obj = tar.extractfile(member)
                if file_obj is None:
                    continue
                target_path = os.path.join(output_dir, os.path.basename(member.name))
                with open(target_path, "wb") as out_file:
                    out_file.write(file_obj.read())
                extracted += 1
                if limit is not None and extracted >= limit:
                    break
    if extracted == 0:
        raise RuntimeError("No background noise WAV files found in archive.")
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Download background noise data.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Source URL for speech commands archive.")
    parser.add_argument("--output-dir", default="data/noise", help="Output directory for noise WAVs.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of WAVs to extract.")
    args = parser.parse_args()

    print(f"Streaming from {args.url}...")
    extracted = extract_background_noise_stream(args.url, args.output_dir, args.limit)
    print(f"Extracted {extracted} noise files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
