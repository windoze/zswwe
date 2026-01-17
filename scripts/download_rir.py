#!/usr/bin/env python3
import argparse
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile


DEFAULT_URL = "https://mcdermottlab.mit.edu/Reverb/IR_Survey.zip"


def download_file(url: str, dest_path: str) -> None:
    with urllib.request.urlopen(url) as response, open(dest_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)


def extract_wavs(archive_path: str, output_dir: str) -> int:
    extracted = 0
    os.makedirs(output_dir, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(".wav"):
                    target_path = os.path.join(output_dir, os.path.basename(info.filename))
                    with zf.open(info) as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
        return extracted

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith(".wav"):
                    file_obj = tf.extractfile(member)
                    if file_obj is None:
                        continue
                    target_path = os.path.join(output_dir, os.path.basename(member.name))
                    with open(target_path, "wb") as dst:
                        dst.write(file_obj.read())
                    extracted += 1
        return extracted

    raise RuntimeError(f"Unsupported archive format: {archive_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RIR dataset.")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL to RIR dataset archive.")
    parser.add_argument("--output-dir", default="data/rir", help="Output directory for RIR WAVs.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = os.path.join(tmpdir, os.path.basename(args.url))
        print(f"Downloading {args.url}...")
        download_file(args.url, archive_path)
        extracted = extract_wavs(archive_path, args.output_dir)
        print(f"Extracted {extracted} RIR files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
