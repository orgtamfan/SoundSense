"""Download and extract the ESC-50 dataset (PRD 4.1, 4.3).

Usage:
    python scripts/download_esc50.py

Downloads the dataset as a zip from GitHub (master branch archive),
extracts it, and arranges it as:

    data/raw/ESC-50/audio/*.wav
    data/raw/ESC-50/meta/esc50.csv

The zip itself is deleted after extraction so the raw audio isn't
duplicated inside the repo (PRD 4.3).
"""
import os
import shutil
import sys
import urllib.request
import zipfile

REPO_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
RAW_DIR = os.path.join("data", "raw", "ESC-50")


def download(url: str, dest: str) -> None:
    print(f"Downloading {url} -> {dest}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            sys.stdout.write(f"\r  {pct}% ({downloaded // 1_000_000} MB)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, _progress)
    print()


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    audio_dir = os.path.join(RAW_DIR, "audio")
    meta_dir = os.path.join(RAW_DIR, "meta")

    if os.path.isdir(audio_dir) and os.path.isdir(meta_dir) and os.listdir(audio_dir):
        print(f"ESC-50 already present at {RAW_DIR}, skipping download.")
        return

    tmp_zip = os.path.join("data", "raw", "esc50_master.zip")
    download(REPO_ZIP_URL, tmp_zip)

    print("Extracting...")
    extract_tmp = os.path.join("data", "raw", "_esc50_extract_tmp")
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(extract_tmp)

    extracted_root = os.path.join(extract_tmp, "ESC-50-master")
    os.makedirs(RAW_DIR, exist_ok=True)
    shutil.move(os.path.join(extracted_root, "audio"), audio_dir)
    shutil.move(os.path.join(extracted_root, "meta"), meta_dir)

    shutil.rmtree(extract_tmp, ignore_errors=True)
    os.remove(tmp_zip)

    num_files = len([f for f in os.listdir(audio_dir) if f.endswith(".wav")])
    print(f"Done. {num_files} audio files in {audio_dir}")
    print(f"Metadata at {os.path.join(meta_dir, 'esc50.csv')}")
    print("\nLicense: CC BY-NC. Keep attribution when using/redistributing results.")


if __name__ == "__main__":
    main()
