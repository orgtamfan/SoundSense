"""ESC-50 dataset loading, validation, and fold-based PyTorch Dataset.

PRD section 4.4 (data validation) and 5.4 (5-fold protocol) are implemented
here: the official esc50.csv `fold` column (1-5) is the single source of
truth for splits, so train/val/test partitions are reproducible and never
leak across folds.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.data.augmentation import apply_waveform_augmentation
from src.data.preprocessing import PreprocessConfig, preprocess_array


class DatasetValidationError(Exception):
    pass


def load_esc50_metadata(meta_csv: str) -> pd.DataFrame:
    if not os.path.isfile(meta_csv):
        raise DatasetValidationError(
            f"ESC-50 metadata not found at '{meta_csv}'. Run "
            f"scripts/download_esc50.py first (see data/README.md)."
        )
    df = pd.read_csv(meta_csv)
    required_cols = {"filename", "fold", "target", "category", "esc10"}
    missing = required_cols - set(df.columns)
    if missing:
        raise DatasetValidationError(f"esc50.csv is missing columns: {missing}")
    return df


def validate_esc50(audio_dir: str, meta_df: pd.DataFrame) -> None:
    """PRD 4.4: verify metadata completeness, file integrity, class balance,
    label mapping, and fold integrity. Raises DatasetValidationError on any
    violation instead of silently accepting a broken dataset.
    """
    errors = []

    if len(meta_df) != 2000:
        errors.append(f"Expected 2000 metadata rows, found {len(meta_df)}.")

    num_classes = meta_df["target"].nunique()
    if num_classes != 50:
        errors.append(f"Expected 50 classes, found {num_classes}.")

    # Each class should have exactly 40 samples
    counts = meta_df.groupby("target").size()
    bad_classes = counts[counts != 40]
    if len(bad_classes):
        errors.append(f"Classes with unexpected sample counts: {bad_classes.to_dict()}")

    # Folds must be exactly {1,2,3,4,5}
    folds = set(meta_df["fold"].unique().tolist())
    if folds != {1, 2, 3, 4, 5}:
        errors.append(f"Expected folds {{1,2,3,4,5}}, found {folds}.")

    # Label mapping must be 1:1 (target <-> category)
    mapping = meta_df.groupby("target")["category"].nunique()
    if (mapping != 1).any():
        errors.append("Some 'target' values map to more than one 'category' label.")

    # Check every file exists and is decodable; catch duplicate filenames
    if meta_df["filename"].duplicated().any():
        dupes = meta_df[meta_df["filename"].duplicated()]["filename"].tolist()
        errors.append(f"Duplicate filenames in metadata (would cross folds): {dupes}")

    missing_files = []
    corrupt_files = []
    for fname in meta_df["filename"]:
        path = os.path.join(audio_dir, fname)
        if not os.path.isfile(path):
            missing_files.append(fname)
            continue
        try:
            info = sf.info(path)
            if info.frames == 0:
                corrupt_files.append(fname)
        except Exception:
            corrupt_files.append(fname)

    if missing_files:
        errors.append(f"{len(missing_files)} audio files missing, e.g. {missing_files[:5]}")
    if corrupt_files:
        errors.append(f"{len(corrupt_files)} audio files failed to decode, e.g. {corrupt_files[:5]}")

    if errors:
        raise DatasetValidationError(
            "ESC-50 validation failed:\n- " + "\n- ".join(errors)
        )


def class_mapping(meta_df: pd.DataFrame) -> dict:
    """target(int 0-49) -> category(str) mapping, sorted by target id."""
    pairs = meta_df[["target", "category"]].drop_duplicates().sort_values("target")
    return dict(zip(pairs["target"], pairs["category"]))


def make_fold_split(
    meta_df: pd.DataFrame, test_fold: int, val_fold: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """PRD 5.4: 3 folds train / 1 fold val / 1 fold test, rotated across 5 runs."""
    if test_fold == val_fold:
        raise ValueError("test_fold and val_fold must differ.")
    train_df = meta_df[~meta_df["fold"].isin([test_fold, val_fold])]
    val_df = meta_df[meta_df["fold"] == val_fold]
    test_df = meta_df[meta_df["fold"] == test_fold]
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def iter_cv_folds(folds=(1, 2, 3, 4, 5)):
    """Yield (test_fold, val_fold) pairs for the 5 rotations (PRD 5.4):
    test fold rotates through all 5; val fold is the next one in sequence.
    """
    folds = list(folds)
    n = len(folds)
    for i in range(n):
        test_fold = folds[i]
        val_fold = folds[(i + 1) % n]
        yield test_fold, val_fold


@dataclass
class ESC50SampleConfig:
    sample_rate: int = 32000
    window_seconds: float = 5.0
    stride_seconds: float = 2.5
    augment: bool = False
    augmentation_cfg: Optional[dict] = None


class ESC50Dataset(Dataset):
    """Each ESC-50 clip is natively 5s, so one window == one sample.
    Augmentation (waveform-level) is applied only when `augment=True`.
    """

    def __init__(
        self,
        audio_dir: str,
        meta_df: pd.DataFrame,
        label_to_idx: dict,
        config: Optional[ESC50SampleConfig] = None,
    ):
        self.audio_dir = audio_dir
        self.meta_df = meta_df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.config = config or ESC50SampleConfig()

    def __len__(self) -> int:
        return len(self.meta_df)

    def __getitem__(self, idx: int):
        row = self.meta_df.iloc[idx]
        path = os.path.join(self.audio_dir, row["filename"])
        waveform, sr = sf.read(path, dtype="float32")

        preprocess_cfg = PreprocessConfig(
            sample_rate=self.config.sample_rate,
            window_seconds=self.config.window_seconds,
            stride_seconds=self.config.stride_seconds,
            normalize=True,
        )
        windows = preprocess_array(waveform, sr, preprocess_cfg, skip_duration_check=True)
        window = windows[0]  # ESC-50 clips are exactly 5s -> exactly one window

        if self.config.augment:
            window = apply_waveform_augmentation(window, self.config.augmentation_cfg or {})

        label = self.label_to_idx[row["target"]]
        return torch.from_numpy(window).float(), label, row["filename"]
