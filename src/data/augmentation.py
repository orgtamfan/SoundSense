"""Waveform- and spectrogram-level augmentation (PRD 5.3).

Applied to TRAINING data only. Validation/test audio must bypass this module
entirely (enforced by the caller, not here).
"""
from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch
import torchaudio


def random_time_shift(waveform: np.ndarray, max_frac: float = 0.2) -> np.ndarray:
    n = len(waveform)
    max_shift = int(n * max_frac)
    if max_shift <= 0:
        return waveform
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return waveform
    out = np.zeros_like(waveform)
    if shift > 0:
        out[shift:] = waveform[:-shift]
    else:
        out[:shift] = waveform[-shift:]
    return out


def random_gain(waveform: np.ndarray, db_range=(-6, 6)) -> np.ndarray:
    gain_db = random.uniform(*db_range)
    factor = 10 ** (gain_db / 20)
    out = waveform * factor
    return np.clip(out, -1.0, 1.0)


def add_background_noise(
    waveform: np.ndarray, snr_db_range=(5, 20), noise: Optional[np.ndarray] = None
) -> np.ndarray:
    """Add Gaussian noise (or a provided noise clip) at a random SNR."""
    if noise is None:
        noise = np.random.randn(len(waveform)).astype(np.float32)
    else:
        if len(noise) < len(waveform):
            reps = int(np.ceil(len(waveform) / len(noise)))
            noise = np.tile(noise, reps)
        noise = noise[: len(waveform)]

    signal_power = np.mean(waveform ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    snr_db = random.uniform(*snr_db_range)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)
    return waveform + noise * scale


def apply_waveform_augmentation(waveform: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply the enabled waveform-level augmentations from a config dict."""
    waveform = random_time_shift(waveform, cfg.get("time_shift_max_frac", 0.2))
    waveform = random_gain(waveform, tuple(cfg.get("gain_db_range", (-6, 6))))
    if random.random() < cfg.get("background_noise_prob", 0.3):
        waveform = add_background_noise(
            waveform, tuple(cfg.get("background_noise_snr_db_range", (5, 20)))
        )
    return waveform.astype(np.float32)


class SpecAugment(torch.nn.Module):
    """Time/frequency masking applied to the log-Mel spectrogram (training only)."""

    def __init__(
        self,
        time_mask_param: int = 24,
        freq_mask_param: int = 8,
        num_time_masks: int = 2,
        num_freq_masks: int = 2,
    ):
        super().__init__()
        self.time_masks = torch.nn.ModuleList(
            [torchaudio.transforms.TimeMasking(time_mask_param) for _ in range(num_time_masks)]
        )
        self.freq_masks = torch.nn.ModuleList(
            [torchaudio.transforms.FrequencyMasking(freq_mask_param) for _ in range(num_freq_masks)]
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        for m in self.time_masks:
            spec = m(spec)
        for m in self.freq_masks:
            spec = m(spec)
        return spec


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """Standard mixup. y must be one-hot/float; returns (mixed_x, mixed_y)."""
    if alpha <= 0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    mixed_y = lam * y + (1 - lam) * y[idx]
    return mixed_x, mixed_y
