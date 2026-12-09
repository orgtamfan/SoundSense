"""Log-Mel spectrogram feature extraction, shared by both models.

Uses torchaudio so the exact same transform can run on GPU during training
and on CPU in the FastAPI backend.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class LogMelSpectrogram(nn.Module):
    """Waveform (B, T) -> log-Mel spectrogram (B, 1, n_mels, frames)."""

    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 1024,
        hop_length: int = 320,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 14000.0,
        top_db: float | None = 80.0,
    ):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=top_db)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel(waveform)          # (B, n_mels, frames)
        mel_db = self.to_db(mel)
        return mel_db.unsqueeze(1)         # (B, 1, n_mels, frames)
