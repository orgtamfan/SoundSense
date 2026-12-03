"""Custom CNN for environmental sound classification (PRD 5.1).

Raw audio -> log-Mel spectrogram -> 3 conv blocks -> pool -> FC -> dropout
-> 50-class output.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.features.spectrogram import LogMelSpectrogram


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 50,
        sample_rate: int = 32000,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop_length: int = 320,
        conv_channels=(32, 64, 128),
        fc_hidden: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.feature_extractor = LogMelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
        )

        channels = [1] + list(conv_channels)
        self.conv_blocks = nn.Sequential(
            *[ConvBlock(channels[i], channels[i + 1]) for i in range(len(conv_channels))]
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels[-1], fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: (B, T) raw audio at the configured sample rate."""
        x = self.feature_extractor(waveform)   # (B, 1, n_mels, frames)
        x = self.conv_blocks(x)                # (B, C, n_mels', frames')
        x = self.global_pool(x).flatten(1)     # (B, C)
        return self.classifier(x)              # (B, num_classes)

    def forward_from_spectrogram(self, spec: torch.Tensor) -> torch.Tensor:
        """Allows training-time SpecAugment to be applied between the
        feature extractor and the conv stack."""
        x = self.conv_blocks(spec)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)

    def compute_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(waveform)
