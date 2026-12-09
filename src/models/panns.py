"""PANNs CNN14 transfer learning model (PRD 5.2).

This is an adapted re-implementation of the CNN14 architecture from
"PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern
Recognition" (Kong et al.), matching the official repo's layer shapes
(6 conv blocks of 2x Conv2d each, doubling channels 64->128->256->512->
1024->2048, average+max pooling between blocks) so that the official
pretrained checkpoint's weights can be loaded.

Because checkpoint key names can drift between releases, `load_pretrained`
loads with strict=False and reports exactly which keys matched, were
skipped, or were missing, rather than silently loading a broken backbone.

Official repo: https://github.com/qiuqiangkong/audioset_tagging_cnn
Pretrained checkpoint: https://zenodo.org/record/3987831
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.features.spectrogram import LogMelSpectrogram


class ConvBlock5x5(nn.Module):
    """Two 3x3 conv layers + BN + ReLU, matching CNN14's block shape,
    followed by average pooling between blocks (as in official PANNs CNN14).
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size=(2, 2)) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        if pool_size != (1, 1):
            x = torch.nn.functional.avg_pool2d(x, kernel_size=pool_size)
        return x


class Cnn14Backbone(nn.Module):
    """Feature extractor: log-Mel spectrogram -> 2048-dim embedding (CNN14)."""

    def __init__(self, sample_rate=32000, n_mels=64, n_fft=1024, hop_length=320):
        super().__init__()
        self.feature_extractor = LogMelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, top_db=None
        )
        self.bn0 = nn.BatchNorm2d(n_mels)

        channels = [1, 64, 128, 256, 512, 1024, 2048]
        self.blocks = nn.ModuleList(
            [ConvBlock5x5(channels[i], channels[i + 1]) for i in range(6)]
        )
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.embedding_dim = 2048

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(waveform)        # (B, 1, n_mels, T)
        x = x.transpose(1, 2)                        # (B, n_mels, 1, T) -> BN over mel axis
        x = self.bn0(x)
        x = x.transpose(1, 2).transpose(2, 3)        # (B, 1, T, n_mels)
        for i, block in enumerate(self.blocks):
            pool = (2, 2) if i < 5 else (1, 1)
            x = block(x, pool_size=pool)
            x = torch.nn.functional.dropout(x, p=0.2, training=self.training)
        # x: (B, 2048, T', n_mels') -> global pooling over frequency then time
        x = torch.mean(x, dim=3)                      # mean over mel bins -> (B, 2048, T')
        x1 = torch.nn.functional.max_pool1d(x, kernel_size=x.shape[-1])
        x2 = torch.nn.functional.avg_pool1d(x, kernel_size=x.shape[-1])
        x = (x1 + x2).flatten(1)                       # (B, 2048)
        x = torch.nn.functional.dropout(x, p=0.5, training=self.training)
        x = torch.relu(self.fc1(x))
        return x

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen BatchNorm layers in eval mode so running_mean/running_var
        # are not updated when only the head or upper blocks are training.
        if mode:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    params = list(module.parameters())
                    if params and all(not p.requires_grad for p in params):
                        module.eval()
        return self

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def unfreeze_from_block(self, block_idx: int):
        """Unfreeze conv blocks with index >= block_idx (0-5) and fc1; keep earlier
        blocks (and bn0) frozen. block_idx<=0 unfreezes everything."""
        if block_idx <= 0:
            self.unfreeze_all()
            return
        for p in self.bn0.parameters():
            p.requires_grad = False
        for i, block in enumerate(self.blocks):
            for p in block.parameters():
                p.requires_grad = i >= block_idx
        for p in self.fc1.parameters():
            p.requires_grad = True


class PANNsTransferModel(nn.Module):
    """Backbone + new 50-class head (PRD 5.2)."""

    def __init__(
        self,
        num_classes: int = 50,
        sample_rate: int = 32000,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop_length: int = 320,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.backbone = Cnn14Backbone(sample_rate, n_mels, n_fft, hop_length)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.embedding_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        embedding = self.backbone(waveform)
        return self.head(embedding)

    def freeze_backbone(self):
        self.backbone.freeze()

    def unfreeze_backbone(self, from_block: Optional[int] = None):
        if from_block is None:
            self.backbone.unfreeze_all()
        else:
            self.backbone.unfreeze_from_block(from_block)

    def load_pretrained_backbone(
        self, checkpoint_path: str, map_location="cpu", strict_backbone: bool = True
    ) -> dict:
        """Load official PANNs CNN14 weights into the backbone.

        Returns a report dict: {"matched": int, "missing": [...], "unexpected": [...]}.
        Remaps official 1-indexed `conv_block1..6` keys to `blocks.0..5`, checks
        shapes, and raises RuntimeError if any required backbone parameter
        (`bn0`, `blocks`, `fc1`) fails to load when `strict_backbone=True`.
        """
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        state_dict = ckpt.get("model", ckpt)

        remapped = {}
        for k, v in state_dict.items():
            new_k = k.replace("conv_block", "blocks.")
            # "blocks.1.conv1.weight" style: official uses 1-indexed block names
            if new_k.startswith("blocks."):
                try:
                    parts = new_k.split(".")
                    block_num = int(parts[1]) - 1
                    parts[1] = str(block_num)
                    new_k = ".".join(parts)
                except (ValueError, IndexError):
                    pass
            remapped[new_k] = v

        own_state = self.backbone.state_dict()
        matched, missing, unexpected = [], [], []
        to_load = {}
        for k, v in remapped.items():
            if k in own_state and own_state[k].shape == v.shape:
                to_load[k] = v
                matched.append(k)
            else:
                unexpected.append(k)
        for k in own_state:
            if k not in to_load and not k.startswith("feature_extractor."):
                missing.append(k)

        if strict_backbone and missing:
            raise RuntimeError(
                f"Pretrained backbone checkpoint '{checkpoint_path}' is missing required "
                f"parameters ({len(missing)}): {missing[:10]}"
            )

        self.backbone.load_state_dict(to_load, strict=False)
        return {"matched": len(matched), "missing": missing, "unexpected": unexpected}
