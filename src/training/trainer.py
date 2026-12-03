"""Generic training loop with early stopping, used by both CNN and PANNs
training scripts (PRD 5.1, 5.2, 5.6).
"""
from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainResult:
    best_state_dict: dict
    best_val_metric: float
    history: dict = field(default_factory=lambda: {"train_loss": [], "val_loss": [], "val_acc": []})
    epochs_run: int = 0
    training_seconds: float = 0.0


class EarlyStopping:
    def __init__(self, patience: int = 8, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.num_bad_epochs = 0

    def step(self, metric: float) -> bool:
        """Returns True if training should stop."""
        if self.best is None:
            self.best = metric
            return False
        improved = (metric > self.best) if self.mode == "max" else (metric < self.best)
        if improved:
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    train: bool,
) -> tuple[float, float]:
    model.train(mode=train)
    total_loss, total_correct, total_n = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for waveform, labels, _ in loader:
            waveform = waveform.to(device)
            labels = labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(waveform)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * waveform.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_n += waveform.size(0)

    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    max_epochs: int = 50,
    early_stopping_patience: int = 8,
    optimizer_name: str = "adamw",
    on_epoch_end: Optional[Callable[[int, dict], None]] = None,
) -> TrainResult:
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    if optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=learning_rate, weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate
        )

    early_stopper = EarlyStopping(patience=early_stopping_patience, mode="max")
    result = TrainResult(best_state_dict=copy.deepcopy(model.state_dict()), best_val_metric=-1.0)

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, None, device, train=False)

        result.history["train_loss"].append(train_loss)
        result.history["val_loss"].append(val_loss)
        result.history["val_acc"].append(val_acc)
        result.epochs_run = epoch

        if val_acc > result.best_val_metric:
            result.best_val_metric = val_acc
            result.best_state_dict = copy.deepcopy(model.state_dict())

        if on_epoch_end:
            on_epoch_end(epoch, {
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
            })
        else:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} acc={train_acc:.4f} "
                  f"| val_loss={val_loss:.4f} acc={val_acc:.4f}")

        if early_stopper.step(val_acc):
            print(f"Early stopping at epoch {epoch} (no improvement for {early_stopping_patience} epochs).")
            break

    result.training_seconds = time.time() - start
    return result


def save_checkpoint(path: str, state_dict: dict, metadata: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": state_dict, "metadata": metadata}, path)


def get_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
