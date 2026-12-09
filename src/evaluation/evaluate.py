"""Evaluation metrics shared by CNN and PANNs (PRD 5.5).

Computes accuracy, precision, recall, macro-F1, weighted-F1, top-3 accuracy,
per-class report, and confusion matrix, from model logits.
"""
from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader


@torch.no_grad()
def collect_predictions(model, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_labels = [], []
    for waveform, labels, _ in loader:
        waveform = waveform.to(device)
        logits = model(waveform)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def compute_metrics(logits: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    preds = logits.argmax(axis=1)
    all_labels_arr = np.arange(num_classes)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_macro": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "top3_accuracy": float(
            top_k_accuracy_score(labels, logits, k=3, labels=all_labels_arr)
        ),
        "confusion_matrix": confusion_matrix(labels, preds, labels=all_labels_arr).tolist(),
        "per_class_report": classification_report(
            labels, preds, labels=all_labels_arr, output_dict=True, zero_division=0
        ),
    }
    return metrics


def aggregate_cv_metrics(fold_metrics: List[dict], expected_folds: int | None = None) -> dict:
    """Report mean, std, fold count, and per-fold values across CV runs."""
    if not fold_metrics:
        raise ValueError("fold_metrics must not be empty.")
    if expected_folds is not None and len(fold_metrics) != expected_folds:
        raise ValueError(
            f"Expected {expected_folds} CV folds, got {len(fold_metrics)}."
        )
    scalar_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "top3_accuracy"]
    agg = {"num_folds": len(fold_metrics)}
    for key in scalar_keys:
        values = [m[key] for m in fold_metrics]
        agg[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": values}
    return agg


def save_metrics(path: str, metrics: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
