"""Production inference wrapper used by the FastAPI backend.

Loads the selected deployment model ONCE, runs the shared preprocessing
pipeline, aggregates window-level predictions for clips longer than 5s,
and returns top-3 results with confidence scores (PRD 3.4, 8.2).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from src.data.preprocessing import PreprocessConfig, preprocess_bytes
from src.models.cnn import CustomCNN
from src.models.panns import PANNsTransferModel


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float
    top_predictions: List[dict]
    duration: float
    processing_time_ms: float
    model_version: str


class SoundPredictor:
    """Wraps a trained checkpoint for inference. Model is loaded once at
    backend startup and reused for every request (PRD 7.1, 10.1).
    """

    def __init__(self, checkpoint_path: str, model_type: str, model_version: str = "1.0.0", device: str = "auto"):
        self.model_type = model_type
        self.model_version = model_version
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device != "cuda" else device)
        )

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        meta = ckpt["metadata"]
        self.num_classes = meta["num_classes"]
        self.idx_to_category = {int(k): v for k, v in meta["idx_to_category"].items()}
        self.sample_rate = meta.get("sample_rate", 32000)

        self.model = self._build_model(model_type, self.num_classes)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.preprocess_cfg = PreprocessConfig(sample_rate=self.sample_rate)

    def _build_model(self, model_type: str, num_classes: int):
        if model_type == "cnn":
            return CustomCNN(num_classes=num_classes, sample_rate=self.sample_rate)
        if model_type == "panns":
            return PANNsTransferModel(num_classes=num_classes, sample_rate=self.sample_rate)
        raise ValueError(f"Unknown model_type: {model_type}")

    @torch.no_grad()
    def predict(self, filename: str, file_bytes: bytes) -> PredictionResult:
        start = time.time()
        windows, duration, sr = preprocess_bytes(filename, file_bytes, self.preprocess_cfg)

        batch = torch.from_numpy(np.stack(windows)).float().to(self.device)
        logits = self.model(batch)                      # (num_windows, num_classes)
        probs = F.softmax(logits, dim=1)
        # Aggregate window predictions by averaging probabilities (PRD 3.2)
        avg_probs = probs.mean(dim=0)

        top3_scores, top3_idx = torch.topk(avg_probs, k=min(3, self.num_classes))
        top_predictions = [
            {"class": self.idx_to_category[int(idx)], "score": float(score)}
            for idx, score in zip(top3_idx.tolist(), top3_scores.tolist())
        ]

        elapsed_ms = (time.time() - start) * 1000
        return PredictionResult(
            predicted_class=top_predictions[0]["class"],
            confidence=top_predictions[0]["score"],
            top_predictions=top_predictions,
            duration=duration,
            processing_time_ms=elapsed_ms,
            model_version=self.model_version,
        )

    def model_info(self) -> dict:
        return {
            "model_name": "Custom CNN" if self.model_type == "cnn" else "PANNs CNN14",
            "model_version": self.model_version,
            "num_classes": self.num_classes,
            "sample_rate": self.sample_rate,
            "device": str(self.device),
        }

    def class_list(self) -> List[str]:
        return [self.idx_to_category[i] for i in sorted(self.idx_to_category)]
