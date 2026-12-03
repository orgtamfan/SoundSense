import io

import numpy as np
import soundfile as sf
import torch

from src.inference.predictor import SoundPredictor
from src.models.cnn import CustomCNN


def make_checkpoint(tmp_path, num_classes=50):
    model = CustomCNN(num_classes=num_classes, sample_rate=32000)
    idx_to_category = {i: f"class_{i}" for i in range(num_classes)}
    ckpt_path = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "metadata": {
            "num_classes": num_classes,
            "idx_to_category": idx_to_category,
            "sample_rate": 32000,
        },
    }, ckpt_path)
    return str(ckpt_path)


def make_wav_bytes(duration_s=4.0, sr=44100):
    n = int(duration_s * sr)
    t = np.linspace(0, duration_s, n, endpoint=False)
    tone = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV")
    return buf.getvalue()


def test_predictor_loads_and_predicts(tmp_path):
    ckpt_path = make_checkpoint(tmp_path)
    predictor = SoundPredictor(ckpt_path, model_type="cnn", device="cpu")

    wav_bytes = make_wav_bytes(duration_s=4.0)
    result = predictor.predict("test.wav", wav_bytes)

    assert result.predicted_class.startswith("class_")
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.top_predictions) == 3
    assert result.duration > 0
    assert result.processing_time_ms > 0


def test_predictor_model_info(tmp_path):
    ckpt_path = make_checkpoint(tmp_path)
    predictor = SoundPredictor(ckpt_path, model_type="cnn", device="cpu")
    info = predictor.model_info()
    assert info["num_classes"] == 50
    assert info["sample_rate"] == 32000


def test_predictor_class_list_length(tmp_path):
    ckpt_path = make_checkpoint(tmp_path)
    predictor = SoundPredictor(ckpt_path, model_type="cnn", device="cpu")
    assert len(predictor.class_list()) == 50


def test_predictor_aggregates_long_clip(tmp_path):
    """A clip longer than 5s should be split into overlapping windows and
    aggregated into a single prediction (PRD 3.2)."""
    ckpt_path = make_checkpoint(tmp_path)
    predictor = SoundPredictor(ckpt_path, model_type="cnn", device="cpu")

    wav_bytes = make_wav_bytes(duration_s=12.0)
    result = predictor.predict("long.wav", wav_bytes)
    assert result.duration > 11
    assert len(result.top_predictions) == 3
