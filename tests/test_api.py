import io
import os

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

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


def get_client(tmp_path):
    """Build a fresh TestClient with env vars pointed at a throwaway
    checkpoint, so the API's startup lifecycle loads a real (tiny, random)
    model instead of requiring a trained one."""
    ckpt_path = make_checkpoint(tmp_path)
    os.environ["SOUNDSENSE_MODEL_TYPE"] = "cnn"
    os.environ["SOUNDSENSE_MODEL_CHECKPOINT"] = ckpt_path
    os.environ["SOUNDSENSE_DEVICE"] = "cpu"

    # Import after env vars are set, and fresh each time so lifespan reruns.
    import importlib
    import api.main as main_module
    importlib.reload(main_module)
    return TestClient(main_module.app)


def test_health_endpoint_model_loaded(tmp_path):
    with get_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True


def test_predict_valid_wav(tmp_path):
    with get_client(tmp_path) as client:
        wav_bytes = make_wav_bytes(4.0)
        resp = client.post("/predict", files={"file": ("test.wav", wav_bytes, "audio/wav")})
        assert resp.status_code == 200
        body = resp.json()
        assert "predicted_class" in body
        assert len(body["top_predictions"]) == 3
        assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_unsupported_format(tmp_path):
    with get_client(tmp_path) as client:
        resp = client.post("/predict", files={"file": ("test.ogg", b"fake", "audio/ogg")})
        assert resp.status_code == 422


def test_predict_rejects_too_short_audio(tmp_path):
    with get_client(tmp_path) as client:
        wav_bytes = make_wav_bytes(0.3)
        resp = client.post("/predict", files={"file": ("short.wav", wav_bytes, "audio/wav")})
        assert resp.status_code == 422


def test_predict_rejects_corrupted_file(tmp_path):
    with get_client(tmp_path) as client:
        resp = client.post("/predict", files={"file": ("bad.wav", b"not real audio", "audio/wav")})
        assert resp.status_code == 422


def test_model_info_endpoint(tmp_path):
    with get_client(tmp_path) as client:
        resp = client.get("/model/info")
        assert resp.status_code == 200
        body = resp.json()
        assert body["num_classes"] == 50
        assert body["sample_rate"] == 32000


def test_classes_endpoint(tmp_path):
    with get_client(tmp_path) as client:
        resp = client.get("/classes")
        assert resp.status_code == 200
        assert len(resp.json()["classes"]) == 50


def test_health_when_model_missing(tmp_path):
    os.environ["SOUNDSENSE_MODEL_TYPE"] = "cnn"
    os.environ["SOUNDSENSE_MODEL_CHECKPOINT"] = str(tmp_path / "does_not_exist.pt")
    os.environ["SOUNDSENSE_DEVICE"] = "cpu"

    import importlib
    import api.main as main_module
    importlib.reload(main_module)

    with TestClient(main_module.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "unhealthy"
        assert body["model_loaded"] is False

        predict_resp = client.get("/model/info")
        assert predict_resp.status_code == 503


def test_predict_rejects_oversized_upload(tmp_path):
    with get_client(tmp_path) as client:
        oversized = b"0" * (10 * 1024 * 1024 + 1)
        resp = client.post("/predict", files={"file": ("big.wav", oversized, "audio/wav")})
        assert resp.status_code == 413
