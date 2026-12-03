"""SoundSense FastAPI backend (PRD section 8).

Endpoints:
    GET  /health
    POST /predict
    GET  /model/info
    GET  /classes
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.data.preprocessing import AudioValidationError
from src.inference.predictor import SoundPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("soundsense.api")

MODEL_TYPE = os.environ.get("SOUNDSENSE_MODEL_TYPE", "cnn")          # "cnn" | "panns"
MODEL_CHECKPOINT = os.environ.get("SOUNDSENSE_MODEL_CHECKPOINT", "models/deployment/model.pt")
MODEL_VERSION = os.environ.get("SOUNDSENSE_MODEL_VERSION", "1.0.0")
DEVICE_PREF = os.environ.get("SOUNDSENSE_DEVICE", "auto")

predictor: SoundPredictor | None = None
model_load_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, model_load_error
    try:
        predictor = SoundPredictor(
            checkpoint_path=MODEL_CHECKPOINT,
            model_type=MODEL_TYPE,
            model_version=MODEL_VERSION,
            device=DEVICE_PREF,
        )
        logger.info(f"Model loaded: {predictor.model_info()}")
    except Exception as exc:
        model_load_error = str(exc)
        logger.error(f"Failed to load model at startup: {exc}")
    yield


app = FastAPI(title="SoundSense API", version=MODEL_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    top_predictions: list[dict]
    duration: float
    processing_time_ms: float
    model_version: str


@app.get("/health")
def health():
    return {
        "status": "healthy" if predictor is not None else "degraded",
        "model_loaded": predictor is not None,
        "device": predictor.model_info()["device"] if predictor else None,
        "error": model_load_error if predictor is None else None,
    }


def _require_model():
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not loaded. {model_load_error or ''}".strip(),
        )


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), model_id: str | None = None):
    _require_model()
    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read upload: {exc}")

    try:
        result = predictor.predict(file.filename or "upload", file_bytes)
    except AudioValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    return {
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "top_predictions": result.top_predictions,
        "duration": result.duration,
        "processing_time_ms": result.processing_time_ms,
        "model_version": result.model_version,
    }


@app.get("/model/info")
def model_info():
    _require_model()
    return predictor.model_info()


@app.get("/classes")
def classes():
    _require_model()
    return {"classes": predictor.class_list()}
