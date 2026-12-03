"""
Audio preprocessing pipeline for SoundSense.

Implements PRD section 3.2:
  1. Decode audio
  2. Convert stereo -> mono
  3. Resample to target sample rate (32000 Hz)
  4. Validate duration
  5. Normalize waveform
  6. Window long recordings (overlapping windows for inference aggregation)
  7. Pad short recordings
  8. Return tensor(s) ready for the model

The SAME functions are used in training, validation, testing and production
inference so behavior never diverges between contexts.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import soundfile as sf
import librosa

SUPPORTED_FORMATS = {"wav", "mp3", "flac"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 30.0


class AudioValidationError(ValueError):
    """Raised when uploaded/recorded audio fails validation."""


@dataclass
class PreprocessConfig:
    sample_rate: int = 32000
    window_seconds: float = 5.0
    stride_seconds: float = 2.5
    normalize: bool = True


def _ext_from_filename(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def validate_upload(filename: str, file_bytes: bytes) -> None:
    """Validate format and size constraints before attempting to decode."""
    ext = _ext_from_filename(filename)
    if ext not in SUPPORTED_FORMATS:
        raise AudioValidationError(
            f"Unsupported audio format '.{ext}'. Supported formats: "
            f"{', '.join(sorted(SUPPORTED_FORMATS))}."
        )
    if len(file_bytes) == 0:
        raise AudioValidationError("Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise AudioValidationError(
            f"File exceeds the maximum allowed size of "
            f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )


def decode_audio(file_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode arbitrary supported audio bytes into a float32 waveform + sr.

    Tries libsndfile first (fast path for WAV/FLAC), then falls back to
    librosa/audioread (covers MP3 and anything libsndfile can't handle).
    """
    try:
        waveform, sr = sf.read(io.BytesIO(file_bytes), dtype="float32", always_2d=False)
        return waveform, sr
    except Exception:
        pass
    try:
        waveform, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=False)
        return waveform, sr
    except Exception as exc:
        raise AudioValidationError(
            "The audio file could not be decoded. It may be corrupted."
        ) from exc


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Collapse a (channels, samples) or (samples, channels) array to mono."""
    if waveform.ndim == 1:
        return waveform
    if waveform.ndim == 2:
        # soundfile returns (samples, channels); librosa returns (channels, samples)
        if waveform.shape[0] < waveform.shape[1]:
            return waveform.mean(axis=0)
        return waveform.mean(axis=1)
    raise AudioValidationError("Unexpected audio array shape.")


def resample(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return waveform.astype(np.float32)
    return librosa.resample(
        waveform.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr
    )


def validate_duration(num_samples: int, sample_rate: int) -> float:
    duration = num_samples / float(sample_rate)
    if duration < MIN_DURATION_SECONDS:
        raise AudioValidationError(
            f"Audio is too short ({duration:.2f}s). Minimum duration is "
            f"{MIN_DURATION_SECONDS}s."
        )
    if duration > MAX_DURATION_SECONDS:
        raise AudioValidationError(
            f"Audio is too long ({duration:.2f}s). Maximum duration is "
            f"{MAX_DURATION_SECONDS}s."
        )
    return duration


def normalize_waveform(waveform: np.ndarray) -> np.ndarray:
    """Peak-normalize to [-1, 1]; leaves silence untouched."""
    peak = np.max(np.abs(waveform)) if waveform.size else 0.0
    if peak < 1e-8:
        return waveform
    return waveform / peak


def pad_to_length(waveform: np.ndarray, target_len: int) -> np.ndarray:
    if len(waveform) >= target_len:
        return waveform[:target_len]
    pad_width = target_len - len(waveform)
    return np.pad(waveform, (0, pad_width), mode="constant")


def window_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    window_seconds: float = 5.0,
    stride_seconds: float = 2.5,
) -> List[np.ndarray]:
    """Split a waveform into overlapping fixed-length windows.

    Shorter-than-window audio is zero-padded to a single window.
    """
    window_len = int(round(window_seconds * sample_rate))
    stride_len = int(round(stride_seconds * sample_rate))

    if len(waveform) <= window_len:
        return [pad_to_length(waveform, window_len)]

    windows = []
    start = 0
    while start < len(waveform):
        end = start + window_len
        chunk = waveform[start:end]
        if len(chunk) < window_len:
            chunk = pad_to_length(chunk, window_len)
            windows.append(chunk)
            break
        windows.append(chunk)
        if end >= len(waveform):
            break
        start += stride_len
    return windows


def preprocess_bytes(
    filename: str,
    file_bytes: bytes,
    config: Optional[PreprocessConfig] = None,
) -> tuple[List[np.ndarray], float, int]:
    """Full pipeline: validate -> decode -> mono -> resample -> validate
    duration -> normalize -> window/pad.

    Returns (list_of_windows, original_duration_seconds, sample_rate).
    """
    config = config or PreprocessConfig()
    validate_upload(filename, file_bytes)
    waveform, sr = decode_audio(file_bytes)
    waveform = to_mono(waveform)
    waveform = resample(waveform, sr, config.sample_rate)
    duration = validate_duration(len(waveform), config.sample_rate)
    if config.normalize:
        waveform = normalize_waveform(waveform)
    windows = window_waveform(
        waveform, config.sample_rate, config.window_seconds, config.stride_seconds
    )
    return windows, duration, config.sample_rate


def preprocess_array(
    waveform: np.ndarray,
    sample_rate: int,
    config: Optional[PreprocessConfig] = None,
    skip_duration_check: bool = False,
) -> List[np.ndarray]:
    """Same pipeline as preprocess_bytes but for an in-memory waveform
    (used by the training dataset, which already has decoded ESC-50 clips).
    """
    config = config or PreprocessConfig()
    waveform = to_mono(waveform) if waveform.ndim > 1 else waveform
    waveform = resample(waveform, sample_rate, config.sample_rate)
    if not skip_duration_check:
        validate_duration(len(waveform), config.sample_rate)
    if config.normalize:
        waveform = normalize_waveform(waveform)
    return window_waveform(
        waveform, config.sample_rate, config.window_seconds, config.stride_seconds
    )
