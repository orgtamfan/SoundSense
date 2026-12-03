import io

import numpy as np
import pytest
import soundfile as sf

from src.data.preprocessing import (
    AudioValidationError,
    PreprocessConfig,
    decode_audio,
    pad_to_length,
    preprocess_bytes,
    resample,
    to_mono,
    validate_duration,
    validate_upload,
    window_waveform,
)


def make_wav_bytes(duration_s: float, sr: int = 44100, channels: int = 1) -> bytes:
    n = int(duration_s * sr)
    t = np.linspace(0, duration_s, n, endpoint=False)
    tone = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    if channels == 2:
        tone = np.stack([tone, tone], axis=1)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV")
    return buf.getvalue()


def test_validate_upload_rejects_unsupported_format():
    with pytest.raises(AudioValidationError):
        validate_upload("clip.ogg", b"fake")


def test_validate_upload_rejects_oversized_file():
    with pytest.raises(AudioValidationError):
        validate_upload("clip.wav", b"0" * (11 * 1024 * 1024))


def test_validate_upload_rejects_empty_file():
    with pytest.raises(AudioValidationError):
        validate_upload("clip.wav", b"")


def test_to_mono_from_stereo():
    stereo = np.random.randn(1000, 2).astype(np.float32)
    mono = to_mono(stereo)
    assert mono.shape == (1000,)


def test_to_mono_passthrough():
    mono_in = np.random.randn(500).astype(np.float32)
    assert np.array_equal(to_mono(mono_in), mono_in)


def test_resample_changes_length():
    wav = np.random.randn(44100).astype(np.float32)
    out = resample(wav, 44100, 32000)
    assert abs(len(out) - 32000) < 10


def test_resample_noop_same_rate():
    wav = np.random.randn(1000).astype(np.float32)
    out = resample(wav, 32000, 32000)
    assert np.array_equal(out, wav)


def test_validate_duration_too_short():
    with pytest.raises(AudioValidationError):
        validate_duration(int(0.5 * 32000), 32000)


def test_validate_duration_too_long():
    with pytest.raises(AudioValidationError):
        validate_duration(int(31 * 32000), 32000)


def test_validate_duration_ok():
    d = validate_duration(int(5 * 32000), 32000)
    assert 4.9 < d < 5.1


def test_pad_to_length_pads_short():
    wav = np.ones(100, dtype=np.float32)
    out = pad_to_length(wav, 200)
    assert len(out) == 200
    assert np.all(out[100:] == 0)


def test_pad_to_length_truncates_long():
    wav = np.ones(300, dtype=np.float32)
    out = pad_to_length(wav, 200)
    assert len(out) == 200


def test_window_waveform_short_clip_single_window():
    wav = np.ones(int(2 * 32000), dtype=np.float32)
    windows = window_waveform(wav, 32000, window_seconds=5.0, stride_seconds=2.5)
    assert len(windows) == 1
    assert len(windows[0]) == int(5 * 32000)


def test_window_waveform_long_clip_multiple_overlapping_windows():
    wav = np.arange(int(12 * 32000), dtype=np.float32)
    windows = window_waveform(wav, 32000, window_seconds=5.0, stride_seconds=2.5)
    assert len(windows) >= 3
    for w in windows:
        assert len(w) == int(5 * 32000)


def test_preprocess_bytes_stereo_resample_pipeline():
    wav_bytes = make_wav_bytes(duration_s=3.0, sr=44100, channels=2)
    windows, duration, sr = preprocess_bytes("clip.wav", wav_bytes, PreprocessConfig(sample_rate=32000))
    assert sr == 32000
    assert len(windows) == 1
    assert len(windows[0]) == int(5 * 32000)
    assert 2.9 < duration < 3.1


def test_preprocess_bytes_rejects_corrupted_file():
    with pytest.raises(AudioValidationError):
        preprocess_bytes("clip.wav", b"not actually audio data", PreprocessConfig())
