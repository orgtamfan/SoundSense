"""SoundSense Streamlit frontend (PRD section 9).

Talks to the FastAPI backend over HTTP only -- no duplicated inference
logic here (PRD 7.1).
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import requests
import soundfile as sf
import streamlit as st

try:
    from audio_recorder_streamlit import audio_recorder
    HAS_RECORDER = True
except ImportError:
    HAS_RECORDER = False

API_URL = os.environ.get("SOUNDSENSE_API_URL", "http://localhost:8000")

st.set_page_config(page_title="SoundSense", page_icon="🔊", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []  # PRD 3.5: session-based, not persisted


def api_get(path: str, timeout=10):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


def api_predict(filename: str, file_bytes: bytes):
    try:
        files = {"file": (filename, file_bytes)}
        r = requests.post(f"{API_URL}/predict", files=files, timeout=30)
        if r.status_code != 200:
            return None, r.json().get("detail", r.text)
        return r.json(), None
    except Exception as e:
        return None, str(e)


def render_waveform(file_bytes: bytes):
    try:
        data, sr = sf.read(__import__("io").BytesIO(file_bytes), dtype="float32", always_2d=False)
        mono = data if data.ndim == 1 else data.mean(axis=1)
        duration = len(mono) / sr
        col1, col2 = st.columns([3, 1])
        with col1:
            st.line_chart(mono[:: max(1, len(mono) // 2000)], height=150)
        with col2:
            st.metric("Duration", f"{duration:.2f}s")
            st.metric("Sample rate", f"{sr} Hz")
    except Exception:
        st.warning("Could not render waveform preview for this file.")


def page_dashboard():
    st.title("🔊 SoundSense")
    st.caption("Environmental sound classification — 50 ESC-50 categories, powered by deep learning.")

    health, err = api_get("/health")
    if err:
        st.error(f"Backend unreachable at {API_URL}: {err}")
    elif not health.get("model_loaded"):
        st.warning(f"Backend is up but no model is loaded: {health.get('error')}")
    else:
        st.success(f"Backend healthy — model running on {health.get('device')}")

    st.subheader("1. Provide audio")
    input_mode = st.radio(
        "Input method",
        ["📁 Upload a file", "🎙️ Record from microphone"],
        horizontal=True,
        label_visibility="collapsed",
    )

    audio_bytes, filename = None, None

    if input_mode == "📁 Upload a file":
        uploaded = st.file_uploader("WAV, MP3 or FLAC — up to 10 MB, 1-30 seconds", type=["wav", "mp3", "flac"])
        if uploaded is not None:
            audio_bytes = uploaded.read()
            filename = uploaded.name
    else:
        if hasattr(st, "audio_input"):
            st.caption("Click the microphone icon to start recording, and click stop when you're done.")
            recorded = st.audio_input("Record a sound")
            if recorded is not None:
                audio_bytes = recorded.read()
                filename = recorded.name or "microphone_recording.wav"
                st.success("Recording complete — ready to preview and classify below.")
        elif HAS_RECORDER:
            st.caption("Recording starts only when you click the icon below (not continuous).")
            recorded = audio_recorder(pause_threshold=3.0, sample_rate=44100)
            if recorded:
                audio_bytes = recorded
                filename = "microphone_recording.wav"
                st.success("Recording complete — ready to preview and classify below.")
        else:
            st.info(
                "Microphone recording requires Streamlit >= 1.40 or the `audio_recorder_streamlit` package "
                "(included in requirements.txt). Install it and restart the app."
            )

    if audio_bytes:
        st.subheader("2. Preview")
        st.audio(audio_bytes)
        render_waveform(audio_bytes)

        st.subheader("3. Classify")
        if st.button("Classify sound", type="primary"):
            with st.spinner("Running inference..."):
                result, pred_err = api_predict(filename, audio_bytes)
            if pred_err:
                st.error(f"Classification failed: {pred_err}")
            else:
                show_results(result, filename)


def show_results(result: dict, filename: str):
    st.success(f"Predicted: **{result['predicted_class']}** "
               f"({result['confidence'] * 100:.1f}% confidence)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Top 3 predictions**")
        for p in result["top_predictions"]:
            st.progress(min(p["score"], 1.0), text=f"{p['class']} — {p['score'] * 100:.1f}%")
    with col2:
        st.metric("Processing time", f"{result['processing_time_ms']:.0f} ms")
        st.metric("Audio duration", f"{result['duration']:.2f} s")
        st.metric("Model version", result["model_version"])

    st.caption("Scores are model confidence scores, not calibrated probabilities.")

    st.session_state.history.insert(0, {
        "filename": filename,
        "predicted_class": result["predicted_class"],
        "score": result["confidence"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": result["model_version"],
    })


def page_history():
    st.title("📜 Classification History")
    st.caption("Session-only — cleared when you close or refresh the app. Original audio is never stored.")
    if not st.session_state.history:
        st.info("No classifications yet this session.")
        return
    st.table(st.session_state.history)
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()


def page_evaluation():
    st.title("📊 Model Evaluation Dashboard")
    st.caption("Benchmark results from the official 5-fold ESC-50 cross-validation protocol.")

    cnn_path = "reports/metrics/cnn_eval.json"
    panns_path = "reports/metrics/panns_eval.json"

    results = {}
    for name, path in [("Custom CNN", cnn_path), ("PANNs CNN14", panns_path)]:
        if os.path.isfile(path):
            with open(path) as f:
                results[name] = json.load(f)

    if not results:
        st.info(
            "No finalized evaluation results found yet. Run training "
            "(`python -m src.training.train ...`) to generate "
            "reports/metrics/*.json, which this page reads directly."
        )
        return

    st.subheader("Model comparison")
    comp_rows = []
    partial_models = []
    for name, res in results.items():
        agg = res["aggregate"]
        num_folds = agg.get("num_folds", len(res.get("per_fold", [])))
        if num_folds < 5:
            partial_models.append(f"{name} ({num_folds}/5 folds)")
        comp_rows.append({
            "Model": name,
            "Folds": f"{num_folds}/5" if num_folds == 5 else f"{num_folds}/5 (partial)",
            "Accuracy": f"{agg['accuracy']['mean']:.3f} ± {agg['accuracy']['std']:.3f}",
            "Macro F1": f"{agg['f1_macro']['mean']:.3f} ± {agg['f1_macro']['std']:.3f}",
            "Weighted F1": f"{agg['f1_weighted']['mean']:.3f} ± {agg['f1_weighted']['std']:.3f}",
            "Top-3 Acc": f"{agg['top3_accuracy']['mean']:.3f} ± {agg['top3_accuracy']['std']:.3f}",
        })
    if partial_models:
        st.warning(
            "Partial cross-validation results detected for: "
            + ", ".join(partial_models)
            + ". Run all 5 folds before treating these numbers as a complete benchmark."
        )
    st.table(comp_rows)

    for name, res in results.items():
        with st.expander(f"{name} — details"):
            agg = res["aggregate"]
            st.markdown("**Per-fold accuracy**")
            st.bar_chart(agg["accuracy"]["values"])

            first_fold = res["per_fold"][0]
            first_fold_id = first_fold.get("test_fold", 1)
            st.markdown(f"**Per-class F1 (test fold {first_fold_id})**")
            per_class = first_fold["per_class_report"]
            cat_map = res.get("idx_to_category", {})
            rows = [
                {"class": cat_map.get(k, k), "f1": v["f1-score"], "support": v["support"]}
                for k, v in per_class.items()
                if k not in ("accuracy", "macro avg", "weighted avg")
            ]
            rows.sort(key=lambda r: r["f1"])
            st.bar_chart({r["class"]: r["f1"] for r in rows[:15]})

            st.markdown(f"**Confusion matrix (test fold {first_fold_id})**")
            cm = np.array(first_fold["confusion_matrix"])
            st.dataframe(cm)


def page_about():
    st.title("ℹ️ About SoundSense")
    st.markdown("""
**SoundSense** classifies environmental sounds into 50 categories from the
[ESC-50 dataset](https://github.com/karolpiczak/ESC-50) (Animals, Natural
soundscapes & water, Human non-speech sounds, Interior/domestic sounds,
Exterior/urban noises).

**Models compared:**
- A custom CNN trained from scratch on log-Mel spectrograms.
- A PANNs CNN14 model, pretrained on AudioSet, fine-tuned via transfer learning.

Both are evaluated with the same official 5-fold cross-validation protocol
(accuracy, precision, recall, macro-F1, weighted-F1, top-3 accuracy).

**Stack:** PyTorch · Librosa/Torchaudio · FastAPI · Streamlit · Docker · MLflow.

**Dataset license:** ESC-50 is released under CC BY-NC — attribution is
retained and the dataset/models are used here for non-commercial,
educational purposes. Pretrained PANNs weights:
[Zenodo](https://zenodo.org/record/3987831).
""")


PAGES = {
    "Dashboard": page_dashboard,
    "History": page_history,
    "Model Evaluation": page_evaluation,
    "About": page_about,
}

with st.sidebar:
    st.header("SoundSense")
    choice = st.radio("Navigate", list(PAGES.keys()))
    st.caption(f"API: {API_URL}")

PAGES[choice]()
