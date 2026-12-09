# SoundSense

Environmental sound classification from the [ESC-50](https://github.com/karolpiczak/ESC-50)
dataset (50 categories), comparing a custom CNN against a PANNs CNN14
transfer-learning model, served through a FastAPI backend and a Streamlit
frontend.

## Contents

- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Environment setup](#environment-setup)
- [Dataset](#dataset)
- [Training](#training)
- [Selecting the deployment model](#selecting-the-deployment-model)
- [Running the app](#running-the-app)
- [Docker deployment](#docker-deployment)
- [Testing](#testing)
- [API reference](#api-reference)
- [Attribution & license](#attribution--license)

## Quick start

```bash
git clone https://github.com/orgtamfan/SoundSense.git SoundSense
cd SoundSense
python -m venv .venv && source .venv/bin/activate   # or your preferred env manager
pip install -r requirements.txt

python scripts/download_esc50.py                    # ~600 MB download
python -m src.training.train --config configs/cnn.yaml --model cnn
python -m src.training.train --config configs/panns.yaml --model panns --stage 1
python -m src.training.train --config configs/panns.yaml --model panns --stage 2

python scripts/select_deployment_model.py \
    --cnn-metrics reports/metrics/cnn_eval.json \
    --panns-metrics reports/metrics/panns_eval.json \
    --cnn-checkpoint models/cnn/final_full_data.pt \
    --panns-checkpoint models/panns/final_full_data_stage2.pt

uvicorn api.main:app --reload &
streamlit run app/streamlit_app.py
```

## Project structure

- `configs/` — YAML training & model configs (`cnn.yaml`, `panns.yaml`)
- `src/` — Data loading, preprocessing, models, training, evaluation, and inference
- `api/` — FastAPI inference service
- `app/` — Streamlit web UI (file upload + microphone recording)
- `scripts/` — Dataset download, full-data retraining, and model selection utilities
- `tests/` — Unit and API integration tests

Raw data and model checkpoints are git-ignored (see `data/README.md`, `models/README.md`).

## Environment setup

Requirements: Python 3.11, an NVIDIA GPU + driver for training (CPU works
but is much slower), and the usual audio system libraries.

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Install a CUDA-matched PyTorch build if the generic one above doesn't
# pick up your GPU — use the official selector:
# https://pytorch.org/get-started/locally/

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

Acceptance check: `torch.cuda.is_available()` should return `True` on a
CUDA machine before you start training — training will silently fall back
to CPU otherwise (slow for PANNs in particular).

## Dataset

```bash
python scripts/download_esc50.py
```

This downloads and unzips the official repo into
`data/raw/ESC-50/{audio,meta}` and removes the intermediate zip so the
raw audio isn't duplicated on disk. Everything under `data/raw/` is
git-ignored.

Every training run calls `src.data.dataset.validate_esc50()` first, which
checks: 2000 total clips, 50 balanced classes (40 each), all 5 official
folds present, a clean 1:1 label↔category mapping, no missing/corrupted
files, and no duplicate filenames that could leak across folds. It raises
immediately with a specific error list if anything is off — see
`tests/test_preprocessing.py` style checks for the underlying logic, or run:

```bash
python -c "
from src.data.dataset import load_esc50_metadata, validate_esc50
df = load_esc50_metadata('data/raw/ESC-50/meta/esc50.csv')
validate_esc50('data/raw/ESC-50/audio', df)
print('ESC-50 OK')
"
```

## Training

Both models share the same 5-fold cross-validation protocol
(`src/data/dataset.py:iter_cv_folds`): each of the 5 folds is held out for
testing exactly once, with the next fold used for validation and the
remaining 3 for training — so results are never influenced by the test
partition.

```bash
# Custom CNN — all 5 folds, writes reports/metrics/cnn_eval.json
python -m src.training.train --config configs/cnn.yaml --model cnn

# PANNs — stage 1: frozen backbone, train the new head
python -m src.training.train --config configs/panns.yaml --model panns --stage 1

# PANNs — stage 2: unfreeze + fine-tune at a lower LR, loading fold{N}_stage1.pt per fold
python -m src.training.train --config configs/panns.yaml --model panns --stage 2
```

Before stage 1, download the official pretrained CNN14 checkpoint:

```bash
mkdir -p models/pretrained
curl -L -o models/pretrained/Cnn14_mAP=0.431.pth \
    "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth"
```

`PANNsTransferModel.load_pretrained_backbone()` remaps official `conv_block1..6`
keys, verifies shapes for all required backbone parameters (`bn0`, `blocks`,
and `fc1`), and raises an error if any required backbone weights are missing.

Each run prints and saves mean ± std across the 5 folds for accuracy,
precision, recall, macro-F1, weighted-F1 and top-3 accuracy
(`src/evaluation/evaluate.py`), plus per-fold confusion matrices and
per-class reports, to `reports/metrics/{cnn,panns}_eval.json`. MLflow stores
parameters and metrics in the local SQLite database `mlflow.db`, with
checkpoint artifacts under `mlruns/`. Run
`mlflow ui --backend-store-uri sqlite:///mlflow.db` from the repository root
to browse them.

Once cross-validation is finalized, train the deployment checkpoint on 4 of the
5 folds (1,600 clips) with 1 fold (400 clips) held out for early stopping
(the 5-fold CV numbers remain the reported benchmark):

```bash
python scripts/train_final.py --config configs/cnn.yaml --model cnn \
    --epochs 30 --out models/cnn/final_full_data.pt
```

## Selecting the deployment model

```bash
python scripts/select_deployment_model.py \
    --cnn-metrics reports/metrics/cnn_eval.json \
    --panns-metrics reports/metrics/panns_eval.json \
    --cnn-checkpoint models/cnn/final_full_data.pt \
    --panns-checkpoint models/panns/final_full_data_stage2.pt
```

This compares mean macro-F1 across complete 5-fold CV runs, copies the
winner's checkpoint to `models/deployment/model.pt`, writes
`models/deployment/metadata.json`, and prints which `SOUNDSENSE_MODEL_TYPE`
to set.

### Benchmark results (5-fold ESC-50 CV)

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) | Weighted-F1 (mean ± std) | Top-3 accuracy |
|---|---:|---:|---:|---:|
| Custom CNN | 0.5895 ± 0.0582 | 0.5635 ± 0.0608 | 0.5635 ± 0.0608 | 0.8195 ± 0.0441 |
| PANNs CNN14 | 0.2835 ± 0.0331 | 0.2566 ± 0.0290 | 0.2566 ± 0.0290 | 0.5005 ± 0.0371 |

> Selected deployment model: **Custom CNN** (`SOUNDSENSE_MODEL_TYPE=cnn`).
> Note: ESC-50 contains 2,000 5-second clips across 50 classes; real-world microphone recordings may differ in background noise and acoustic conditions.

## Running the app

```bash
export SOUNDSENSE_MODEL_TYPE=cnn            # or panns, matching the deployed checkpoint
export SOUNDSENSE_MODEL_CHECKPOINT=models/deployment/model.pt

uvicorn api.main:app --reload --port 8000
# in another terminal:
streamlit run app/streamlit_app.py
```

Open http://localhost:8501. The frontend talks to the FastAPI backend over
HTTP, keeping all inference logic server-side.

## Docker deployment

```bash
cp .env.example .env     # adjust SOUNDSENSE_MODEL_TYPE / checkpoint path if needed
docker compose up --build
```

- Backend: http://localhost:8000 (docs at `/docs`)
- Frontend: http://localhost:8501

CPU inference is the default container configuration (simplest to run
anywhere). Optional GPU inference is possible via Docker Desktop's WSL2
backend — see the commented block in `docker-compose.yml` and
[Docker's GPU docs](https://docs.docker.com/desktop/features/gpu/).

## Testing

```bash
pytest tests/ -v
```

Covers: preprocessing edge cases (stereo, resampling, short/long/corrupted
clips, unsupported formats), both models' output shapes and PANNs
freeze/unfreeze behavior, the inference predictor (including long-clip
window aggregation), and the API's `/health`, `/predict`, `/model/info`,
`/classes` endpoints including error paths (unsupported format, too-short
audio, corrupted file, model not loaded).

## API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Backend + model status |
| `/predict` | POST | Multipart audio file → top-3 predictions |
| `/model/info` | GET | Deployed model name/version/classes/sample rate |
| `/classes` | GET | All 50 supported category names |

Full interactive docs are auto-generated by FastAPI at `/docs` once the
backend is running. `/predict` confidence scores are softmax outputs,
reported as model confidence — not calibrated probabilities (no
calibration step such as temperature scaling has been implemented).

## Attribution & license

- **ESC-50** dataset: K. J. Piczak, "ESC: Dataset for Environmental Sound
  Classification", ACM MM 2015 — licensed **CC BY-NC**. Non-commercial use
  only; keep this attribution if you redistribute results.
- **PANNs**: Q. Kong et al., "PANNs: Large-Scale Pretrained Audio Neural
  Networks for Audio Pattern Recognition" — pretrained CNN14 weights from
  the [official release](https://zenodo.org/record/3987831).
