# Backend image: FastAPI inference service (CPU by default, PRD 11.2)
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
COPY configs/ configs/

ENV SOUNDSENSE_MODEL_TYPE=cnn \
    SOUNDSENSE_MODEL_CHECKPOINT=models/deployment/model.pt \
    SOUNDSENSE_DEVICE=cpu

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
