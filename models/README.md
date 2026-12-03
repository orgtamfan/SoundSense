# Model checkpoints

Not committed to Git (see `.gitignore`). Expected structure once you train:

```
models/
├── pretrained/   # official PANNs CNN14 weights (see main README for the download command)
├── cnn/          # per-fold CNN checkpoints from src/training/train.py (fold1.pt ... fold5.pt)
├── panns/        # per-fold PANNs checkpoints (fold{N}_stage1.pt, fold{N}_stage2.pt)
└── deployment/   # the single selected checkpoint the API serves (model.pt)
```

Use `scripts/select_deployment_model.py` to promote the best checkpoint
(by mean cross-validation macro-F1) to `models/deployment/model.pt`.
