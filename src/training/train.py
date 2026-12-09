"""Five-fold cross-validation training driver for SoundSense (PRD 5.4).

Usage:
    python -m src.training.train --config configs/cnn.yaml --model cnn
    python -m src.training.train --config configs/panns.yaml --model panns --stage 1
    python -m src.training.train --config configs/panns.yaml --model panns --stage 2 --init-from models/panns/fold1_stage1.pt

Trains across all 5 fold rotations, saves a checkpoint per fold, writes
per-fold + aggregated (mean/std) metrics, and logs everything to MLflow
when enabled.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import (
    ESC50Dataset,
    ESC50SampleConfig,
    class_mapping,
    iter_cv_folds,
    load_esc50_metadata,
    make_fold_split,
    validate_esc50,
)
from src.evaluation.evaluate import aggregate_cv_metrics, collect_predictions, compute_metrics, save_metrics
from src.models.cnn import CustomCNN
from src.models.panns import PANNsTransferModel
from src.training.trainer import get_device, save_checkpoint, train_model

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_info() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def build_model(model_name: str, cfg: dict, num_classes: int):
    feat = cfg["features"]
    data = cfg["data"]
    if model_name == "cnn":
        m = cfg["model"]
        return CustomCNN(
            num_classes=num_classes,
            sample_rate=data["sample_rate"],
            n_mels=feat["n_mels"], n_fft=feat["n_fft"], hop_length=feat["hop_length"],
            conv_channels=tuple(m["conv_channels"]), fc_hidden=m["fc_hidden"], dropout=m["dropout"],
        )
    elif model_name == "panns":
        m = cfg["model"]
        return PANNsTransferModel(
            num_classes=num_classes,
            sample_rate=data["sample_rate"],
            n_mels=feat["n_mels"], n_fft=feat["n_fft"], hop_length=feat["hop_length"],
            dropout=m["dropout"],
        )
    raise ValueError(f"Unknown model: {model_name}")


def load_compatible_state(model: torch.nn.Module, state_dict: dict) -> tuple[int, int]:
    own_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in own_state and own_state[key].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    return len(compatible), len(state_dict)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", choices=["cnn", "panns"], required=True)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1,
                         help="PANNs only: 1=frozen backbone, 2=fine-tune")
    parser.add_argument("--init-from", default=None,
                         help="PANNs stage 2: checkpoint from stage 1 to continue from")
    parser.add_argument("--folds", type=int, nargs="*", default=None,
                         help="Subset of test folds to run (default: all 5)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = get_device(cfg["training"]["device"] if args.model == "cnn" else cfg["training"]["device"])
    print(f"Device: {device} ({gpu_info()})")

    meta_df = load_esc50_metadata(cfg["data"]["meta_csv"])
    validate_esc50(cfg["data"]["audio_dir"], meta_df)
    label_to_idx = {t: i for i, t in enumerate(sorted(meta_df["target"].unique()))}
    idx_to_category = {label_to_idx[t]: c for t, c in class_mapping(meta_df).items()}

    if HAS_MLFLOW and cfg["mlflow"]["enabled"]:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    folds_to_run = args.folds or cfg["evaluation"]["folds"]
    if args.model == "panns" and args.stage == 2 and args.init_from and len(folds_to_run) > 1:
        raise ValueError(
            "--init-from cannot be reused across multiple CV folds (data leakage). "
            "Omit --init-from to auto-load fold{N}_stage1.pt per fold, or pass --folds <N> for a single fold."
        )
    fold_metrics = []
    ckpt_dir = cfg["evaluation"]["checkpoint_dir"]

    for test_fold, val_fold in iter_cv_folds(cfg["evaluation"]["folds"]):
        if test_fold not in folds_to_run:
            continue
        print(f"\n=== Fold run: test={test_fold} val={val_fold} ===")

        train_df, val_df, test_df = make_fold_split(meta_df, test_fold, val_fold)

        train_sample_cfg = ESC50SampleConfig(
            sample_rate=cfg["data"]["sample_rate"],
            window_seconds=cfg["data"]["window_seconds"],
            stride_seconds=cfg["data"]["stride_seconds"],
            augment=cfg["augmentation"]["enabled"],
            augmentation_cfg=cfg["augmentation"],
        )
        eval_sample_cfg = ESC50SampleConfig(
            sample_rate=cfg["data"]["sample_rate"],
            window_seconds=cfg["data"]["window_seconds"],
            stride_seconds=cfg["data"]["stride_seconds"],
            augment=False,
        )

        train_ds = ESC50Dataset(cfg["data"]["audio_dir"], train_df, label_to_idx, train_sample_cfg)
        val_ds = ESC50Dataset(cfg["data"]["audio_dir"], val_df, label_to_idx, eval_sample_cfg)
        test_ds = ESC50Dataset(cfg["data"]["audio_dir"], test_df, label_to_idx, eval_sample_cfg)

        batch_size = cfg["training"]["batch_size"]
        num_workers = cfg["training"]["num_workers"]
        loader_options = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "persistent_workers": num_workers > 0,
        }
        train_loader = DataLoader(train_ds, shuffle=True, **loader_options)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
        test_loader = DataLoader(test_ds, shuffle=False, **loader_options)

        model = build_model(args.model, cfg, num_classes=len(label_to_idx))

        if args.model == "panns":
            stage_cfg = cfg["training"][f"stage{args.stage}"]
            if args.stage == 1:
                report = model.load_pretrained_backbone(
                    cfg["model"]["pretrained_checkpoint"]
                )
                print(
                    f"Pretrained tensors matched: {report['matched']} "
                    f"(missing={len(report['missing'])}, unexpected={len(report['unexpected'])})"
                )
                model.freeze_backbone()
            else:
                init_ckpt_path = args.init_from or os.path.join(ckpt_dir, f"fold{test_fold}_stage1.pt")
                if not os.path.exists(init_ckpt_path):
                    raise FileNotFoundError(
                        f"Stage 2 fold {test_fold} requires Stage 1 checkpoint at '{init_ckpt_path}'. "
                        "Run Stage 1 for this fold first."
                    )
                print(f"Initializing Stage 2 fold {test_fold} from: {init_ckpt_path}")
                ckpt = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
                ckpt_meta = ckpt.get("metadata", {})
                if "test_fold" in ckpt_meta and ckpt_meta["test_fold"] != test_fold:
                    raise ValueError(
                        f"Checkpoint '{init_ckpt_path}' was trained for test_fold={ckpt_meta['test_fold']}, "
                        f"cannot initialize Stage 2 for test_fold={test_fold}."
                    )
                if "stage" in ckpt_meta and ckpt_meta["stage"] != 1:
                    raise ValueError(
                        f"Checkpoint '{init_ckpt_path}' has stage={ckpt_meta['stage']}; expected stage=1."
                    )
                report = model.load_pretrained_backbone(
                    cfg["model"]["pretrained_checkpoint"]
                )
                print(
                    f"Base pretrained tensors matched: {report['matched']} "
                    f"(missing={len(report['missing'])}, unexpected={len(report['unexpected'])})"
                )
                compatible, total = load_compatible_state(model, ckpt["state_dict"])
                print(
                    f"Stage 1 compatible tensors loaded: {compatible}/{total}; "
                    "shape-incompatible tensors retain official pretrained values"
                )
                model.unfreeze_backbone(stage_cfg.get("unfreeze_from_block"))
            lr = stage_cfg["learning_rate"]
            max_epochs = stage_cfg["max_epochs"]
            patience = stage_cfg["early_stopping_patience"]
        else:
            t = cfg["training"]
            lr, max_epochs, patience = t["learning_rate"], t["max_epochs"], t["early_stopping_patience"]

        run_ctx = mlflow.start_run(run_name=f"{args.model}_fold{test_fold}") if (HAS_MLFLOW and cfg["mlflow"]["enabled"]) else None
        if run_ctx:
            mlflow.log_params({
                "model": args.model, "test_fold": test_fold, "val_fold": val_fold,
                "lr": lr, "max_epochs": max_epochs, "batch_size": batch_size,
                "seed": cfg["seed"], "gpu": gpu_info(), "git_commit": git_commit(),
            })

        def on_epoch_end(epoch, metrics):
            print(f"Epoch {epoch:03d} | {metrics}")
            if run_ctx:
                mlflow.log_metrics(metrics, step=epoch)

        result = train_model(
            model, train_loader, val_loader, device,
            learning_rate=lr, weight_decay=cfg["training"].get("weight_decay", 1e-4),
            max_epochs=max_epochs, early_stopping_patience=patience,
            optimizer_name=cfg["training"]["optimizer"], on_epoch_end=on_epoch_end,
        )

        model.load_state_dict(result.best_state_dict)
        logits, labels = collect_predictions(model, test_loader, device)
        metrics = compute_metrics(logits, labels, num_classes=len(label_to_idx))
        metrics["test_fold"] = test_fold
        metrics["val_fold"] = val_fold
        metrics["training_seconds"] = result.training_seconds
        metrics["epochs_run"] = result.epochs_run
        fold_metrics.append(metrics)

        suffix = f"_stage{args.stage}" if args.model == "panns" else ""
        ckpt_path = os.path.join(ckpt_dir, f"fold{test_fold}{suffix}.pt")
        save_checkpoint(ckpt_path, result.best_state_dict, {
            "model": args.model, "test_fold": test_fold, "val_fold": val_fold,
            "num_classes": len(label_to_idx), "idx_to_category": idx_to_category,
            "sample_rate": cfg["data"]["sample_rate"], "seed": cfg["seed"],
            "gpu": gpu_info(), "git_commit": git_commit(),
        })
        print(f"Saved checkpoint: {ckpt_path}  |  test acc={metrics['accuracy']:.4f} "
              f"macro-F1={metrics['f1_macro']:.4f}")

        if run_ctx:
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(ckpt_path)
            mlflow.end_run()

    agg = aggregate_cv_metrics(fold_metrics)
    out = {"per_fold": fold_metrics, "aggregate": agg, "idx_to_category": idx_to_category}
    out_path = cfg["evaluation"]["metrics_out"]
    save_metrics(out_path, out)
    print(f"\n=== CV results ({args.model}, {agg['num_folds']} fold"
          f"{'s' if agg['num_folds'] != 1 else ''}) ===")
    for k, v in agg.items():
        if k == "num_folds":
            continue
        print(f"{k}: mean={v['mean']:.4f} std={v['std']:.4f}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
