"""Retrain the selected model architecture on ALL ESC-50 data for deployment
(PRD 5.4: "the selected deployment model can be retrained using all
available recordings ... training duration informed by the cross-validation
experiments. The cross-validation results must remain the reported
benchmark.").

One fold is still held out purely to drive early stopping (not reported as
a benchmark number); the resulting checkpoint is meant for production use,
not for the comparison table.

Usage:
    python scripts/train_final.py --config configs/cnn.yaml --model cnn \
        --epochs 30 --out models/cnn/final_full_data.pt
"""
import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.getcwd())

from src.data.dataset import ESC50Dataset, ESC50SampleConfig, class_mapping, load_esc50_metadata, validate_esc50
from src.training.train import build_model, gpu_info, git_commit, set_seed
from src.training.trainer import get_device, save_checkpoint, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", choices=["cnn", "panns"], required=True)
    parser.add_argument("--epochs", type=int, default=30,
                         help="Informed by the mean epochs_run across the 5 CV folds")
    parser.add_argument("--held-out-fold", type=int, default=5,
                         help="Fold used only for early stopping, not reported as a benchmark")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = get_device(cfg["training"]["device"])

    meta_df = load_esc50_metadata(cfg["data"]["meta_csv"])
    validate_esc50(cfg["data"]["audio_dir"], meta_df)
    label_to_idx = {t: i for i, t in enumerate(sorted(meta_df["target"].unique()))}
    idx_to_category = {label_to_idx[t]: c for t, c in class_mapping(meta_df).items()}

    train_df = meta_df[meta_df["fold"] != args.held_out_fold].reset_index(drop=True)
    val_df = meta_df[meta_df["fold"] == args.held_out_fold].reset_index(drop=True)

    train_cfg = ESC50SampleConfig(
        sample_rate=cfg["data"]["sample_rate"], window_seconds=cfg["data"]["window_seconds"],
        stride_seconds=cfg["data"]["stride_seconds"], augment=cfg["augmentation"]["enabled"],
        augmentation_cfg=cfg["augmentation"],
    )
    val_cfg = ESC50SampleConfig(
        sample_rate=cfg["data"]["sample_rate"], window_seconds=cfg["data"]["window_seconds"],
        stride_seconds=cfg["data"]["stride_seconds"], augment=False,
    )

    train_ds = ESC50Dataset(cfg["data"]["audio_dir"], train_df, label_to_idx, train_cfg)
    val_ds = ESC50Dataset(cfg["data"]["audio_dir"], val_df, label_to_idx, val_cfg)

    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model = build_model(args.model, cfg, num_classes=len(label_to_idx))
    if args.model == "panns":
        report = model.load_pretrained_backbone(cfg["model"]["pretrained_checkpoint"])
        print(f"Pretrained tensors matched: {report['matched']}")
        if report["matched"] == 0:
            raise RuntimeError("No pretrained PANNs weights were loaded.")
        model.unfreeze_backbone()  # final model fine-tunes fully, informed by stage comparison

    lr = cfg["training"]["learning_rate"] if args.model == "cnn" else cfg["training"]["stage2"]["learning_rate"]
    result = train_model(
        model, train_loader, val_loader, device,
        learning_rate=lr, max_epochs=args.epochs, early_stopping_patience=max(5, args.epochs // 4),
        optimizer_name=cfg["training"]["optimizer"],
    )

    save_checkpoint(args.out, result.best_state_dict, {
        "model": args.model, "trained_on": "all_folds_except_holdout",
        "held_out_fold": args.held_out_fold, "num_classes": len(label_to_idx),
        "idx_to_category": idx_to_category, "sample_rate": cfg["data"]["sample_rate"],
        "seed": cfg["seed"], "gpu": gpu_info(), "git_commit": git_commit(),
    })
    print(f"Saved final deployment checkpoint to {args.out}")


if __name__ == "__main__":
    main()
