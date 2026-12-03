"""Select the best-performing model (by mean CV macro-F1) and copy its
retrained-on-all-data checkpoint to models/deployment/model.pt (PRD 5.4, 7.1).

Usage:
    python scripts/select_deployment_model.py \
        --cnn-metrics reports/metrics/cnn_eval.json \
        --panns-metrics reports/metrics/panns_eval.json \
        --cnn-checkpoint models/cnn/final_full_data.pt \
        --panns-checkpoint models/panns/final_full_data_stage2.pt
"""
import argparse
import json
import os
import shutil


def mean_macro_f1(metrics_path: str) -> float:
    with open(metrics_path) as f:
        data = json.load(f)
    return data["aggregate"]["f1_macro"]["mean"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-metrics", required=True)
    parser.add_argument("--panns-metrics", required=True)
    parser.add_argument("--cnn-checkpoint", required=True)
    parser.add_argument("--panns-checkpoint", required=True)
    parser.add_argument("--out", default="models/deployment/model.pt")
    args = parser.parse_args()

    cnn_f1 = mean_macro_f1(args.cnn_metrics)
    panns_f1 = mean_macro_f1(args.panns_metrics)

    print(f"Custom CNN  mean macro-F1: {cnn_f1:.4f}")
    print(f"PANNs CNN14 mean macro-F1: {panns_f1:.4f}")

    if panns_f1 >= cnn_f1:
        winner, checkpoint = "panns", args.panns_checkpoint
    else:
        winner, checkpoint = "cnn", args.cnn_checkpoint

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copy(checkpoint, args.out)
    print(f"\nSelected: {winner} -> copied {checkpoint} to {args.out}")
    print(f"Set SOUNDSENSE_MODEL_TYPE={winner} in your .env / docker-compose environment.")


if __name__ == "__main__":
    main()
