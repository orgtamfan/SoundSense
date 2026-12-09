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


def load_and_validate_metrics(metrics_path: str, expected_folds: int = 5) -> dict:
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    with open(metrics_path) as f:
        data = json.load(f)
    agg = data.get("aggregate", {})
    f1_entry = agg.get("f1_macro")
    if not isinstance(f1_entry, dict) or "mean" not in f1_entry:
        raise ValueError(f"Metrics file '{metrics_path}' is missing aggregate.f1_macro.")
    values = f1_entry.get("values", [])
    if len(values) != expected_folds:
        raise ValueError(
            f"Metrics file '{metrics_path}' has {len(values)} folds; expected {expected_folds} complete CV folds."
        )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-metrics", required=True)
    parser.add_argument("--panns-metrics", required=True)
    parser.add_argument("--cnn-checkpoint", required=True)
    parser.add_argument("--panns-checkpoint", required=True)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--out", default="models/deployment/model.pt")
    args = parser.parse_args()

    cnn_data = load_and_validate_metrics(args.cnn_metrics, args.expected_folds)
    panns_data = load_and_validate_metrics(args.panns_metrics, args.expected_folds)
    cnn_f1 = cnn_data["aggregate"]["f1_macro"]["mean"]
    panns_f1 = panns_data["aggregate"]["f1_macro"]["mean"]

    print(f"Custom CNN  mean macro-F1: {cnn_f1:.4f}")
    print(f"PANNs CNN14 mean macro-F1: {panns_f1:.4f}")

    if panns_f1 >= cnn_f1:
        winner, checkpoint, metrics_file = "panns", args.panns_checkpoint, args.panns_metrics
        winner_f1 = panns_f1
    else:
        winner, checkpoint, metrics_file = "cnn", args.cnn_checkpoint, args.cnn_metrics
        winner_f1 = cnn_f1

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Winning checkpoint not found: {checkpoint}")

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(checkpoint, args.out)

    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(
            {
                "selected_model": winner,
                "source_checkpoint": checkpoint,
                "benchmark_metrics": metrics_file,
                "mean_macro_f1": winner_f1,
                "expected_folds": args.expected_folds,
            },
            f,
            indent=2,
        )

    print(f"\nSelected: {winner} -> copied {checkpoint} to {args.out}")
    print(f"Wrote deployment metadata to {metadata_path}")
    print(f"Set SOUNDSENSE_MODEL_TYPE={winner} in your .env / docker-compose environment.")


if __name__ == "__main__":
    main()
