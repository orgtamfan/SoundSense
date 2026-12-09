import json
import sys

import pytest

from scripts.select_deployment_model import load_and_validate_metrics, main as select_main


def _write_metrics(path, values):
    with open(path, "w") as f:
        json.dump(
            {
                "aggregate": {
                    "num_folds": len(values),
                    "f1_macro": {"mean": sum(values) / len(values), "std": 0.0, "values": values},
                }
            },
            f,
        )


def test_load_and_validate_metrics_rejects_incomplete(tmp_path):
    p = tmp_path / "partial.json"
    _write_metrics(p, [0.5, 0.6])
    with pytest.raises(ValueError, match="expected 5 complete CV folds"):
        load_and_validate_metrics(str(p), expected_folds=5)


def test_select_deployment_model_writes_metadata(tmp_path, monkeypatch):
    cnn_m = tmp_path / "cnn_eval.json"
    panns_m = tmp_path / "panns_eval.json"
    _write_metrics(cnn_m, [0.55, 0.56, 0.57, 0.58, 0.59])
    _write_metrics(panns_m, [0.65, 0.66, 0.67, 0.68, 0.69])

    cnn_ckpt = tmp_path / "cnn.pt"
    panns_ckpt = tmp_path / "panns.pt"
    cnn_ckpt.write_bytes(b"cnn")
    panns_ckpt.write_bytes(b"panns")

    out_ckpt = tmp_path / "deploy" / "model.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_deployment_model.py",
            "--cnn-metrics", str(cnn_m),
            "--panns-metrics", str(panns_m),
            "--cnn-checkpoint", str(cnn_ckpt),
            "--panns-checkpoint", str(panns_ckpt),
            "--out", str(out_ckpt),
        ],
    )
    select_main()

    assert out_ckpt.read_bytes() == b"panns"
    meta = json.loads((tmp_path / "deploy" / "metadata.json").read_text())
    assert meta["selected_model"] == "panns"
    assert meta["expected_folds"] == 5
