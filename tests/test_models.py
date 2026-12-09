import torch

from src.models.cnn import CustomCNN
from src.models.panns import PANNsTransferModel


def test_custom_cnn_output_shape():
    model = CustomCNN(num_classes=50, sample_rate=32000)
    model.eval()
    waveform = torch.randn(4, 5 * 32000)  # batch of 4, 5s @ 32kHz
    with torch.no_grad():
        logits = model(waveform)
    assert logits.shape == (4, 50)


def test_custom_cnn_single_sample():
    model = CustomCNN(num_classes=50, sample_rate=32000)
    model.eval()
    waveform = torch.randn(1, 5 * 32000)
    with torch.no_grad():
        logits = model(waveform)
    assert logits.shape == (1, 50)


def test_panns_output_shape():
    model = PANNsTransferModel(num_classes=50, sample_rate=32000)
    model.eval()
    waveform = torch.randn(2, 5 * 32000)
    with torch.no_grad():
        logits = model(waveform)
    assert logits.shape == (2, 50)


def test_panns_freeze_backbone():
    model = PANNsTransferModel(num_classes=50)
    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert any(p.requires_grad for p in model.head.parameters())


def test_panns_unfreeze_from_block():
    model = PANNsTransferModel(num_classes=50)
    model.freeze_backbone()
    model.unfreeze_backbone(from_block=4)
    # blocks < 4 stay frozen, blocks >= 4 are trainable
    assert not any(p.requires_grad for p in model.backbone.blocks[0].parameters())
    assert all(p.requires_grad for p in model.backbone.blocks[5].parameters())


def test_cnn_gradient_flow():
    model = CustomCNN(num_classes=50)
    waveform = torch.randn(2, 5 * 32000, requires_grad=False)
    labels = torch.tensor([0, 1])
    logits = model(waveform)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms)


def test_panns_frozen_bn_stays_eval_during_train():
    model = PANNsTransferModel(num_classes=50, sample_rate=32000)
    model.freeze_backbone()
    model.train(True)

    assert not model.backbone.bn0.training
    assert not model.backbone.blocks[0].bn1.training
    assert model.head.training

    bn0_mean_before = model.backbone.bn0.running_mean.clone()
    _ = model(torch.randn(2, 5 * 32000))
    assert torch.equal(model.backbone.bn0.running_mean, bn0_mean_before)


def test_panns_load_pretrained_strict_checks(tmp_path):
    import pytest

    ref = PANNsTransferModel(num_classes=50)
    # Build a synthetic official-style state_dict (1-indexed conv_block1..6)
    synthetic = {}
    for k, v in ref.backbone.state_dict().items():
        if k.startswith("feature_extractor."):
            continue
        if k.startswith("blocks."):
            parts = k.split(".")
            parts[1] = str(int(parts[1]) + 1)
            official_k = "conv_block" + ".".join(parts[1:])
            synthetic[official_k] = v.clone()
        else:
            synthetic[k] = v.clone()

    valid_ckpt = tmp_path / "valid_cnn14.pth"
    torch.save({"model": synthetic}, valid_ckpt)
    report = ref.load_pretrained_backbone(str(valid_ckpt))
    assert report["missing"] == []
    assert report["matched"] == len(synthetic)

    # Missing required key should raise RuntimeError
    incomplete = dict(synthetic)
    incomplete.pop("bn0.weight")
    bad_ckpt = tmp_path / "incomplete_cnn14.pth"
    torch.save({"model": incomplete}, bad_ckpt)
    with pytest.raises(RuntimeError, match="missing required"):
        ref.load_pretrained_backbone(str(bad_ckpt))

    # Shape mismatch should also be treated as missing and raise RuntimeError
    mismatched = dict(synthetic)
    mismatched["bn0.weight"] = torch.zeros(1)
    shape_ckpt = tmp_path / "shape_mismatch_cnn14.pth"
    torch.save({"model": mismatched}, shape_ckpt)
    with pytest.raises(RuntimeError, match="missing required"):
        ref.load_pretrained_backbone(str(shape_ckpt))


def test_panns_uses_unclamped_log_mel_top_db_none():
    model = PANNsTransferModel(num_classes=50)
    assert model.backbone.feature_extractor.to_db.top_db is None
