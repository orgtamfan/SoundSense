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
