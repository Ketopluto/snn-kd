"""
CPU smoke tests for the student architecture, distillation losses and data pipeline.

Run from src/Multiscale (no GPU or dataset needed):
    python test_architecture.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch
import torch.nn as nn
import yaml
from spikingjelly.activation_based import functional

from models import MViTTeacher, MSBlock3D, snn_student_small, snn_student_medium, snn_student_large
from losses import KnowledgeDistillationLoss, SAMDLoss
from data import VideoMixup
from data.ucf101_csv_loader import get_ucf101_csv_transforms


def test_param_counts():
    """Variants match their documented sizes."""
    for factory, low, high in [
        (snn_student_small, 2.0e6, 3.0e6),
        (snn_student_medium, 9.5e6, 12.0e6),
        (snn_student_large, 17.0e6, 21.0e6),
    ]:
        n = factory(num_classes=101).get_num_parameters()
        print(f"  {factory.__name__}: {n / 1e6:.2f}M parameters")
        assert low < n < high, f"{factory.__name__} has {n:,} parameters"


def test_forward_shapes():
    """Logits and video-time stage features for clip and direct encoding."""
    x = torch.randn(2, 3, 16, 64, 64)
    expected_frames = {'stage1': 16, 'stage2': 16, 'stage3': 8, 'stage4': 4}

    for encoding in ('clip', 'direct'):
        model = snn_student_small(num_classes=10, encoding=encoding)
        logits, features = model.forward_features(x)
        assert logits.shape == (2, 10)
        for name, frames in expected_frames.items():
            assert features[name].shape[0] == 2 and features[name].shape[2] == frames, \
                f"{encoding}/{name}: {tuple(features[name].shape)}"
        assert model(x).shape == (2, 10)


def test_identity_at_init():
    """A block whose residual branch outputs zero passes its input through unchanged."""
    block = MSBlock3D(8, 8).eval()
    for module in block.conv_bn2.modules():
        if isinstance(module, nn.BatchNorm3d):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    x = torch.randn(4, 2, 8, 2, 6, 6)  # (T, B, C, F, H, W)
    functional.reset_net(block)
    with torch.no_grad():
        assert torch.allclose(block(x), x)


def test_samd_gradient_reaches_student():
    """Feature distillation produces a non-zero loss with gradients into the backbone."""
    model = snn_student_small(num_classes=10)
    _, features = model.forward_features(torch.randn(2, 3, 16, 64, 64), ['stage3', 'stage4'])
    teacher_features = torch.randn(2, 768, 8, 7, 7)

    loss = SAMDLoss()(teacher_features, features)
    assert loss.item() > 0
    loss.backward()

    stem_grad = model.stem[0].weight.grad
    assert stem_grad is not None and stem_grad.abs().sum() > 0


def test_kd_loss_with_mixup_targets():
    """CE accepts Mixup/CutMix soft targets; SAMD is skipped without features."""
    mixup = VideoMixup(num_classes=10, mixup_alpha=0.2, cutmix_alpha=1.0)
    _, targets = mixup(torch.randn(4, 3, 8, 32, 32), torch.tensor([0, 1, 2, 3]))
    assert targets.shape == (4, 10)
    assert torch.allclose(targets.sum(dim=1), torch.ones(4))

    criterion = KnowledgeDistillationLoss(num_classes=10, label_smoothing=0.1)
    student_logits = torch.randn(4, 10, requires_grad=True)
    total, parts = criterion(student_logits, torch.randn(4, 10), None, None, targets)
    total.backward()
    assert parts['samd'] == 0.0 and student_logits.grad is not None


def test_transforms_scale():
    """uint8 frames come out as normalised floats in the same range for train and val."""
    with open(os.path.join(HERE, 'configs', 'ucf101_config_4090_large.yaml')) as f:
        config = yaml.safe_load(f)
    train_transform, val_transform = get_ucf101_csv_transforms(config)
    frames = (torch.rand(16, 3, 240, 320) * 255).to(torch.uint8)

    low, high = (0 - 0.45) / 0.225, (1 - 0.45) / 0.225
    for transform in (train_transform, val_transform):
        out = transform(frames.clone())
        assert out.dtype == torch.float32 and out.shape == (16, 3, 224, 224)
        assert out.min() >= low - 1e-3 and out.max() <= high + 1e-3, (out.min(), out.max())


def test_teacher_features():
    """MViT block tokens become a (B, C, T, H, W) volume without the CLS token."""
    teacher = MViTTeacher(num_classes=101, pretrained=False)
    assert not teacher.head_is_trained
    with torch.no_grad():
        logits = teacher(torch.randn(1, 3, 16, 224, 224))
    assert logits.shape == (1, 101)
    assert teacher.get_intermediate_features().shape == (1, 768, 8, 7, 7)


def test_spike_recording():
    """Spikes are only recorded while recording is enabled."""
    model = snn_student_small(num_classes=10).eval()
    model.record_spikes(True)
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 64, 64))
    spike_maps = model.get_spike_maps()
    assert spike_maps and all(s.dtype == torch.bool for s in spike_maps.values())

    model.record_spikes(False)
    assert not model.get_spike_maps()


if __name__ == "__main__":
    tests = [fn for name, fn in list(globals().items()) if name.startswith('test_')]
    for test in tests:
        print(f"{test.__name__}...")
        test()
    print(f"All {len(tests)} architecture tests passed!")
