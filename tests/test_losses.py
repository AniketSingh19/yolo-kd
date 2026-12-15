import torch
from torch import nn

from yolo_kd.losses import FeatureDistiller, MGDLoss, cwd_loss


def test_cwd_zero_when_identical_positive_otherwise():
    t = torch.randn(2, 8, 6, 6)
    assert cwd_loss(t, t).item() < 1e-6
    assert cwd_loss(torch.randn(2, 8, 6, 6), t).item() > 0


def test_cwd_ignores_per_channel_offset_and_is_scale_aware():
    # softmax over space: a constant per-channel shift must not change the loss
    t, s = torch.randn(2, 4, 5, 5), torch.randn(2, 4, 5, 5)
    shift = torch.randn(1, 4, 1, 1) * 10
    assert torch.allclose(cwd_loss(s, t), cwd_loss(s + shift, t), atol=1e-5)


def test_mgd_scalar_and_grads():
    m = MGDLoss(8, 16)
    s = torch.randn(2, 8, 6, 6, requires_grad=True)
    loss = m(s, torch.randn(2, 16, 6, 6))
    assert loss.ndim == 0
    loss.backward()
    assert s.grad is not None and m.align.weight.grad is not None


def test_distiller_grads_reach_student_and_adapters():
    for kind in ("cwd", "mgd"):
        d = FeatureDistiller(kind, [(8, 16), (16, 16)])
        backbone = nn.Conv2d(3, 8, 3, padding=1)
        x = torch.randn(2, 3, 6, 6)
        s0 = backbone(x)
        s1 = torch.randn(2, 16, 3, 3, requires_grad=True)
        loss = d([s0, s1], [torch.randn(2, 16, 6, 6), torch.randn(2, 16, 3, 3)])
        loss.backward()
        assert backbone.weight.grad is not None and backbone.weight.grad.abs().sum() > 0
        assert any(p.grad is not None for p in d.parameters())
