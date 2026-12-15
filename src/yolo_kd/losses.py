"""Feature distillation losses and the per-level adapters they need."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def cwd_loss(student: torch.Tensor, teacher: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Channel-Wise Distillation (Shu et al., ICCV 2021).

    Each channel is turned into a distribution over spatial positions; the student
    is trained to match the teacher's distribution (KL divergence). Insensitive to
    absolute feature magnitude, which is why it suits cross-architecture pairs.
    """
    s, t = student.float(), teacher.float()
    n, c, h, w = s.shape
    s = s.reshape(-1, h * w) / tau
    t = t.reshape(-1, h * w) / tau
    p_t = F.softmax(t, dim=1)
    loss = (p_t * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum() * (tau ** 2)
    return loss / (n * c)


class MGDLoss(nn.Module):
    """Masked Generative Distillation (Yang et al., ECCV 2022).

    Randomly masks the (aligned) student map and asks a small conv generator to
    reconstruct the teacher map.
    """

    def __init__(self, s_ch: int, t_ch: int, alpha: float = 2e-5, mask_ratio: float = 0.65):
        super().__init__()
        self.alpha, self.mask_ratio = alpha, mask_ratio
        self.align = nn.Conv2d(s_ch, t_ch, 1) if s_ch != t_ch else nn.Identity()
        self.generate = nn.Sequential(
            nn.Conv2d(t_ch, t_ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(t_ch, t_ch, 3, padding=1)
        )

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        s = self.align(student)
        n, _, h, w = s.shape
        keep = (torch.rand(n, 1, h, w, device=s.device) <= 1 - self.mask_ratio).to(s.dtype)
        recon = self.generate(s * keep)
        return F.mse_loss(recon.float(), teacher.float(), reduction="sum") / n * self.alpha


class FeatureDistiller(nn.Module):
    """One loss + one adapter per matched level; returns the mean loss over levels.

    Adapters are created eagerly (channel counts come from a dry-run probe) so they
    can be handed to the optimizer *before* training starts.
    """

    def __init__(self, loss: str, channels: Sequence[Tuple[int, int]], tau=1.0, mgd_alpha=2e-5, mgd_lambda=0.65):
        super().__init__()
        self.kind, self.tau = loss, tau
        if loss == "cwd":
            self.align = nn.ModuleList(
                [nn.Identity() if s == t else nn.Conv2d(s, t, 1) for s, t in channels]
            )
        elif loss == "mgd":
            self.mgd = nn.ModuleList([MGDLoss(s, t, mgd_alpha, mgd_lambda) for s, t in channels])
        else:
            raise ValueError(loss)

    def forward(self, s_feats: Sequence[torch.Tensor], t_feats: Sequence[torch.Tensor]) -> torch.Tensor:
        total = 0.0
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            if self.kind == "cwd":
                s = self.align[i](s)
                if s.shape[-2:] != t.shape[-2:]:  # only if multi-scale training changed sizes
                    s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)
                total = total + cwd_loss(s, t, self.tau)
            else:
                total = total + self.mgd[i](s, t)
        return total / len(s_feats)
