"""Find and tap the feature maps that feed a YOLO Detect head.

Every Ultralytics detector (YOLOv3u/v5u/v8/v9/v10/11/12...) ends in a head whose
``.f`` attribute lists the layers it reads from. Those are the P3/P4/P5 maps.
Tapping *those* (instead of hard-coded layer numbers like [15, 18, 21]) is what
makes the same code work across versions and sizes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn


class UnsupportedModelError(RuntimeError):
    pass


class _StopForward(Exception):
    """Raised from a hook to skip the rest of a forward pass."""


def unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP / DataParallel / torch.compile wrappers."""
    while True:
        if hasattr(model, "module") and isinstance(model.module, nn.Module):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


def head_input_indices(model: nn.Module) -> List[int]:
    """Absolute layer indices of the maps that feed the Detect head, in head order."""
    net = unwrap(model)
    layers = getattr(net, "model", None)
    if layers is None or not hasattr(layers, "__getitem__"):
        raise UnsupportedModelError(f"{type(net).__name__} is not an Ultralytics layer-list model.")
    f = getattr(layers[-1], "f", None)
    if f is None:
        raise UnsupportedModelError("Last layer has no `.f` attribute; cannot locate head inputs.")
    f = [f] if isinstance(f, int) else list(f)
    last = len(layers) - 1
    return [j if j >= 0 else last + j for j in f]


class FeatureTap:
    """Forward hooks that capture the head-input feature maps."""

    def __init__(self, model: nn.Module, indices: Optional[Sequence[int]] = None, stop_early: bool = False):
        self.net = unwrap(model)
        self.indices = list(indices) if indices is not None else head_input_indices(self.net)
        self.stop_early = stop_early
        self._last = max(self.indices)
        self._store: Dict[int, torch.Tensor] = {}
        self._handles: list = []

    def attach(self) -> "FeatureTap":
        for i in sorted(set(self.indices)):
            self._handles.append(self.net.model[i].register_forward_hook(self._make_hook(i)))
        return self

    def _make_hook(self, i: int):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                self._store[i] = output
            if self.stop_early and i == self._last:
                raise _StopForward
        return hook

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._store.clear()

    def clear(self) -> None:
        self._store.clear()

    def collect(self) -> List[torch.Tensor]:
        missing = [i for i in self.indices if i not in self._store]
        if missing:
            raise UnsupportedModelError(f"Layers {missing} did not output a plain tensor.")
        feats = [self._store[i] for i in self.indices]
        self._store.clear()
        return feats

    def run(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward ``x`` and return the tapped maps (stops early if configured)."""
        self._store.clear()
        try:
            self.net(x)
        except _StopForward:
            pass
        return self.collect()


def probe_shapes(model: nn.Module, imgsz: int = 128) -> List[Tuple[int, int, int]]:
    """(C, H, W) of each head-input map, via one tiny dummy forward pass.

    Leaves the model's train/eval flags exactly as they were.
    """
    net = unwrap(model)
    flags = [(m, m.training) for m in net.modules()]
    net.eval()
    tap = FeatureTap(net, stop_early=True).attach()
    try:
        p = next(net.parameters())
        x = torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype)
        with torch.no_grad():
            feats = tap.run(x)
    finally:
        tap.detach()
        for m, was_training in flags:
            m.training = was_training
    return [tuple(f.shape[1:]) for f in feats]


def match_levels(t_shapes, s_shapes) -> List[Tuple[int, int]]:
    """Pair teacher/student levels that have the same spatial size (same stride).

    Returns [(teacher_level, student_level), ...]. Handles heads with a different
    number of levels (e.g. a P2 or P6 head) by pairing only the shared strides.
    """
    s_by_hw = {tuple(s[1:]): i for i, s in enumerate(s_shapes)}
    pairs = []
    for ti, t in enumerate(t_shapes):
        si = s_by_hw.get(tuple(t[1:]))
        if si is not None:
            pairs.append((ti, si))
    if not pairs:
        raise UnsupportedModelError(
            f"No feature levels share a spatial size (teacher {t_shapes}, student {s_shapes})."
        )
    return pairs
