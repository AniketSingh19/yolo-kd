"""Teacher backend for checkpoints trained with the ORIGINAL ultralytics/yolov5 repo.

The `ultralytics` package cannot load those files, so we load them with the yolov5 repo's own code and
tap the same three head-input maps. Setup:

    git clone https://github.com/ultralytics/yolov5 && export YOLOV5_REPO=$PWD/yolov5
    pip install pandas seaborn            # imported by the yolov5 repo
    yolo-kd distill --teacher my_yolov5m.pt --teacher-factory yolo_kd.contrib.yolov5_repo:make \\
        --student yolo11s.pt --data data.yaml

SECURITY: loading a .pt unpickles arbitrary code. We pass weights_only=False (needed by the yolov5 repo
on recent PyTorch), so only use checkpoints you trust.
"""

from __future__ import annotations

import os
import sys

import torch

from ..features import FeatureTap


class YoloV5RepoTeacher:
    def __init__(self, weights: str):
        repo = os.environ.get("YOLOV5_REPO", "")
        if not os.path.isfile(os.path.join(repo, "models", "experimental.py")):
            raise RuntimeError(
                "Set YOLOV5_REPO to a clone of https://github.com/ultralytics/yolov5 "
                f"(got {repo!r})."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from models.experimental import attempt_load  # yolov5 repo module

        real_load = torch.load
        torch.load = lambda *a, **k: real_load(*a, **{**k, "weights_only": False})
        try:
            net = attempt_load(weights, device="cpu", inplace=True, fuse=False)
        finally:
            torch.load = real_load
        self.net = net.float().eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.device = "cpu"
        self._tap = FeatureTap(self.net, stop_early=True).attach()

    def to(self, device):
        self.net.to(device)
        self.device = device
        return self

    @torch.no_grad()
    def features(self, x):
        return self._tap.run(x)


def make(weights: str) -> YoloV5RepoTeacher:
    return YoloV5RepoTeacher(weights)
