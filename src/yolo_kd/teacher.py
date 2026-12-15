"""Frozen teachers. Anything that can return P3/P4/P5-style feature maps works."""

from __future__ import annotations

import importlib
from typing import List, Tuple

import torch

from .config import KDConfig
from .features import FeatureTap


class TeacherLoadError(RuntimeError):
    pass


def load_yolo_strict(weights: str):
    """``YOLO(weights)`` but refuses Ultralytics' silent weight substitution.

    For legacy checkpoints (e.g. a custom ultralytics/yolov5 ``yolov5m.pt``) the ultralytics package
    quietly downloads and loads the COCO ``yolov5mu.pt`` instead. That would make your custom model
    be replaced by a different one without any error, so we check the file actually loaded.
    """
    import os

    from ultralytics import YOLO

    yolo = YOLO(weights)
    w = str(weights)
    loaded = getattr(yolo, "ckpt_path", None)
    if w.endswith(".pt") and loaded and os.path.basename(str(loaded)) != os.path.basename(w):
        raise TeacherLoadError(
            f"'{w}' was NOT loaded: ultralytics substituted '{loaded}' (a different, COCO-trained model). "
            "This happens for checkpoints trained with the original ultralytics/yolov5 repo. Use "
            "teacher_factory='yolo_kd.contrib.yolov5_repo:make' with YOLOV5_REPO set (see README), or "
            "retrain/convert with the ultralytics package."
        )
    return yolo


class UltralyticsTeacher:
    """Any model the installed `ultralytics` can load (v3u/v5u/v8/v9/v10/11/12/...)."""

    def __init__(self, weights: str, early_exit: bool = True):
        from ultralytics.utils import LOGGER

        try:
            yolo = load_yolo_strict(weights)
        except TeacherLoadError:
            raise
        except Exception as e:  # noqa: BLE001 - re-raised with guidance
            raise TeacherLoadError(
                f"Could not load teacher '{weights}': {e}\n"
                "Notes: original ultralytics/yolov5 (anchor-based) checkpoints are not loadable by the "
                "`ultralytics` package - use the converted 'yolov5mu.pt' family instead, or supply a "
                "`teacher_factory` (see README)."
            ) from e
        if str(weights).endswith((".yaml", ".yml")):
            LOGGER.warning("[yolo-kd] Teacher built from a YAML has RANDOM weights. Use trained weights.")
        self.name = str(weights)
        self.net = yolo.model.float().eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self._tap = FeatureTap(self.net, stop_early=early_exit).attach()

    def to(self, device) -> "UltralyticsTeacher":
        self.net.to(device)
        return self

    @torch.no_grad()
    def shapes(self, imgsz: int) -> List[Tuple[int, int, int]]:
        p = next(self.net.parameters())
        feats = self._tap.run(torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype))
        return [tuple(f.shape[1:]) for f in feats]

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self._tap.run(x)

    def close(self) -> None:
        self._tap.detach()


class CustomTeacher:
    """Wrap any object exposing ``features(x) -> list[Tensor]`` (ordered P3, P4, P5, ...)."""

    def __init__(self, obj):
        if not hasattr(obj, "features"):
            raise TeacherLoadError("teacher_factory must return an object with a `features(x)` method.")
        self.obj, self.name = obj, type(obj).__name__

    def to(self, device) -> "CustomTeacher":
        if hasattr(self.obj, "to"):
            self.obj.to(device)
        return self

    @torch.no_grad()
    def features(self, x):
        return list(self.obj.features(x))

    def shapes(self, imgsz: int):
        dev = getattr(self.obj, "device", "cpu")
        return [tuple(f.shape[1:]) for f in self.features(torch.zeros(1, 3, imgsz, imgsz, device=dev))]

    def close(self) -> None:
        pass


def load_teacher(cfg: KDConfig):
    if cfg.teacher_factory:
        mod_name, _, fn_name = cfg.teacher_factory.partition(":")
        factory = getattr(importlib.import_module(mod_name), fn_name)
        return CustomTeacher(factory(cfg.teacher))
    return UltralyticsTeacher(cfg.teacher, early_exit=cfg.early_exit)
