"""yolo-kd: knowledge distillation between any two Ultralytics YOLO models."""

from .api import distill, inspect_pair
from .config import KDConfig
from .trainer import KDTrainer

__all__ = ["distill", "inspect_pair", "KDConfig", "KDTrainer"]
__version__ = "0.1.0"
