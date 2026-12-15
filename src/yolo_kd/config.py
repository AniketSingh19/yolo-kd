"""KD configuration.

The config travels through an environment variable so that it survives
Ultralytics' multi-GPU (DDP) launcher, which re-creates the trainer in a
subprocess from only ``cfg`` and ``overrides`` (custom constructor arguments
and unknown override keys are not forwarded).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

ENV_VAR = "YOLO_KD_CONFIG"
LOSSES = ("cwd", "mgd")

# Starting points only. The per-epoch kd/task ratio is logged so you can tune.
DEFAULT_WEIGHT = {"cwd": 2.0, "mgd": 1.0}


@dataclass
class KDConfig:
    teacher: str                              # weights path / name, or arg for teacher_factory
    loss: str = "cwd"                         # "cwd" | "mgd"
    weight: Optional[float] = None            # None -> DEFAULT_WEIGHT[loss]
    warmup_epochs: float = 3.0                # KD weight ramps linearly up over this many epochs
    tau: float = 1.0                          # CWD softmax temperature
    mgd_alpha: float = 2e-5                   # MGD loss scale (from the MGD paper/code)
    mgd_lambda: float = 0.65                  # MGD masking ratio
    early_exit: bool = True                   # stop teacher forward after its last tapped layer
    teacher_factory: Optional[str] = None     # "pkg.module:callable" for non-Ultralytics teachers

    def resolved(self) -> "KDConfig":
        if self.loss not in LOSSES:
            raise ValueError(f"kd loss must be one of {LOSSES}, got {self.loss!r}")
        if self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")
        if self.weight is None:
            self.weight = DEFAULT_WEIGHT[self.loss]
        if self.weight < 0:
            raise ValueError("weight must be >= 0")
        return self

    def to_env(self) -> None:
        os.environ[ENV_VAR] = json.dumps(asdict(self))

    @classmethod
    def from_env(cls) -> "KDConfig":
        raw = os.environ.get(ENV_VAR)
        if not raw:
            raise RuntimeError(
                "KDTrainer needs a KD config. Use yolo_kd.distill(...) / the `yolo-kd` CLI, "
                f"or pass kd=KDConfig(...) / set ${ENV_VAR}."
            )
        return cls(**json.loads(raw))
