"""Public Python API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .config import KDConfig


def distill(
    teacher: str,
    student: str,
    data: str,
    *,
    loss: str = "cwd",
    weight: Optional[float] = None,
    warmup_epochs: float = 3.0,
    tau: float = 1.0,
    teacher_factory: Optional[str] = None,
    **train_args: Any,
):
    """Distil ``teacher`` into ``student``. Extra kwargs go straight to ``YOLO.train``.

    Returns ``(student_yolo, results)``. The output weights are ordinary Ultralytics
    checkpoints, so ``YOLO(best_pt).export(format="onnx", imgsz=1280)`` just works.
    """
    from .teacher import load_yolo_strict
    from .trainer import KDTrainer

    KDConfig(
        teacher=teacher, loss=loss, weight=weight, warmup_epochs=warmup_epochs,
        tau=tau, teacher_factory=teacher_factory,
    ).resolved().to_env()
    model = load_yolo_strict(student)
    results = model.train(data=data, trainer=KDTrainer, **train_args)
    return model, results


def inspect_pair(teacher: str, student: str, imgsz: int = 256, teacher_factory: Optional[str] = None) -> List[Dict]:
    """Dry-run a pair (no training): show which levels get distilled and where adapters are needed."""
    from .features import match_levels, probe_shapes
    from .teacher import load_teacher, load_yolo_strict

    t = load_teacher(KDConfig(teacher=teacher, teacher_factory=teacher_factory))
    t_shapes = t.shapes(imgsz)
    s_shapes = probe_shapes(load_yolo_strict(student).model, imgsz)
    paired = dict(match_levels(t_shapes, s_shapes))
    rows = []
    for ti, (tc, th, _) in enumerate(t_shapes):
        si = paired.get(ti)
        rows.append({
            "stride": imgsz // th,
            "teacher_ch": tc,
            "student_ch": s_shapes[si][0] if si is not None else None,
            "adapter": None if si is None else ("1x1 conv" if s_shapes[si][0] != tc else "none"),
            "distilled": si is not None,
        })
    return rows
