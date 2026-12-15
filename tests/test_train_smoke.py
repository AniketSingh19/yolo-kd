"""End-to-end CPU smoke tests (random-init models, synthetic data, no downloads)."""

import pytest
import torch
from ultralytics import YOLO

from yolo_kd import KDConfig, KDTrainer

# nbs=batch + warmup_epochs=0 -> one real optimizer step per batch (default nbs=64 would take only 1 step)
TRAIN = dict(epochs=3, imgsz=128, batch=8, nbs=8, warmup_epochs=0, workers=0, device="cpu", amp=False, plots=False,
             pretrained=False, verbose=False, exist_ok=True, seed=0, deterministic=False)


class Recording(KDTrainer):
    """KDTrainer that remembers the adapters' initial weights so the test can prove they train."""

    def _kd_start(self):
        super()._kd_start()
        Recording.initial = [p.detach().clone() for p in self._distiller.parameters()]
        Recording.final_params = list(self._distiller.parameters())


@pytest.mark.parametrize("loss", ["cwd", "mgd"])
def test_cross_version_distillation_runs_and_is_active(tiny_dataset, tmp_path, loss):
    KDConfig(teacher="yolov8s.yaml", loss=loss, warmup_epochs=1).resolved().to_env()   # v8 teacher
    student = YOLO("yolo11n.yaml")                                                     # v11 student
    student.train(data=tiny_dataset, trainer=Recording, project=str(tmp_path), name=loss, **TRAIN)
    tr = student.trainer

    # 1) KD actually contributed to the loss, every epoch
    assert len(tr.kd_history) == TRAIN["epochs"]
    assert all(r["kd_weighted"] > 0 for r in tr.kd_history)
    # 2) warm-up ramp is applied
    assert tr.kd_history[0]["kd_scale"] < tr.kd_history[-1]["kd_scale"] == 1.0
    # 3) adapters are in the optimizer and learned something
    assert Recording.initial, "expected adapters (channel counts differ between v8s and v11n)"
    moved = [(a - b.detach()).abs().max().item() for a, b in zip(Recording.initial, Recording.final_params)]
    assert max(moved) > 0
    # 4) log file written
    assert (tr.save_dir / "kd_log.csv").exists()

    # 5) checkpoints are ordinary, hook-free YOLO models
    for name in ("last.pt", "best.pt"):
        m = YOLO(str(tr.save_dir / "weights" / name))
        assert "loss" not in m.model.__dict__, "KD loss wrapper leaked into the checkpoint"
        assert all(len(mod._forward_hooks) == 0 for mod in m.model.modules()), "hooks leaked into checkpoint"
        assert not any("align" in k or "mgd" in k for k in m.model.state_dict()), "adapters leaked"
        m.predict(source=torch.zeros(1, 3, 128, 128), imgsz=128, device="cpu", verbose=False)

    # 6) wrapper removed after training: class method restored
    assert "loss" not in tr.model.__dict__


def test_weight_zero_is_plain_training(tiny_dataset, tmp_path):
    KDConfig(teacher="yolov8s.yaml", weight=0).resolved().to_env()
    m = YOLO("yolo11n.yaml")
    m.train(data=tiny_dataset, trainer=KDTrainer, project=str(tmp_path), name="w0", **{**TRAIN, "epochs": 1})
    assert m.trainer.kd_history == []
