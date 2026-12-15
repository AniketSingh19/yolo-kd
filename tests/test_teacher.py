import pytest

import ultralytics
from yolo_kd.teacher import TeacherLoadError, load_yolo_strict


class _FakeYOLO:
    """Mimics Ultralytics silently swapping a legacy yolov5 checkpoint for yolov5mu.pt."""
    def __init__(self, weights):
        self.ckpt_path = "/somewhere/" + ("yolov5mu.pt" if "yolov5m.pt" in weights else weights.split("/")[-1])


def test_silent_weight_substitution_is_refused(monkeypatch):
    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    with pytest.raises(TeacherLoadError, match="NOT loaded"):
        load_yolo_strict("/data/my_custom_yolov5m.pt".replace("my_custom_", ""))   # -> yolov5m.pt
    assert load_yolo_strict("/data/yolo11m.pt").ckpt_path.endswith("yolo11m.pt")   # normal files pass
