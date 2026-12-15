import pytest
from ultralytics import YOLO

from yolo_kd.features import UnsupportedModelError, head_input_indices, match_levels, probe_shapes


def test_head_indices_differ_across_versions_but_always_three():
    v8 = head_input_indices(YOLO("yolov8s.yaml").model)
    v11 = head_input_indices(YOLO("yolo11s.yaml").model)
    assert len(v8) == len(v11) == 3
    assert v8 != v11  # why hard-coded layer ids are fragile


def test_probe_restores_train_eval_flags():
    net = YOLO("yolo11n.yaml").model
    net.train()
    first_bn_flags = [m.training for m in net.modules()]
    probe_shapes(net, 64)
    assert [m.training for m in net.modules()] == first_bn_flags


def test_match_levels_by_spatial_size():
    t = [(96, 32, 32), (192, 16, 16), (384, 8, 8), (576, 4, 4)]   # 4 levels
    s = [(128, 16, 16), (256, 8, 8), (512, 4, 4)]                  # 3 levels
    assert match_levels(t, s) == [(1, 0), (2, 1), (3, 2)]
    with pytest.raises(UnsupportedModelError):
        match_levels([(8, 10, 10)], [(8, 3, 3)])
