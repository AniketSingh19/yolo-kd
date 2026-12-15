"""Examples. Run one at a time:  python examples/distill_example.py"""
from yolo_kd import distill

# Same family, bigger -> smaller
distill("yolo11m.pt", "yolo11s.pt", "your_dataset.yaml", epochs=100, imgsz=1280, batch=16)

# Cross version (teacher and student can be any Ultralytics-loadable models)
# distill("yolov5mu.pt", "yolo11s.pt", "your_dataset.yaml", epochs=100, imgsz=1280)
# distill("yolov8x.pt",  "yolo11s.pt", "your_dataset.yaml", epochs=100)

# Controlled baseline for measuring whether KD helps: identical code path, KD switched off
# distill("yolo11m.pt", "yolo11s.pt", "your_dataset.yaml", weight=0, epochs=100, seed=0)
