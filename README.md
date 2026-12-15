# yolo-kd

Feature-level knowledge distillation between **any two Ultralytics YOLO models**: bigger → smaller,
and across versions (e.g. YOLOv5 → YOLO11, YOLOv8 → YOLO11, YOLO11m → YOLO11s).
It is a plain add-on to stock `ultralytics` (no fork, no patched files), and the output is an
ordinary YOLO checkpoint you can export like any other.

```bash
pip install -e .            # needs a working torch + ultralytics
yolo-kd inspect --teacher yolov5mu.pt --student yolo11s.pt --imgsz 1280      # 2-second dry run
yolo-kd distill --teacher yolo11m.pt --student yolo11s.pt --data data.yaml \
    epochs=100 imgsz=1280 batch=16 device=0                                  # extra key=value go to YOLO.train
```
```python
from yolo_kd import distill
model, results = distill("yolov5mu.pt", "yolo11s.pt", "data.yaml", epochs=100, imgsz=1280)
# then, as usual:
# YOLO("runs/detect/train/weights/best.pt").export(format="onnx", imgsz=1280)
```

## How it works (and why it is version-agnostic)

Every Ultralytics detector ends in a head that reads three feature maps (P3/P4/P5). yolo-kd finds
those maps from the head's own `.f` attribute (so no hard-coded layer numbers; they differ per
version: YOLOv8 → 15/18/21, YOLO11 → 16/19/22), pairs teacher/student levels **by spatial size**
(same stride), and trains the student to match the teacher there:

* **Loss:** `cwd` (Channel-Wise Distillation, default) or `mgd` (Masked Generative Distillation).
* **Channel mismatch:** a learned 1×1 conv per level maps student channels → teacher channels.
  Adapters are created *before* the optimizer so they actually train, and are discarded after
  training. Saved weights contain only the student.
* **Different head depth** (e.g. a P2 teacher with 4 levels): only shared strides are distilled.
* **Class counts don't have to match**: only features are distilled, not class logits.
* **Warm-up:** KD weight ramps up over `warmup_epochs`.

Distillation is added by wrapping the student model's `loss()` for the duration of training and
removed afterwards; `best.pt` / `last.pt` are hook-free (this is tested).

## Compatibility

| | Status |
|---|---|
| YOLOv3u, v5u (`yolov5mu.pt`), v8, v9, v10, 11, 12 as teacher/student | Layer pairing verified for all of these; training verified with real weights for v5u/v8/v9/11 pairs |
| Custom model trained with the **original `ultralytics/yolov5` repo** | Not loadable by `ultralytics`, which would silently swap in COCO `yolov5mu.pt`; yolo-kd detects and refuses that. Use the YOLOv5-repo teacher below (tested with `yolov5m.pt` → YOLO11s and YOLO11m) |
| Detection task | Supported. Segment/pose/OBB would need a different base trainer (not done) |
| ultralytics | Tested on **8.4.33** and **8.4.231** |
| Multi-GPU (DDP) | Implemented (config travels via env var, adapter grads are all-reduced) but **untested** |
| `resume=True` | Untested; adapters would restart from scratch |

### Teacher trained with the original yolov5 repo
```bash
git clone https://github.com/ultralytics/yolov5 && export YOLOV5_REPO=$PWD/yolov5
pip install pandas seaborn
yolo-kd distill --teacher my_yolov5m.pt --teacher-factory yolo_kd.contrib.yolov5_repo:make \
    --student yolo11s.pt --data data.yaml epochs=100 imgsz=1280
```
Only load checkpoints you trust (unpickling). A teacher trained with the `ultralytics` package
(`yolov5mu`) needs none of this.

Custom teacher (anything that is not an Ultralytics model): give `teacher_factory="pkg.mod:fn"`;
`fn(teacher_arg)` must return an object with `features(x) -> [P3, P4, P5, ...]` (and optionally `.to(device)`).

## Does it improve accuracy? Measure it

The tests prove KD is wired in and active (see below), **not** that it raises mAP on your data;
that depends on teacher quality, data and weight. The code gives you a clean A/B: `weight=0` runs the
identical code path with KD off.

```bash
yolo-kd distill ... --weight 0  seed=0 name=baseline
yolo-kd distill ... --weight 2  seed=0 name=kd
```
Each epoch logs `kd_log.csv` with `kd_over_task` (KD loss relative to the YOLO loss). With real
pretrained weights the default weight gave ≈0.05–0.15. If it stays far below ~0.05 raise `--weight`;
if KD dominates (>0.5) lower it. Best results need a teacher that is actually good on *your* data
(fine-tune the teacher on your dataset first), and train the student with the same `imgsz`.

## Tests

`pytest` runs on CPU with random-init models and synthetic data (no downloads). Beyond unit tests it checks that:
KD loss is >0 every epoch, adapters are in the optimizer and change, an A/B run with identical seeds differs
*only* when KD is on (control diff = exactly 0), and saved checkpoints contain no hooks/adapters.

## Limitations
* Distillation needs teacher and student to be fed the same images, so the teacher forward adds
  compute per step (it stops after its last needed layer, skipping the head).
* Feature KD only; no logit/box-level distillation.
* Licensed AGPL-3.0 because it builds on Ultralytics (AGPL-3.0).
