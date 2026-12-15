"""KDTrainer: a stock Ultralytics DetectionTrainer plus feature distillation.

How it plugs in (all verified against the Ultralytics training loop):

* The loop computes loss via ``model.loss(batch, preds)`` / ``model(batch)``. There is no
  trainer-level ``criterion()``; so we wrap the *student model's* ``loss`` method.
* Adapter layers are created inside ``build_optimizer`` and added as an extra param group,
  so they are trained (they must exist before the optimizer does).
* Hooks and the ``loss`` wrapper are installed on ``on_train_start``, i.e. *after* the EMA
  copy has been made. The EMA model (which is what gets validated and saved) therefore
  stays a clean, hook-free model: ``best.pt`` / ``last.pt`` are ordinary YOLO checkpoints.
"""

from __future__ import annotations

import csv
from typing import Optional

import torch
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, RANK

from .config import KDConfig
from .features import FeatureTap, head_input_indices, match_levels, probe_shapes, unwrap
from .losses import FeatureDistiller
from .teacher import load_teacher

PROBE_IMGSZ = 128  # tiny dry-run used to discover channel counts / strides


class KDTrainer(DetectionTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, kd: Optional[KDConfig] = None):
        self._kd_ready = False
        super().__init__(cfg, overrides, _callbacks)
        self.kd = (kd or KDConfig.from_env()).resolved()
        self._teacher = None
        self._distiller = None
        self._pairs = []
        self._tap = None
        self._net = None
        self._orig_loss = None
        self._scale = 1.0
        self._acc = None
        self.kd_history = []
        self._kd_ready = True

    # ------------------------------------------------------------------ setup
    def build_optimizer(self, model, *args, **kwargs):
        optimizer = super().build_optimizer(model, *args, **kwargs)
        self._setup_distiller(model)
        params = list(self._distiller.parameters())
        if params:  # adapters must be in the optimizer or they never learn
            optimizer.add_param_group({"params": params, "weight_decay": 0.0})
        return optimizer

    def _setup_distiller(self, model):
        net = unwrap(model)
        device = next(net.parameters()).device
        self._teacher = load_teacher(self.kd).to(device)

        s_shapes = probe_shapes(net, PROBE_IMGSZ)
        t_shapes = self._teacher.shapes(PROBE_IMGSZ)
        self._pairs = match_levels(t_shapes, s_shapes)
        channels = [(s_shapes[si][0], t_shapes[ti][0]) for ti, si in self._pairs]
        self._distiller = FeatureDistiller(
            self.kd.loss, channels, self.kd.tau, self.kd.mgd_alpha, self.kd.mgd_lambda
        ).to(device)

        strides = [PROBE_IMGSZ // s_shapes[si][1] for _, si in self._pairs]
        LOGGER.info(
            f"[yolo-kd] teacher={self._teacher.name} loss={self.kd.loss} weight={self.kd.weight} "
            f"levels(strides)={strides} channels(student->teacher)={channels}"
        )
        if len(self._pairs) < min(len(t_shapes), len(s_shapes)):
            LOGGER.warning("[yolo-kd] Some feature levels have no counterpart and are skipped.")

    # ---------------------------------------------------------- event routing
    def run_callbacks(self, event: str):
        super().run_callbacks(event)
        if not getattr(self, "_kd_ready", False):
            return
        if event == "on_train_start":
            self._kd_start()
        elif event == "on_train_epoch_start":
            self._kd_epoch_start()
        elif event == "on_train_epoch_end":
            self._kd_epoch_end()
        elif event == "on_train_end":
            self._kd_stop()

    def _kd_start(self):
        self._net = unwrap(self.model)
        self._tap = FeatureTap(self._net).attach()
        self._orig_loss = self._net.loss
        self._net.loss = self._kd_loss  # instance attribute shadows the class method
        self._acc = torch.zeros(3, device=next(self._net.parameters()).device)
        self._n_batches = 0

    def _kd_epoch_start(self):
        w = self.kd.warmup_epochs
        self._scale = 1.0 if w <= 0 else min(1.0, (self.epoch + 1) / (w + 1))
        self._acc.zero_()
        self._n_batches = 0

    def _kd_stop(self):
        if self._net is not None:
            self._net.__dict__.pop("loss", None)  # restore the class method
        if self._tap is not None:
            self._tap.detach()
        if self._teacher is not None:
            self._teacher.close()
        self._net = self._tap = None

    # ------------------------------------------------------------- the actual KD
    def _kd_loss(self, batch, preds=None):
        loss, items = self._orig_loss(batch, preds)
        if self.kd.weight == 0 or not (self._net.training and torch.is_grad_enabled()):
            self._tap.clear()
            return loss, items

        s_all = self._tap.collect()  # populated by the student forward that just ran
        imgs = batch["img"]
        t_all = self._teacher.features(imgs)
        s = [s_all[si] for _, si in self._pairs]
        t = [t_all[ti] for ti, _ in self._pairs]

        raw = self._distiller(s, t)
        kd = raw * (self.kd.weight * self._scale * imgs.shape[0])  # same batch scaling as YOLO's loss

        self._acc += torch.stack([raw.detach(), kd.detach(), loss.detach().sum()])
        self._n_batches += 1

        # YOLO's loss is a vector (box, cls, dfl) that the trainer sums; add KD once, not per element.
        total = loss + kd if loss.ndim == 0 else torch.cat([loss[:1] + kd, loss[1:]])
        return total, items

    # --------------------------------------------------------------- multi-GPU
    def optimizer_step(self):
        # Adapters live outside the DDP-wrapped module, so average their grads ourselves.
        if self._distiller is not None and getattr(self, "world_size", 1) > 1:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                for p in self._distiller.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad /= self.world_size
        super().optimizer_step()

    # ----------------------------------------------------------------- logging
    def _kd_epoch_end(self):
        if not self._n_batches:
            return
        raw, kd, task = (self._acc / self._n_batches).tolist()
        row = {
            "epoch": self.epoch + 1, "kd_raw": raw, "kd_weighted": kd, "task_loss": task,
            "kd_over_task": kd / max(task, 1e-12), "kd_scale": self._scale,
        }
        self.kd_history.append(row)
        LOGGER.info(
            f"[yolo-kd] epoch {row['epoch']}: kd={kd:.3f} task={task:.3f} "
            f"ratio={row['kd_over_task']:.2f} scale={self._scale:.2f}"
        )
        if RANK in {-1, 0}:
            path = self.save_dir / "kd_log.csv"
            new = not path.exists()
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
