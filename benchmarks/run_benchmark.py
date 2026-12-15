#!/usr/bin/env python
"""Baseline-vs-KD benchmark runner.

Every arm uses the SAME student init, data, seed, epochs, imgsz, batch and hyper-parameters; only the KD
settings differ. The baseline is yolo-kd with weight=0 (identical code path, KD off). Each finished run is
appended to results.csv immediately, so a crash or reboot loses at most one run (re-run with --resume).

Example:
  python benchmarks/run_benchmark.py --data data.yaml --student yolo11s.pt \
     --arm "cwd_same,runs/teachers/yolo11m/weights/best.pt,cwd,2" \
     --arm "cwd_v8,runs/teachers/yolov8m/weights/best.pt,cwd,2" \
     --arm "mgd_same,runs/teachers/yolo11m/weights/best.pt,mgd,1" \
     --epochs 50 --imgsz 640 --batch 16 --seeds 0 1 device=0 workers=8
Extra key=value tokens are passed to YOLO.train for every arm.
Arm format: name,teacher,loss,weight[,teacher_factory]
"""
import argparse
import csv
import statistics as st
import time
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

from yolo_kd import distill

FIELDS = ["arm", "seed", "teacher", "loss", "weight", "split", "map50_95", "map50", "train_min", "kd_over_task", "best_pt"]


def parse_arm(s):
    p = s.split(",")
    if len(p) < 4:
        raise SystemExit(f"bad --arm {s!r}; expected name,teacher,loss,weight[,teacher_factory]")
    return dict(name=p[0], teacher=p[1], loss=p[2], weight=float(p[3]), factory=p[4] if len(p) > 4 else None)


def evaluate(best, data, imgsz, device):
    info = check_det_dataset(data)
    split = "test" if info.get("test") else "val"   # prefer a held-out test split (val picked best.pt)
    r = YOLO(best).val(data=data, split=split, imgsz=imgsz, device=device, verbose=False, plots=False)
    return split, float(r.box.map), float(r.box.map50)


def summarise(rows, out_md):
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    base = [float(r["map50_95"]) for r in rows if r["arm"] == "baseline"]
    lines = ["| arm | seeds | mAP50-95 (mean ± sd) | Δ vs baseline | mAP50 | train min |", "|---|---|---|---|---|---|"]
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        m = [float(r["map50_95"]) for r in rs]
        mean, sd = st.mean(m), (st.stdev(m) if len(m) > 1 else float("nan"))
        d = "-" if a == "baseline" or not base else f"{(mean - st.mean(base)) * 100:+.2f} pts"
        lines.append(f"| {a} | {len(m)} | {mean:.4f} ± {sd:.4f} | {d} | "
                     f"{st.mean(float(r['map50']) for r in rs):.4f} | {st.mean(float(r['train_min']) for r in rs):.1f} |")
    Path(out_md).write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="benchmarks/out")
    ap.add_argument("--resume", action="store_true", help="skip (arm, seed) pairs already in results.csv")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the throwaway 1-epoch warm-up run (the first run in a fresh process was observed "
                         "to differ from later identical runs, so it is not counted)")
    args, extra = ap.parse_known_args()
    train_kw = {k: yaml.safe_load(v) for k, v in (t.split("=", 1) for t in extra)}
    device = train_kw.get("device", 0)

    arms = [parse_arm(a) for a in args.arm]
    first = arms[0]
    arms.insert(0, dict(name="baseline", teacher=first["teacher"], loss="cwd", weight=0.0, factory=first["factory"]))

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    rows = list(csv.DictReader(open(csv_path))) if csv_path.exists() else []
    done = {(r["arm"], int(r["seed"])) for r in rows} if args.resume else set()
    if csv_path.exists() and not args.resume:
        raise SystemExit(f"{csv_path} exists; use --resume to continue it or choose another --out")

    if not args.no_warmup:
        print("\n===== throwaway warm-up run (not recorded) =====", flush=True)
        distill(first["teacher"], args.student, args.data, weight=0.0, teacher_factory=first["factory"], epochs=1,
                imgsz=args.imgsz, batch=args.batch, seed=0, project=str(out / "runs"), name="_warmup",
                exist_ok=True, **train_kw)

    for seed in args.seeds:                     # seed-major order: every arm gets seed 0 before any gets seed 1
        for arm in arms:
            if (arm["name"], seed) in done:
                continue
            print(f"\n===== arm={arm['name']} seed={seed} =====", flush=True)
            t0 = time.time()
            model, _ = distill(
                arm["teacher"], args.student, args.data, loss=arm["loss"], weight=arm["weight"],
                teacher_factory=arm["factory"], epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=seed, project=str(out / "runs"), name=f"{arm['name']}_s{seed}", exist_ok=True, **train_kw)
            minutes = (time.time() - t0) / 60
            best = str(model.trainer.best)
            split, m, m50 = evaluate(best, args.data, args.imgsz, device)
            hist = getattr(model.trainer, "kd_history", [])
            row = dict(arm=arm["name"], seed=seed, teacher=arm["teacher"], loss=arm["loss"], weight=arm["weight"],
                       split=split, map50_95=f"{m:.5f}", map50=f"{m50:.5f}", train_min=f"{minutes:.1f}",
                       kd_over_task=f"{hist[-1]['kd_over_task']:.3f}" if hist else "", best_pt=best)
            rows.append(row)
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
            print(f"-> {arm['name']} seed {seed}: {split} mAP50-95={m:.4f} mAP50={m50:.4f} ({minutes:.1f} min)", flush=True)
            summarise(rows, out / "results.md")


if __name__ == "__main__":
    main()
