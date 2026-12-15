"""Command line: ``yolo-kd distill ...`` and ``yolo-kd inspect ...``."""

from __future__ import annotations

import argparse
import sys

import yaml


def _kv(tokens):
    out = {}
    for tok in tokens:
        if "=" not in tok:
            raise SystemExit(f"Unrecognised argument {tok!r}; extra train args must look like key=value")
        k, v = tok.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="yolo-kd", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("distill", help="train a student with a teacher")
    d.add_argument("--teacher", required=True)
    d.add_argument("--student", required=True)
    d.add_argument("--data", required=True)
    d.add_argument("--loss", default="cwd", choices=["cwd", "mgd"])
    d.add_argument("--weight", type=float, default=None)
    d.add_argument("--warmup-epochs", type=float, default=3.0)
    d.add_argument("--tau", type=float, default=1.0)
    d.add_argument("--teacher-factory", default=None)

    i = sub.add_parser("inspect", help="dry-run a teacher/student pair (no training)")
    i.add_argument("--teacher", required=True)
    i.add_argument("--student", required=True)
    i.add_argument("--imgsz", type=int, default=256)
    i.add_argument("--teacher-factory", default=None)

    args, extra = ap.parse_known_args(argv)

    if args.cmd == "inspect":
        from .api import inspect_pair

        rows = inspect_pair(args.teacher, args.student, args.imgsz, args.teacher_factory)
        print(f"{'stride':>6} {'teacher_ch':>10} {'student_ch':>10}  adapter    distilled")
        for r in rows:
            print(f"{r['stride']:>6} {r['teacher_ch']:>10} {str(r['student_ch']):>10}  "
                  f"{str(r['adapter']):<9}  {r['distilled']}")
        return 0

    from .api import distill

    distill(
        args.teacher, args.student, args.data, loss=args.loss, weight=args.weight,
        warmup_epochs=args.warmup_epochs, tau=args.tau, teacher_factory=args.teacher_factory,
        **_kv(extra),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
