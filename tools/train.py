#!/usr/bin/env python3
"""Fine-tune a YOLO detector on the converted TACO dataset.

Defaults are tuned for a 4 GB laptop GPU (RTX 3050): small model, 640 input,
AMP on, few dataloader workers. Every run writes to runs/detect/<name> so the
weights, curves and args.yaml stay together and are reproducible.

Example:
    python tools/train.py --data data/yolo_1cls/data.yaml --name taco_1cls_y11n
    python tools/train.py --data data/yolo_1cls_full/data.yaml --name taco_full_y11n --epochs 100 --patience 25
"""

from __future__ import annotations

import argparse
import sys

from project_paths import ROOT, RUNS, model_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="lower to 8 if the GPU runs out of memory")
    ap.add_argument("--workers", type=int, default=4, help="Windows dataloader workers; >8 often breaks")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="taco_run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision (uses more VRAM)")
    args = ap.parse_args()

    data = ROOT / args.data
    if not data.is_file():
        print(f"找不到 data.yaml: {data}")
        return 2

    from ultralytics import YOLO
    import torch

    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu {torch.cuda.get_device_name(0)}  "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    model = YOLO(model_path(args.model))
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        amp=not args.no_amp,
        patience=args.patience,
        seed=args.seed,
        project=str(RUNS / "detect"),
        name=args.name,
        exist_ok=False,
        resume=args.resume,
        plots=True,
        val=True,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
