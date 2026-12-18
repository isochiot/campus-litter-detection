"""Run one extended experiment, preserving the original E5 runs and validation rules."""

import argparse
import csv
import hashlib
import json
import os
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("YOLO_OFFLINE", "true")

from project_paths import RESULTS, ROOT, RUNS
from train_final import extend_p2

OUT = RUNS / "extended"
SOURCE = "runs/final/source/weights/best.pt"
SHARED = {"initial": SOURCE, "epochs": 20, "imgsz": 640, "batch": 16, "multi_scale": 0.0, "lr0": 0.0005}
LONG = {"epochs": 100, "imgsz": 640, "batch": 16, "multi_scale": 0.15, "lr0": 0.0015}
JOBS = {
    "e7_n100": {**LONG, "initial": "weights/yolo11n.pt"},
    "e8_s100": {**LONG, "initial": "weights/yolo11s.pt"},
    "e9_high": {
        **SHARED,
        "initial": "selected_640",
        "imgsz": 1280,
        "epochs": 40,
        "patience": 12,
        "batch": 4,
    },
    "control20": SHARED,
    "e10_tiles": {**SHARED, "dataset": "ext_tiles", "epochs": 10, "warmup_epochs": 0.5, "close_mosaic": 2},
    "e11_p2": {**SHARED, "p2": True},
    "e12_paste": {**SHARED, "dataset": "ext_paste", "epochs": 10, "warmup_epochs": 0.5, "close_mosaic": 2},
    "e13_neg": {**SHARED, "dataset": "ext_neg", "epochs": 18},
    "e14_joint": {**SHARED, "dataset": "ext_joint"},
    "e15_broad": {**LONG, "initial": SOURCE, "dataset": "e5_broad", "epochs": 16, "lr0": 0.001},
}

for repeat_seed in (43, 44):
    JOBS[f"e9_seed{repeat_seed}"] = {**JOBS["e9_high"], "seed": repeat_seed}


def select_640():
    """Choose E9's parent by AP50 on the same de-duplicated validation images."""
    scores = json.loads((RESULTS / "final/metrics.json").read_text())
    by_weight = {SOURCE: scores["source"]["validation"]["metrics"]["AP50"]}
    for key in ("e7_n100", "e8_s100"):
        metric = json.loads((RESULTS / "extended/scores" / f"{key}.json").read_text())
        by_weight[f"runs/extended/{key}/weights/best.pt"] = metric["validation"]["metrics"]["AP50"]
    return max(by_weight, key=by_weight.get)


def train(job, device):
    import torch
    from ultralytics import YOLO

    config = JOBS[job].copy()
    out = OUT / job
    if out.exists():
        raise FileExistsError(f"Refusing to replace {out}")
    origin = config.pop("initial")
    initial = ROOT / (select_640() if origin == "selected_640" else origin)
    if not initial.is_file():
        raise FileNotFoundError(initial)
    dataset = config.pop("dataset", "e5_1")
    model = YOLO(str(initial))
    if config.pop("p2", False):
        model = extend_p2(model)
    params = {
        "data": str(ROOT / "data" / dataset / "data.yaml"),
        "optimizer": "AdamW",
        "warmup_epochs": 1.0,
        "warmup_bias_lr": 0.01,
        "close_mosaic": 4,
        "workers": 4,
        "amp": True,
        "cache": "ram",
        "seed": 42,
        "nbs": 64,
        "project": str(OUT),
        "name": job,
        "plots": False,
        "verbose": False,
        "val": True,
        "device": device,
    }
    params.update(config)
    start = perf_counter()
    model.train(**params)
    seconds = perf_counter() - start
    with (out / "results.csv").open() as f:
        history = list(csv.DictReader(f))
    best = max(history, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    info = {
        "seconds": seconds,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "strides": model.model.stride.tolist(),
        "initial": str(initial.relative_to(ROOT)),
        "initial_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "epochs": len(history),
        "best_epoch": int(best["epoch"]),
        "val_ap": float(best["metrics/mAP50-95(B)"]),
        "val_ap50": float(best["metrics/mAP50(B)"]),
        "sha256": hashlib.sha256((out / "weights/best.pt").read_bytes()).hexdigest(),
    }
    (out / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=JOBS)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    train(args.job, args.device)
