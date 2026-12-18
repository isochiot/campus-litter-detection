"""Run one or more E5 training jobs. The branches share a validation-selected source."""

import argparse
import json
import os
from copy import deepcopy
from math import log
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("YOLO_OFFLINE", "true")

from project_paths import ROOT, RUNS

OUTPUT = RUNS / "final"
JOBS = {
    # name: (dataset, input size, epochs, batch, multi-scale jitter, initial LR)
    "source": ("e5_1", 640, 24, 16, 0.15, 0.0015),
    "control": ("e5_1", 640, 8, 4, 0.0, 0.0005),
    "high": ("e5_1", 1280, 8, 4, 0.0, 0.0005),
    "p2": ("e5_1", 640, 8, 4, 0.0, 0.0005),
    "ten": ("e5_10", 640, 16, 16, 0.15, 0.001),
    "adapt": ("campus", 640, 20, 4, 0.0, 0.0008),
    "adapt_high": ("campus", 1280, 20, 4, 0.0, 0.0008),
}


def extend_p2(source):
    """Add one top-down P2 branch without disturbing any trained P3--P5 layer."""
    import torch
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(42)
    base = source.model
    cfg = deepcopy(base.yaml)
    assert base.stride.tolist() == [8, 16, 32] and cfg["head"][-1][0] == [16, 19, 22]
    cfg["head"][-1:] = [
        [16, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],
        [[25, 16, 19, 22], 1, "Detect", ["nc"]],
    ]
    net = DetectionModel(cfg, nc=1, verbose=False)
    net.model[:23].load_state_dict(base.model[:23].state_dict())
    head, old = net.model[-1], base.model[-1]
    # The checkpoint may use a wider classification tower inherited from COCO.
    # P2 and P3 both have 64 input channels. Initialize both from trained P3.
    for attr in ("cv2", "cv3"):
        towers = getattr(old, attr)
        setattr(head, attr, torch.nn.ModuleList([deepcopy(towers[i]) for i in (0, 0, 1, 2)]))
    with torch.no_grad():
        head.cv3[0][-1].bias.sub_(log(4.0))  # 4x as many candidate cells
    assert net.stride.tolist() == [4, 8, 16, 32]
    net.names = base.names
    source.model = net
    return source


def train(job, device):
    import torch
    from ultralytics import YOLO

    dataset, size, epochs, batch, jitter, lr = JOBS[job]
    out = OUTPUT / job
    if out.exists():
        raise FileExistsError(f"Refusing to replace {out}")
    source = ROOT / "weights/yolo11n.pt" if job == "source" else OUTPUT / "source/weights/best.pt"
    if job == "adapt_high":
        source = OUTPUT / "high/weights/best.pt"
    model = YOLO(str(source))
    if job == "p2":
        model = extend_p2(model)
    start = perf_counter()
    model.train(
        data=str(ROOT / "data" / dataset / "data.yaml"),
        epochs=epochs,
        imgsz=size,
        batch=batch,
        device=device,
        multi_scale=jitter,
        optimizer="AdamW",
        lr0=lr,
        warmup_epochs=1.0,
        warmup_bias_lr=0.01,
        close_mosaic=min(4, epochs // 3),
        workers=4,
        amp=True,
        cache="ram" if job in ("source", "ten") else False,
        seed=42,
        nbs=16 if dataset == "campus" else 64,
        project=str(OUTPUT),
        name=job,
        plots=False,
        verbose=False,
        val=True,
    )
    duration = perf_counter() - start
    info = {
        "seconds": duration,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "strides": model.model.stride.tolist(),
        "initial": str(source.relative_to(ROOT)),
    }
    (out / "training.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=JOBS)
    ap.add_argument("--device", default="0")
    opts = ap.parse_args()
    train(opts.job, opts.device)
