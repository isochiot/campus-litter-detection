"""E5 paired predictions, from decoded images, with single-image latency measurements."""

import argparse
import hashlib
import json
import os
import shutil
import time

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from project_paths import RESULTS, ROOT, RUNS

OUT = RESULTS / "final"
# Every row fixes the checkpoint, dataset, inference resolution and tiling.
CASES = {
    "source": ("source", "e5_1", 640, False),
    "control": ("control", "e5_1", 640, False),
    "up": ("control", "e5_1", 1280, False),
    "high": ("high", "e5_1", 1280, False),
    "tta": ("high", "e5_1", 1280, False),
    "down": ("high", "e5_1", 640, False),
    "p2": ("p2", "e5_1", 640, False),
    "ten": ("ten", "e5_10", 640, False),
    "transfer": ("source", "campus", 640, False),
    "transfer_tile": ("source", "campus", 640, True),
    "adapt": ("adapt", "campus", 640, False),
    "adapt_tile": ("adapt", "campus", 640, True),
    "transfer_high": ("high", "campus", 1280, False),
    "adapt_high": ("adapt_high", "campus", 1280, False),
    "bottles": ("ten", "campus", 640, False),
    "retention": ("adapt", "e5_1", 640, False),
}


def offsets(length, side):
    """Anchor the last tile to the far edge, allowing more overlap there."""
    end = max(0, length - side)
    return list(range(0, end, int(0.8 * side))) + [end]


def views(image, sliced):
    h, w = image.shape[:2]
    crops, origins = [image], [(0, 0)]
    if sliced:
        side = max(2, round(max(h, w) / 2))
        for y in offsets(h, side):
            for x in offsets(w, side):
                crops.append(image[y : y + side, x : x + side])
                origins.append((x, y))
    return crops, origins


def predict_one(model, image, size, sliced, device, augment=False, *, half=False):
    import torch
    from torchvision.ops import nms

    crops, origins = views(image, sliced)
    preds = model.predict(
        crops,
        imgsz=size,
        device=device,
        rect=False,
        conf=0.001,
        iou=0.7,
        max_det=300,
        verbose=False,
        batch=len(crops),
        augment=augment,
        **({"quantize": 16} if half else {}),
    )
    boxes = []
    for result, (x, y) in zip(preds, origins, strict=True):
        b = result.boxes.data
        if x or y:
            b = b + b.new_tensor([x, y, x, y, 0, 0])
        boxes.append(b)
    boxes = torch.cat(boxes)
    if sliced:
        boxes = boxes[nms(boxes[:, :4], boxes[:, 4], 0.5)[:300]]
    return boxes.cpu().numpy(), len(crops) * (3 if augment else 1)


def archive_labels(dataset):
    """Keep the exact COCO evaluation inputs with the predictions for offline use."""
    dest = OUT / "ground_truth" / dataset
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src = ROOT / "data" / dataset / f"gt_coco_{split}.json"
        shutil.copyfile(src, dest / src.name)


def infer(case, device, *, config=None, out=OUT, weight=None, half=False):
    import cv2
    import torch
    from ultralytics import YOLO

    job, dataset, size, sliced = config or CASES[case]
    ds = ROOT / "data" / dataset
    weight = weight or RUNS / "final" / job / "weights/best.pt"
    model = YOLO(str(weight))
    cuda = device != "cpu"
    augment = case == "tta" or case.endswith("_tta")
    info = {
        "weights": str(weight.relative_to(ROOT)),
        "sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
        "dataset": dataset,
        "imgsz": size,
        "sliced": sliced,
        "augment": augment,
        "device": torch.cuda.get_device_name() if cuda else device,
    }
    if half:
        info["half"] = True
    for part in ("val", "test"):
        gt = json.loads((ds / f"gt_coco_{part}.json").read_text())
        if len(gt["categories"]) > 1:
            expected = {cat["id"] - 1: cat["name"] for cat in gt["categories"]}
            if model.names != expected:
                raise ValueError("The category order is inconsistent with the checkpoint.")
        records, times, counts = [], [], []
        for im in gt["images"]:
            img = cv2.imread(str(ds / "images" / part / im["file_name"]))
            if img is None or img.shape[:2] != (im["height"], im["width"]):
                raise ValueError(im)
            if not times:
                for _ in range(10):
                    predict_one(model, img, size, sliced, device, augment, half=half)
                if model.predictor.model.fp16 != half:
                    raise ValueError("The actual inference precision differs from the requested precision.")
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            b, count = predict_one(model, img, size, sliced, device, augment, half=half)
            if case == "bottles":
                bottle = next(k for k, v in model.names.items() if v == "Bottle")
                b = b[b[:, 5] == bottle]
                b[:, 5] = 0
            if cuda:
                torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
            counts.append(count)
            # Compact archive in native image xyxy, confidence, zero-based class.
            records.append(np.column_stack((np.full(len(b), im["id"], np.float32), b)))
        info[part] = {
            "images": len(times),
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(np.mean(times)),
            "views": float(np.mean(counts)),
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        }
        np.savez_compressed(
            out / "predictions" / f"{case}_{part}.npz",
            boxes=np.concatenate(records),
            ms=times,
            views=counts,
            ids=[im["id"] for im in gt["images"]],
        )
        print(case, part, info[part], flush=True)
    (out / "predictions" / f"{case}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    for dataset in {CASES[name][1] for name in args.cases}:
        archive_labels(dataset)
    for name in args.cases:
        infer(name, args.device)
