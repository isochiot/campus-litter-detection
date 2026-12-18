"""One locked CampusTACO evaluation, or image-free recomputation from archived boxes."""

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from evaluation import bucket_of
from final_metrics import Review, coco
from predict_final import predict_one
from prepare_campustaco import SOURCE, load_split
from project_paths import RESULTS, ROOT, RUNS

OUT = RESULTS / "campustaco_final"
PRED = OUT / "predictions"
GT = OUT / "ground_truth.json"
SPEC = ROOT / "configs/campustaco_final.json"
DS = RUNS / "campustaco_v03"
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNS / "campustaco_final/settings"))
os.environ.setdefault("YOLO_OFFLINE", "true")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def save_once(path, data, check_only=False):
    if path.exists() or check_only:
        if path.read_bytes() != data:
            raise ValueError(f"Archive differs from recomputation: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def protocol(local):
    spec = json.loads(SPEC.read_text())
    if sha(SPEC) != (OUT / "protocol.sha256").read_text().split()[0]:
        raise ValueError("Changed protocol")
    for rel, value in spec["frozen_inputs"].items():
        if (local or rel.startswith(("configs/", "results/"))) and sha(ROOT / rel) != value:
            raise ValueError(rel)
    if set(spec["test_ids"]) & set(spec["train_ids"]):
        raise ValueError("Partition overlap")
    weights = {"e9": (spec["source"], spec["source_sha256"])}
    for method in spec["methods"][1:]:
        info = json.loads((OUT / "training" / f"{method}.json").read_text())
        args = yaml.safe_load((OUT / "training" / f"{method}.yaml").read_text())
        manifest = ROOT / info["manifest"]
        expected = {
            "method": method,
            "train_ids": spec["train_ids"],
            "initial_sha256": spec["source_sha256"],
            "checkpoint": "last_ema",
            "validation": False,
            "epochs": 5,
            "updates": 180,
            "train_entries": 144,
            "manifest_sha256": sha(manifest),
        }
        parents = Counter(r["parent"] for r in json.loads(manifest.read_text()))
        if (
            any(info[k] != v for k, v in expected.items())
            or any(args[k] != v for k, v in spec["train"].items())
            or parents != {i: spec["samples_per_photo"] for i in spec["train_ids"]}
        ):
            raise ValueError(f"Training differs from protocol for {method}")
        weights[method] = info["weights"], info["sha256"]
    for path, digest in weights.values():
        if (local or (ROOT / path).exists()) and sha(ROOT / path) != digest:
            raise ValueError(path)
    return spec, weights


def snapshot(spec):
    original, parts = load_split()
    test = json.loads((DS / "test/annotations.json").read_text())
    ids = spec["test_ids"]
    images = [dict(i, file_name="images/" + i["file_name"]) for i in original["images"] if i["id"] in ids]
    labels = [a for a in original["annotations"] if a["image_id"] in ids]
    if (
        sorted(int(i) for i, k in parts.items() if k == "test") != ids
        or images != test["images"]
        or labels != test["annotations"]
        or [i["id"] for i in images] != ids
    ):
        raise ValueError("Unexpected test data")
    gt = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "Litter"}],
        "info": {"protocol": sha(SPEC)},
    }
    for im in images:
        name = im["file_name"]
        digest = sha(DS / "test" / name)
        if sha(SOURCE / name.removeprefix("images/")) != digest:
            raise ValueError(name)
        gt["images"].append(
            {
                "id": im["id"],
                "file_name": name,
                "width": im["width"],
                "height": im["height"],
                "batch": Path(name).parent.name,
                "sha256": digest,
            }
        )
    for a in labels:
        if a["iscrowd"]:
            raise ValueError(a["id"])
        gt["annotations"].append(
            {
                "id": a["id"],
                "image_id": a["image_id"],
                "category_id": 1,
                "source_category": a["category_id"],
                "bbox": a["bbox"],
                "area": a["bbox"][2] * a["bbox"][3],
                "iscrowd": 0,
            }
        )
    save_once(GT, encode(gt))
    return gt


def infer(spec, weights, resume):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    if PRED.exists() and not resume:
        raise FileExistsError("Use --from-archive for scoring or --resume after an interruption")
    PRED.mkdir(exist_ok=True)
    dev = cv2.imread(str(DS / "dev/images/campus_03/000017.jpg"))
    if dev is None or not torch.cuda.is_available():
        raise RuntimeError("The development warmup image and a CUDA GPU are required")
    size = spec["inference"]["size"]
    gt = snapshot(spec)
    decoded = []
    for im in gt["images"]:
        img = cv2.imread(str(DS / "test" / im["file_name"]))
        if img is None or img.shape[:2] != (im["height"], im["width"]):
            raise ValueError(im)
        decoded.append(img)
    for method, (path, digest) in weights.items():
        for mode in spec["modes"]:
            case = f"{method}_{mode}"
            meta, npz = PRED / f"{case}.json", PRED / f"{case}.npz"
            if meta.exists() or npz.exists():
                verify(case, weights[method], spec)
                continue
            model = YOLO(str(ROOT / path))
            options = {
                "size": size,
                "sliced": mode == "slice",
                "device": "0",
                "augment": mode == "tta",
                "half": False,
            }
            for _ in range(10):
                predict_one(model, dev, **options)
            if model.predictor.model.fp16 or len(model.names) != 1:
                raise ValueError("Expected FP32 single-class inference")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            records, times, views = [], [], []
            for iid, img in zip(spec["test_ids"], decoded, strict=True):
                torch.cuda.synchronize()
                start = time.perf_counter()
                b, count = predict_one(model, img, **options)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - start))
                views.append(count)
                records.append(np.column_stack((np.full(len(b), iid, np.float32), b)))
            with npz.open("xb") as f:
                np.savez_compressed(f, boxes=np.concatenate(records), ms=times, ids=spec["test_ids"], views=views)
            save_once(
                meta,
                encode(
                    {
                        "case": case,
                        "weights": path,
                        "sha256": digest,
                        "protocol": sha(SPEC),
                        "gt": sha(GT),
                        "predictions": sha(npz),
                        "device": torch.cuda.get_device_name(),
                        "options": options,
                        "torch": str(torch.__version__),
                        "ultralytics": ultralytics.__version__,
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    }
                ),
            )
            print(case, "archived", len(times), "images", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def verify(case, weight, spec):
    path = PRED / f"{case}.npz"
    meta = json.loads((PRED / f"{case}.json").read_text())
    required = {
        "case": case,
        "weights": weight[0],
        "sha256": weight[1],
        "protocol": sha(SPEC),
        "gt": sha(GT),
        "predictions": sha(path),
    }
    if any(meta[key] != val for key, val in required.items()):
        raise ValueError(case)
    with np.load(path) as f:
        ids, boxes, ms, views = f["ids"].tolist(), f["boxes"], f["ms"], f["views"]
    if (
        ids != spec["test_ids"]
        or ms.shape != (len(ids),)
        or views.shape != ms.shape
        or min(ms) <= 0
        or not np.isfinite(ms).all()
        or boxes.shape[1] != 7
        or not np.isfinite(boxes).all()
        or not set(boxes[:, 0]).issubset(ids)
        or np.any(boxes[:, 6] != 0)
        or np.any(views != 3)
        and case.endswith("_tta")
        or np.any(views != 1)
        and case.endswith("_single")
        or np.any(views < 2)
        and case.endswith("_slice")
    ):
        raise ValueError(case)
    return boxes.tolist(), dict(zip(ids, ms.tolist())), dict(zip(ids, views.tolist()))


def normalize(raw):
    scales = {i["id"]: 640 / max(i["width"], i["height"]) for i in raw["images"]}
    gt = dict(raw, images=[], annotations=[])
    for im in raw["images"]:
        s = scales[im["id"]]
        gt["images"].append(dict(im, width=im["width"] * s, height=im["height"] * s))
    for a in raw["annotations"]:
        bbox = [v * scales[a["image_id"]] for v in a["bbox"]]
        gt["annotations"].append(dict(a, bbox=bbox, area=bbox[2] * bbox[3]))
    return gt, scales


def score(gt, rows, scales, ms, views, cutoffs):
    ids = [i["id"] for i in gt["images"]]
    dets = []
    for iid, x, y, x2, y2, conf, _ in rows:
        if iid in ids and x2 > x and y2 > y:
            s = scales[iid]
            dets.append(
                {
                    "image_id": int(iid),
                    "bbox": [x * s, y * s, (x2 - x) * s, (y2 - y) * s],
                    "score": conf,
                    "category_id": 1,
                }
            )
    metrics = coco(gt, dets)
    review = Review(gt, dets)
    base = {
        "images": len(ids),
        "instances": len(gt["annotations"]),
        "small_gt": review.targets["small"],
        "AP50": metrics["AP50"],
        "AP": metrics["AP"],
        "APs": metrics["APs"],
        "median_ms": float(np.median([ms[i] for i in ids])),
        "p95_ms": float(np.percentile([ms[i] for i in ids], 95)),
        "mean_views": float(np.mean([views[i] for i in ids])),
    }
    for cutoff in cutoffs:
        point = review.point(cutoff, cutoff)
        hits = {i: [] for i in ids}
        fp = Counter()
        for iid, _, _, aid in review.match(cutoff, cutoff):
            if aid is None:
                fp[iid] += 1
            else:
                hits[iid].append(aid)
        details = []
        for im in gt["images"]:
            iid = im["id"]
            anns = [a for a in gt["annotations"] if a["image_id"] == iid]
            small = {a["id"] for a in anns if bucket_of(a["area"]) == "small"}
            details.append(
                {
                    "image_id": iid,
                    "batch": im["batch"],
                    "tp": len(hits[iid]),
                    "fp": fp[iid],
                    "fn": len(anns) - len(hits[iid]),
                    "small_tp": len(small.intersection(hits[iid])),
                    "hits": sorted(hits[iid]),
                    "misses": sorted({a["id"] for a in anns} - set(hits[iid])),
                    "small_ids": sorted(small),
                    "ms": ms[iid],
                    "views": views[iid],
                }
            )
        point = {k: point[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "fp_image", "small")}
        yield dict(**base, cutoff=cutoff, **point, small_tp=sum(d["small_tp"] for d in details)), details


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def evaluate(spec, weights, check_only):
    gt, scales = normalize(json.loads(GT.read_text()))
    if list(scales) != spec["test_ids"] or gt["info"]["protocol"] != sha(SPEC):
        raise ValueError("Ground truth differs from protocol")
    review = Review(gt, [])
    if (len(scales), len(gt["annotations"]), review.targets["small"], len(review.empty)) != (16, 22, 10, 0):
        raise ValueError("Unexpected CampusTACO v0.3 partition")
    summary, by_image = [], []
    for method, weight in weights.items():
        for mode in spec["modes"]:
            rows, ms, views = verify(f"{method}_{mode}", weight, spec)
            for batch in ("pooled", "campus_01", "campus_02"):
                images = [i for i in gt["images"] if batch in ("pooled", i["batch"])]
                ids = {i["id"] for i in images}
                subset = dict(
                    gt, images=images, annotations=[a.copy() for a in gt["annotations"] if a["image_id"] in ids]
                )
                for result, details in score(subset, rows, scales, ms, views, spec["evaluation"]["scores"]):
                    summary.append(dict(method=method, mode=mode, batch=batch, **result))
                    if batch == "pooled":
                        by_image.extend(
                            dict(method=method, mode=mode, cutoff=result["cutoff"], **r) for r in details
                        )
    save_once(OUT / "comparison.csv", csv_bytes(summary), check_only)
    save_once(OUT / "per_image.csv", csv_bytes(by_image), check_only)
    save_once(OUT / "metrics.json", encode(summary), check_only)
    print(f"Verified {len(summary)} rows and {len(by_image)} image records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-archive", action="store_true", help="Verify published tables offline without photos")
    group.add_argument("--infer", action="store_true", help="Only for the first full run")
    group.add_argument("--resume", action="store_true", help="Continue after the last completed case")
    args = ap.parse_args()
    plan, checkpoints = protocol(not args.from_archive)
    if not args.from_archive:
        infer(plan, checkpoints, args.resume)
    evaluate(plan, checkpoints, args.from_archive)
