"""Fixed-budget two-fold experiment restricted to CampusTACO v0.3 development IDs 1516..1533.

Use --stage controls, --stage augmented and --stage mild, or --stage all in a fresh checkout.
Use --stage score to recompute the table offline from the compact prediction archive.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

from project_paths import ROOT

DEV = ROOT / "runs/campustaco_v03/dev"
AUG = ROOT / "data/campustaco_aug"
SOURCE = ROOT / "runs/extended/e9_high/weights/best.pt"
RUN = ROOT / "runs/campustaco_pilot"
OUT = ROOT / "results/campustaco_pilot"
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(RUN / "settings"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import yaml
from final_metrics import Review, coco
from predict_final import predict_one

FOLDS = {"A": list(range(1516, 1527)), "B": list(range(1527, 1534))}
IDS = FOLDS["A"] + FOLDS["B"]
CUTOFFS = (0.25, 0.475)
METHODS = ("e9", "repeat", "augmented", "mild")
SIZE = 1280
TRAIN = {
    "epochs": 5,
    "imgsz": SIZE,
    "batch": 4,
    "nbs": 4,
    "optimizer": "AdamW",
    "lr0": 0.0001,
    "lrf": 0.2,
    "warmup_epochs": 0.5,
    "warmup_bias_lr": 0.0,
    "freeze": 10,
    "amp": True,
    "seed": 42,
    "deterministic": True,
    "mosaic": 0.0,
    "close_mosaic": 0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "multi_scale": 0.0,
    "erasing": 0.0,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.005,
    "hsv_s": 0.15,
    "hsv_v": 0.15,
    "cache": False,
    "workers": 2,
    "patience": 0,
    "plots": False,
    "verbose": False,
    "val": False,
    "save": False,
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_name(iid):
    if iid not in IDS:
        raise ValueError(iid)
    return f"{iid - 1499:06d}"


def original(iid):
    stem = "campus_03/" + image_name(iid)
    return DEV / "images" / (stem + ".jpg"), DEV / "labels" / (stem + ".txt")


def ground_truth():
    source = json.loads((DEV / "annotations.json").read_text())
    by_id = {i["id"]: i for i in source["images"]}
    if sorted(by_id) != IDS or len(source["images"]) != 18 or len(source["annotations"]) != 23:
        raise ValueError("Unexpected development split")
    gt = {"info": {}, "images": [], "annotations": [], "categories": [{"id": 1, "name": "Litter"}]}
    for iid in IDS:
        im = by_id[iid]
        path = original(iid)[0]
        if im["file_name"] != str(path.relative_to(DEV)):
            raise ValueError(im["file_name"])
        gt["images"].append({"id": iid, "width": im["width"], "height": im["height"], "sha256": sha(path)})
    for a in source["annotations"]:
        if a["image_id"] not in IDS or a["iscrowd"]:
            raise ValueError(a["id"])
        x, y, w, h = a["bbox"]
        gt["annotations"].append(
            {
                "id": a["id"],
                "image_id": a["image_id"],
                "category_id": 1,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            }
        )
    return gt


def examples(iid, method):
    if method == "repeat":
        return [original(iid)] * 8
    stem = image_name(iid)
    paths = sorted((AUG / "images/train").glob(f"{stem}_*.jpg"))
    if len(paths) != 8 or not any(p.name == stem + "_orig.jpg" for p in paths):
        raise ValueError(f"Expected original and seven variants for {stem}")
    if method == "mild":
        # Exploratory after observing the augmented arm. Keep the eight slots in the same order.
        paths = [
            p.with_name(stem + "_orig.jpg") if p.stem.endswith(("_paste1", "_paste2")) else p for p in paths
        ]
    return [(p, AUG / "labels/train" / (p.stem + ".txt")) for p in paths]


def check_donors(gt):
    data = json.loads((AUG / "annotations.json").read_text())
    parents = {a["id"]: a["image_id"] for a in gt["annotations"]}
    by_id = {i["id"]: i for i in data["images"]}
    records = {}
    for im in by_id.values():
        stem = image_name(im["parent_id"]) + "_" + im["variant"]
        if (
            im["parent_id"] not in FOLDS[im["fold"]]
            or im["file_name"] != f"images/train/{stem}.jpg"
            or stem in records
        ):
            raise ValueError(stem)
        records[stem] = {"parent": im["parent_id"], "annotations": [], "pasted": []}
    if len(records) != 8 * len(IDS) or len(records) != len(data["images"]):
        raise ValueError("Unexpected augmentation count")
    for ann in data["annotations"]:
        im = by_id[ann["image_id"]]
        record = records[Path(im["file_name"]).stem]
        aid = ann["source_id"]
        if parents[aid] not in FOLDS[im["fold"]] or (not ann["pasted"] and parents[aid] != im["parent_id"]):
            raise ValueError("An object comes from the wrong fold or image")
        record["annotations"].append(aid)
        if ann["pasted"]:
            record["pasted"].append(aid)
    target = OUT / "training/donors.json"
    if target.exists():
        if json.loads(target.read_text()) != records:
            raise ValueError("Augmentation donor metadata has changed")
    else:
        save(target, records)


def prepare(name, method, train_fold, val_fold):
    ds = RUN / "datasets" / name
    if ds.exists():
        raise FileExistsError(ds)
    manifest = []
    for part, fold in (("train", train_fold), ("val", val_fold)):
        for folder in ("images", "labels"):
            (ds / folder / part).mkdir(parents=True)
        for iid in FOLDS[fold]:
            pairs = examples(iid, method) if part == "train" else [original(iid)]
            for j, (pic, txt) in enumerate(pairs):
                for path in (pic, txt):
                    if not path.is_file() or path.is_symlink():
                        raise ValueError(f"Expected a regular input file: {path}")
                rows = txt.read_text().splitlines()
                for row in rows:
                    cls, x, y, w, h = map(float, row.split())
                    if cls != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(txt)
                stem = f"{image_name(iid)}_{j}"
                shutil.copyfile(pic, ds / "images" / part / (stem + ".jpg"))
                shutil.copyfile(txt, ds / "labels" / part / (stem + ".txt"))
                manifest.append(
                    {
                        "part": part,
                        "parent": iid,
                        "variant": pic.stem,
                        "slot": j,
                        "boxes": len(rows),
                        "image_sha256": sha(pic),
                        "label_sha256": sha(txt),
                    }
                )
    yml = ds / "data.yaml"
    yml.write_text("train: images/train\nval: images/val\nnc: 1\nnames: [Litter]\n")
    save(OUT / "training" / (name + "_manifest.json"), manifest)
    return yml


def train(method, fold, device):
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    class FinalOnlyTrainer(DetectionTrainer):
        def save_model(self):
            # Disable intermediate checkpoints, including automatic best-model selection.
            if self.epoch + 1 != TRAIN["epochs"]:
                raise RuntimeError("Unexpected checkpoint before the fixed training budget")
            self.best = self.last
            return super().save_model()

        def final_eval(self):
            # The last EMA is scored separately in FP32 with TTA on the original held-out photos.
            strip_optimizer(self.last)

    val_fold = "B" if fold == "A" else "A"
    name = f"{method}_train{fold}"
    out = RUN / name
    if out.exists():
        raise FileExistsError(out)
    data = prepare(name, method, fold, val_fold)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trainer = FinalOnlyTrainer(
        overrides=dict(
            **TRAIN,
            model=str(SOURCE),
            data=str(data),
            project=str(RUN),
            device=device,
            name=name,
        )
    )
    t0 = perf_counter()
    trainer.train()
    seconds = perf_counter() - t0
    last = out / "weights/last.pt"
    args = yaml.safe_load((out / "args.yaml").read_text())
    with (out / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    n = 8 * len(FOLDS[fold])
    if (
        (len(rows), trainer.epoch + 1, trainer.batch_size, len(trainer.train_loader.dataset))
        != (TRAIN["epochs"], TRAIN["epochs"], TRAIN["batch"], n)
        or trainer.last != last
        or not last.is_file()
    ):
        raise RuntimeError("Training changed the fixed budget")
    log = OUT / "training"
    shutil.copyfile(out / "results.csv", log / (name + ".csv"))
    for k, v in args.items():
        if isinstance(v, str):
            args[k] = v.replace(str(ROOT) + "/", "")
    (log / (name + ".yaml")).write_text(yaml.safe_dump(args, sort_keys=False))
    save(
        log / (name + ".json"),
        {
            "train_fold": fold,
            "held_out": val_fold,
            "train_ids": FOLDS[fold],
            "held_out_ids": FOLDS[val_fold],
            "train_entries": n,
            "epochs": len(rows),
            "updates": trainer.ema.updates,
            "seconds": seconds,
            "initial": str(SOURCE.relative_to(ROOT)),
            "initial_sha256": sha(SOURCE),
            "weights": str(last.relative_to(ROOT)),
            "sha256": sha(last),
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
        },
    )
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return last


def infer(weight, ids, device):
    import cv2
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weight))
    entries = []
    if len(model.names) != 1:
        raise ValueError("Expected a single-class checkpoint")
    for iid in ids:
        im = cv2.imread(str(original(iid)[0]))
        boxes, views = predict_one(model, im, SIZE, False, device, True, half=False)
        if model.predictor.model.fp16 or views != 3 or not np.isfinite(boxes).all():
            raise ValueError(f"Unexpected prediction for {iid}")
        entries.append(np.column_stack((np.full(len(boxes), iid, np.float32), boxes)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(entries)


def archive(method, gt, device):
    dest = OUT / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / f"{method}.npz").exists():
        raise FileExistsError(method)
    if method == "e9":
        groups = [(IDS, SOURCE)]
    else:
        if method in ("augmented", "mild"):
            check_donors(gt)
        groups = [(FOLDS[held], train(method, fold, device)) for fold, held in (("A", "B"), ("B", "A"))]
    records = sorted(groups, key=lambda r: min(r[0]))
    if sorted(i for ids, _ in groups for i in ids) != IDS:
        raise RuntimeError("Incomplete out-of-fold coverage")
    boxes = np.concatenate([infer(w, ids, device) for ids, w in records])
    np.savez_compressed(dest / f"{method}.npz", boxes=boxes, ids=IDS)
    save(
        dest / f"{method}.json",
        {
            "imgsz": SIZE,
            "fp32": True,
            "tta": True,
            "views": 3,
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
            "models": [
                {"ids": ids, "weights": str(w.relative_to(ROOT)), "sha256": sha(w)} for ids, w in records
            ],
            "ground_truth_sha256": sha(OUT / "ground_truth.json"),
            "predictions_sha256": sha(dest / f"{method}.npz"),
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("controls", "augmented", "mild", "all", "score"), default="all")
    ap.add_argument("--device", default="0")
    ap.add_argument(
        "--check-local", action="store_true", help="Also verify source files, staged data and checkpoints"
    )
    args = ap.parse_args()
    if args.stage != "score":
        gt = ground_truth()
        target = OUT / "ground_truth.json"
        if target.exists():
            if json.loads(target.read_text()) != gt:
                raise ValueError("Development data changed since the previous stage")
        else:
            save(target, gt)
        for method in {
            "controls": METHODS[:2],
            "augmented": ("augmented",),
            "mild": ("mild",),
            "all": METHODS,
        }[args.stage]:
            archive(method, gt, args.device)
            print("Archived", method, flush=True)
    score()
    if args.check_local:
        check_local()


def check_local():
    """Inspect staged training data against development files without loading a model."""
    gt = ground_truth()
    if json.loads((OUT / "ground_truth.json").read_text()) != gt:
        raise ValueError("Original development data changed")
    source_hash = sha(SOURCE)
    if json.loads((OUT / "predictions/e9.json").read_text())["models"][0]["sha256"] != source_hash:
        raise ValueError("Baseline checkpoint changed")
    check_donors(gt)
    checked = {}
    for method in METHODS[1:]:
        if not (OUT / f"predictions/{method}.json").is_file():
            continue
        for train_fold in FOLDS:
            name = f"{method}_train{train_fold}"
            log = OUT / "training"
            ds = RUN / "datasets" / name
            info = json.loads((log / f"{name}.json").read_text())
            manifest = json.loads((log / f"{name}_manifest.json").read_text())
            if (
                sha(RUN / name / "weights/last.pt") != info["sha256"]
                or (RUN / name / "weights/best.pt").exists()
            ):
                raise ValueError(f"Unexpected weights for {name}")
            yml = yaml.safe_load((ds / "data.yaml").read_text())
            if yml != {"train": "images/train", "val": "images/val", "nc": 1, "names": ["Litter"]}:
                raise ValueError(f"Unexpected dataset paths for {name}")
            for part in ("train", "val"):
                rows = [m for m in manifest if m["part"] == part]
                for folder, ext in (("images", ".jpg"), ("labels", ".txt")):
                    expected = {f"{image_name(m['parent'])}_{m['slot']}{ext}" for m in rows}
                    if {p.name for p in (ds / folder / part).iterdir()} != expected:
                        raise ValueError(f"Unexpected file in {name}/{part}/{folder}")
                for m in rows:
                    iid = m["parent"]
                    stem = f"{image_name(iid)}_{m['slot']}"
                    src = examples(iid, method)[m["slot"]] if part == "train" else original(iid)
                    for ref, key, folder, ext in zip(
                        src,
                        ("image_sha256", "label_sha256"),
                        ("images", "labels"),
                        (".jpg", ".txt"),
                        strict=True,
                    ):
                        dest = ds / folder / part / (stem + ext)
                        if dest.is_symlink() or sha(dest) != m[key] or sha(ref) != m[key]:
                            raise ValueError(f"File mismatch in {name}/{part}/{stem}")
            checked[name] = {
                "train_images": info["train_entries"],
                "val_images": len(info["held_out_ids"]),
                "image_label_pairs": len(manifest),
                "last_sha256": info["sha256"],
            }
    save(OUT / "local_checks.json", {"initial_sha256": source_hash, "runs": checked})
    print("Verified all staged development images, labels and last checkpoints")


def check_fold(method, train_fold, held, model, gt, source_hash):
    """Validate the archived run, all examples, donor origins and held-out assignment."""
    name = f"{method}_train{train_fold}"
    log = OUT / "training"
    info = json.loads((log / f"{name}.json").read_text())
    params = yaml.safe_load((log / f"{name}.yaml").read_text())
    manifest = json.loads((log / f"{name}_manifest.json").read_text())
    train_ids, held_ids = FOLDS[train_fold], FOLDS[held]
    n = 8 * len(train_ids)
    expected = {
        "train_fold": train_fold,
        "held_out": held,
        "train_ids": train_ids,
        "held_out_ids": held_ids,
        "train_entries": n,
        "epochs": TRAIN["epochs"],
        "updates": TRAIN["epochs"] * n // TRAIN["batch"],
        "initial": str(SOURCE.relative_to(ROOT)),
        "initial_sha256": source_hash,
        "weights": str((RUN / name / "weights/last.pt").relative_to(ROOT)),
        "sha256": model["sha256"],
    }
    if (
        any(info[k] != v for k, v in expected.items())
        or any(params[k] != v for k, v in TRAIN.items())
        or model["ids"] != held_ids
        or model["weights"] != expected["weights"]
        or params["model"] != expected["initial"]
    ):
        raise ValueError(f"Run settings or checkpoint mismatch in {name}")
    slots = [
        (p, i, j)
        for p, ids, count in (("train", train_ids, 8), ("val", held_ids, 1))
        for i in ids
        for j in range(count)
    ]
    if [(m["part"], m["parent"], m["slot"]) for m in manifest] != slots:
        raise ValueError(f"Unexpected sample assignment in {name}")
    originals = {im["id"]: im["sha256"] for im in gt["images"]}
    parents = {a["id"]: a["image_id"] for a in gt["annotations"]}
    donors = json.loads((log / "donors.json").read_text()) if method != "repeat" else {}
    count_paste = 0
    variants = ["mix1", "mix2", "neg", "orig", "paste1", "paste2", "view1", "view2"]
    if method == "mild":
        variants[4:6] = ["orig", "orig"]
    for m in manifest:
        iid = m["parent"]
        if m["part"] == "val" or method == "repeat":
            if (
                m["image_sha256"] != originals[iid]
                or m["variant"] != image_name(iid)
                or m["boxes"] != list(parents.values()).count(iid)
            ):
                raise ValueError(f"Unexpected original in {name}")
        else:
            variant = m["variant"]
            record = donors[variant]
            if (
                record["parent"] != iid
                or variant != image_name(iid) + "_" + variants[m["slot"]]
                or len(record["annotations"]) != m["boxes"]
                or any(parents[aid] not in train_ids for aid in record["annotations"])
                or (variant.endswith("_orig") and m["image_sha256"] != originals[iid])
            ):
                raise ValueError(f"Invalid variant or donor in {name}")
            count_paste += len(record["pasted"])
        if m["part"] == "train" and m["image_sha256"] in {originals[i] for i in held_ids}:
            raise ValueError("A held-out photo was used in training")
    return {
        "train_fold": train_fold,
        "held_out": held,
        "train_entries": n,
        "updates": info["updates"],
        "boxes": sum(m["boxes"] for m in manifest if m["part"] == "train"),
        "pasted": count_paste,
    }


def load_predictions(method, gt, scales, source_hash):
    prefix = OUT / "predictions" / method
    info = json.loads(prefix.with_suffix(".json").read_text())
    expected = {
        "imgsz": SIZE,
        "fp32": True,
        "tta": True,
        "views": 3,
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300,
        "ground_truth_sha256": sha(OUT / "ground_truth.json"),
        "predictions_sha256": sha(prefix.with_suffix(".npz")),
    }
    if any(info[k] != v for k, v in expected.items()):
        raise ValueError(f"Inconsistent prediction metadata for {method}")
    if method == "e9":
        if info["models"] != [{"ids": IDS, "weights": str(SOURCE.relative_to(ROOT)), "sha256": source_hash}]:
            raise ValueError("Unexpected baseline checkpoint")
        checks = []
    else:
        checks = [
            check_fold(method, train, held, model, gt, source_hash)
            for (train, held), model in zip((("B", "A"), ("A", "B")), info["models"], strict=True)
        ]
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as preds:
        boxes = preds["boxes"]
        if preds["ids"].tolist() != IDS or boxes.shape[1] != 7 or not np.isfinite(boxes).all():
            raise ValueError(f"Unexpected predictions for {method}")
    dets = []
    for iid, x, y, right, bottom, prob, cls in boxes.tolist():
        if iid not in IDS or not 0 <= prob <= 1 or cls != 0:
            raise ValueError("Predictions must be single-class and from development images")
        if right > x and bottom > y:
            box = [v * scales[iid] for v in (x, y, right - x, bottom - y)]
            dets.append({"image_id": int(iid), "category_id": 1, "score": prob, "bbox": box})
    return dets, checks


def score():
    gt = json.loads((OUT / "ground_truth.json").read_text())
    if [im["id"] for im in gt["images"]] != IDS or len(gt["annotations"]) != 23:
        raise ValueError("Unexpected archived development split")
    scales = {}
    for im in gt["images"]:
        s = scales[im["id"]] = 640 / max(im["width"], im["height"])
        im["width"] *= s
        im["height"] *= s
    for a in gt["annotations"]:
        a["bbox"] = [v * scales[a["image_id"]] for v in a["bbox"]]
        a["area"] = a["bbox"][2] * a["bbox"][3]
    source_hash = json.loads((OUT / "predictions/e9.json").read_text())["models"][0]["sha256"]
    report = {"folds": FOLDS, "cutoffs": CUTOFFS, "normalized_long_edge": 640, "iou": 0.5, "methods": {}}
    table = []
    for method in METHODS:
        if method in ("augmented", "mild") and not (OUT / f"predictions/{method}.json").exists():
            continue
        dets, checks = load_predictions(method, gt, scales, source_hash)
        results = report["methods"][method] = {"training": checks}
        for held, ids in {"pooled": IDS, **FOLDS}.items():
            sample = {
                **gt,
                "images": [i for i in gt["images"] if i["id"] in ids],
                "annotations": [a.copy() for a in gt["annotations"] if a["image_id"] in ids],
            }
            predicted = [d for d in dets if d["image_id"] in ids]
            metrics = coco(sample, predicted)
            review = Review(sample, predicted)
            summary = {
                "method": method,
                "held_out": held,
                "images": len(ids),
                "instances": len(sample["annotations"]),
                "small_gt": review.targets["small"],
                "AP50": metrics["AP50"],
                "AP": metrics["AP"],
                "APs": metrics["APs"],
            }
            results[held] = dict(**summary, coco=metrics, points={})
            for cutoff in CUTOFFS:
                point = review.point(cutoff, cutoff)
                matches = list(review.match(cutoff, cutoff))
                point.update(
                    small_tp=sum(s == "small" for _, _, s, _ in matches),
                    hit_ids=sorted(a for _, _, _, a in matches if a is not None),
                    small_hit_ids=sorted(a for _, _, s, a in matches if s == "small"),
                    fp_image_ids=sorted(i for i, _, _, a in matches if a is None),
                )
                results[held]["points"][str(cutoff)] = point
                cols = ("tp", "fp", "fn", "precision", "recall", "f1", "fp_image", "small_tp", "small")
                table.append(dict(**summary, cutoff=cutoff, **{k: point[k] for k in cols}))
    save(OUT / "metrics.json", report)
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(OUT / "comparison.csv")


if __name__ == "__main__":
    main()
