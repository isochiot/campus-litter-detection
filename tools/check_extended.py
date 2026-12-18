"""Verify the extended study from archived labels and detections on CPU, without writing results.

By default all configurations must be present. Use --partial during a training
queue to verify completed score files and their corresponding comparison rows.
Local checkpoint files, if available, are hashed without loading the models.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import yaml
from analyze_final import diagnostic, group_id, grouped, intervals, subsets
from eval_extended import DEST, EXPERIMENTS
from evaluation import recall_by_bucket
from final_metrics import VAL_OVERLAP, Review, calibrate, coco
from predict_final import OUT
from prepare_joint import BROAD, collapse
from project_paths import ROOT
from train_extended import JOBS, SOURCE, select_640


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, field, tol=1e-9):
    """Compare nested scores, including missing size buckets, with explicit error locations."""
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), f"{field} keys differ: {actual.keys() ^ expected.keys()}")
        for k, v in expected.items():
            same(actual[k], v, f"{field}.{k}", tol)
    elif isinstance(expected, list):
        check(len(actual) == len(expected), f"{field} length differs")
        for i, v in enumerate(expected):
            same(actual[i], v, f"{field}[{i}]", tol)
    else:
        equal = (
            math.isclose(actual, expected, abs_tol=tol, rel_tol=tol)
            if isinstance(expected, float)
            else actual == expected
        )
        check(equal, f"{field}: found {actual!r}, expected {expected!r}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(None)
def verify_digest(relative, expected):
    check(re.fullmatch("[0-9a-f]{64}", expected), f"Invalid SHA256 for {relative}")
    path = ROOT / relative
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        same(digest.hexdigest(), expected, relative)


@lru_cache(None)
def training(job):
    info = read(DEST / "training" / f"{job}.json")
    args = yaml.safe_load((DEST / "training" / f"{job}.yaml").read_text())
    cfg = JOBS[job]
    initial = select_640() if cfg["initial"] == "selected_640" else cfg["initial"]
    same(info["initial"], initial, f"{job} parent")
    if initial.startswith("runs/"):
        base = OUT if initial == SOURCE else DEST
        source = read(base / "predictions" / f"{initial.split('/')[2]}.json")
        same(info["initial_sha256"], source["sha256"], f"{job} parent hash")
    verify_digest(initial, info["initial_sha256"])
    verify_digest(f"runs/extended/{job}/weights/best.pt", info["sha256"])
    expected = {k: v for k, v in cfg.items() if k not in ("initial", "dataset", "p2")}
    expected.update(
        model=initial, name=job, optimizer="AdamW", seed=cfg.get("seed", 42), nbs=64,
        data=f"data/{cfg.get('dataset', 'e5_1')}/data.yaml",
    )
    same({k: args[k] for k in expected}, expected, f"{job} arguments")
    same(info["strides"], [4, 8, 16, 32] if cfg.get("p2") else [8, 16, 32], f"{job} strides")
    with (DEST / "training" / f"{job}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(0 < len(rows) == info["epochs"] <= args["epochs"], f"{job} training length")
    check(all(int(r["epoch"]) == i for i, r in enumerate(rows, 1)), f"{job} epoch sequence")
    check(all(math.isfinite(float(v)) for r in rows for v in r.values()), f"{job} nonfinite training log")
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    same(info["best_epoch"], int(best["epoch"]), f"{job} best epoch")
    same(info["val_ap"], float(best["metrics/mAP50-95(B)"]), f"{job} best AP")
    same(info["val_ap50"], float(best["metrics/mAP50(B)"]), f"{job} best AP50")
    return info


def labels(dataset, part):
    archive = DEST if dataset == "e5_broad" else OUT
    return read(archive / "ground_truth" / dataset / f"gt_coco_{part}.json")


def verify_partitions():
    for dataset, sizes in (("e5_1", (1095, 199, 206)), ("campus", (75, 27, 132))):
        seen, groups = set(), {}
        for part, count in zip(("train", "val", "test"), sizes):
            gt = labels(dataset, part)
            ids = {im["id"] for im in gt["images"]}
            check(len(gt["images"]) == len(ids) == count and not seen & ids, f"{dataset}/{part} IDs")
            seen.update(ids)
            check(all(a["image_id"] in ids for a in gt["annotations"]), f"{dataset}/{part} annotation IDs")
            for im in gt["images"]:
                group = im["group"] if dataset == "campus" else group_id(im)
                check(groups.setdefault(group, part) == part, f"{dataset} group {group} spans partitions")
    joint = read(DEST / "joint_data.json")
    same(joint["broad_classes"], BROAD, "six-class mapping")
    for part in ("train", "val", "test"):
        expected = collapse(labels("e5_10", part))
        check(expected == labels("e5_broad", part), f"{part} six-class labels differ from the ten-class map")
        counts = Counter(a["category_id"] for a in expected["annotations"])
        same(
            joint["e5_broad"][part]["instances_by_class"],
            {c["name"]: counts[c["id"]] for c in expected["categories"]},
            f"{part} class counts",
        )
        merged = joint["ext_joint"][part]
        mix = (merged["images"], merged["instances"], merged["campus_images"], merged["campus_instances"])
        planned = {"train": (1170, 3894, 75, 444), "val": (199, 690, 0, 0), "test": (206, 644, 0, 0)}
        same(mix, planned[part], f"{part} joint data")


def expected_views(im, sliced):
    if not sliced:
        return 1
    side = max(2, round(max(im["width"], im["height"]) / 2))
    # One full image, plus the regular grid and the final edge-aligned crop.
    return 1 + math.prod(1 + math.ceil(max(0, im[k] - side) / int(0.8 * side)) for k in ("width", "height"))


def decode(archive, case, part, meta):
    """Inspect the unfiltered NPZ against its own archive, never a local image cache."""
    name = f"{case}/{part}"
    dataset = meta["dataset"]
    gt = labels(dataset, part)
    images = gt["images"]
    sizes = {im["id"]: (im["width"], im["height"]) for im in images}
    check(len(sizes) == len(images), f"{name} repeated image ID")
    with np.load(archive / "predictions" / f"{case}_{part}.npz", allow_pickle=False) as f:
        ids, boxes, times, views = (f[k] for k in ("ids", "boxes", "ms", "views"))
    check(ids.tolist() == list(sizes), f"{name} image order or coverage")
    check(times.shape == ids.shape and np.isfinite(times).all() and (times > 0).all(), f"{name} latency")
    check(views.tolist() == [3 if meta["augment"] else expected_views(i, meta["sliced"]) for i in images], f"{name} view counts")
    expected = {
        "images": len(images), "views": float(views.mean()), "mean_ms": float(times.mean()),
        "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
    }
    same({k: meta[part][k] for k in expected}, expected, f"{name} timing archive")
    check(boxes.ndim == 2 and boxes.shape[1] == 7 and np.isfinite(boxes).all(), f"{name} malformed boxes")
    iid, x1, y1, x2, y2, score, cls = boxes.T
    check(np.isin(iid, ids).all(), f"{name} image IDs")
    check(max(Counter(iid).values(), default=0) <= 300, f"{name} maxDet")
    check(np.isin(cls, np.arange(len(gt["categories"]))).all(), f"{name} class IDs")
    check(((score >= 0.001 - 1e-6) & (score <= 1)).all(), f"{name} scores outside export range")
    check(((0 <= x1) & (x1 <= x2) & (0 <= y1) & (y1 <= y2)).all(), f"{name} reversed or negative coordinates")
    if len(boxes):
        widths, heights = np.array([sizes[i] for i in iid]).T
        check(((x2 <= widths) & (y2 <= heights)).all(), f"{name} coordinates exceed original resolution")

    omit = VAL_OVERLAP if part == "val" and dataset.startswith("e5_") else set()
    scales = {i: 640 / max(size) for i, size in sizes.items()}
    gt["images"] = [im for im in images if im["id"] not in omit]
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] not in omit]
    for im in gt["images"]:
        im["width"] *= scales[im["id"]]
        im["height"] *= scales[im["id"]]
    for a in gt["annotations"]:
        a["bbox"] = [v * scales[a["image_id"]] for v in a["bbox"]]
        a["area"] = a["bbox"][2] * a["bbox"][3]
    # Clipping at an image edge can collapse a box. The scorer drops such boxes.
    dets = []
    for i, x, y, right, bottom, conf, category in boxes.tolist():
        if i not in omit and right > x and bottom > y:
            box = [v * scales[i] for v in (x, y, right - x, bottom - y)]
            dets.append({"image_id": int(i), "category_id": int(category) + 1, "score": conf, "bbox": box})
    return gt, dets


def broad_scores(item, gt, detections, single):
    old, dets = decode(OUT, "ten", "test", read(OUT / "predictions/ten.json"))
    new_ids = {n: i for i, names in enumerate(BROAD.values(), 1) for n in names}
    mapping = {c["id"]: new_ids[c["name"]] for c in old["categories"]}
    ten_in_six = [dict(d, category_id=mapping[d["category_id"]]) for d in dets]
    pooled = [dict(d, category_id=1) for d in detections]
    for key, truth, ds in (("ten_in_six", gt, ten_in_six), ("pooled", single, pooled)):
        same(item[key]["fixed"], Review(truth, ds).point(), key)
        same(item[key]["metrics"], coco(truth, ds), key)


def source_reference():
    gt, detections = decode(OUT, "source", "test", read(OUT / "predictions/source.json"))
    review = Review(gt, detections)
    metrics, matches = coco(gt, detections, return_matches=True)
    _, samples = grouped(gt, review, matches, metrics["AP50"])
    hits = {aid for *_, aid in review.match(0.25, 0.25) if aid is not None}
    return gt, samples, hits


def verify_case(case, item, reference):
    job, dataset, size, sliced = EXPERIMENTS[case]
    meta = read(DEST / "predictions" / f"{case}.json")
    expected = {
        "weights": f"runs/extended/{job}/weights/best.pt", "dataset": dataset, "imgsz": size,
        "sliced": sliced, "augment": case.endswith("_tta"), "sha256": training(job)["sha256"],
    }
    same({k: meta[k] for k in expected}, expected, f"{case} metadata")
    same(meta.get("half", False), case.endswith("_fp16"), f"{case} precision")
    same(item["latency"], meta["test"], f"{case} latency")
    val = decode(DEST, case, "val", meta)
    validation = Review(*val)
    rules, curve = validation.select()
    expected = {"images": len(validation.ids), "metrics": coco(*val), "fixed": validation.point(), "selected": rules}
    same(item["validation"], expected, f"{case} validation")
    check(all(policy["fp_image"] <= 1 for policy in rules.values()), f"{case} validation FP budget")
    del val
    gt, ds = decode(DEST, case, "test", meta)
    test = Review(gt, ds)
    same(item["counts"], dict(test.targets), f"{case} size counts")
    same(item["images"], len(test.ids), f"{case} test images")
    same(item["fixed"], test.point(), f"{case} fixed")
    same(item["policies"], {k: test.point(*v["threshold"]) for k, v in rules.items()}, f"{case} policies")
    same(item["curve"], [test.point(i / 40, i / 40) for i in range(1, 40)], f"{case} test sweep")
    same(item["calibration"], calibrate(validation, test), f"{case} calibration", tol=1e-5)
    campus = dataset == "campus"
    counts = (len(validation.ids), len(test.ids), sum(test.targets.values()), test.targets["small"], len(test.empty))
    same(counts, (27, 132, 509, 418, 34) if campus else (197, 206, 644, 333, 0), f"{case} partition")
    if dataset != "e5_broad":
        legacy = recall_by_bucket(gt, ds, thresholds=(0.25,))["0.25"]
        for key, column in (
            ("small", "small"), ("precision", "precision"), ("overall", "recall"), ("fp_per_image", "fp_image"),
        ):
            same(item["fixed"][column], legacy[key], f"{case} independent {column}")
    source, samples, hits = reference
    if dataset == "e5_1":
        metrics, matches = coco(gt, ds, return_matches=True)
        # COCOeval adds ignore flags to the annotations in both dictionaries.
        check(gt == source, f"{case} reference labels")
        n, draws = grouped(gt, test, matches, metrics["AP50"])
        check(n == item["groups"] == 25, f"{case} capture groups")
        same(item["ci95"], intervals(draws), f"{case} intervals")
        same(item["paired_vs_source"], intervals(draws - samples), f"{case} paired intervals")
        same(item["errors"], diagnostic(gt, ds, test, hits), f"{case} errors")
        feasible = [r for r in curve if r["small"] > 0.30]
        chosen = max(feasible, key=lambda r: r["threshold"][0], default=None)
        target = {"validation": chosen, "test": test.point(*chosen["threshold"])} if chosen else None
        same(item.get("recall_target"), target, f"{case} recall policy")
    else:
        metrics = coco(gt, ds)
        if campus:
            by_group = dict(subsets(gt, ds))
            same(item["groups"], by_group, f"{case} campus groups")
            same(
                {k: (v["images"], v["targets"]) for k, v in by_group.items()},
                {"20191104.mp4": (40, 108), "data7_DJI": (92, 401)}, f"{case} campus sequences",
            )
            for field in ("tp", "fp", "fn", "empty", "empty_triggered", "empty_fp"):
                total = sum(v["fixed"][field] for v in by_group.values())
                same(total, item["fixed"][field], f"{case} {field}")
        else:
            broad_scores(item, gt, ds, source)
    same(item["metrics"], metrics, f"{case} COCO metrics")


def verify_table(scores):
    with (DEST / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    same(Counter(r["case"] for r in rows), {name: 1 for name in scores}, "comparison cases")
    for row in rows:
        name = row.pop("case")
        result = scores[name]
        same(row.pop("dataset"), EXPERIMENTS[name][1] if name in EXPERIMENTS else "e5_1", f"{name} dataset")
        selected = result["policies"]["global"]
        expected = {k: v for k, v in result["fixed"].items() if k != "threshold"}
        expected.update({k: result["metrics"][k] for k in ("AP50", "AP", "APs")})
        expected.update({k: result["latency"][k] for k in ("p50_ms", "p95_ms", "peak_MiB")})
        expected.update(
            validation_AP50=result["validation"]["metrics"]["AP50"],
            default_threshold=selected["threshold"][0],
            default_F1=selected["f1"],
            default_small=selected["small"],
            default_fp_image=selected["fp_image"],
            raw_ECE=result["calibration"]["raw"]["ece"],
        )
        same({k: float(v) if v else None for k, v in row.items()}, expected, f"{name} comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="verify only completed score files")
    args = parser.parse_args()
    present = {p.stem for p in (DEST / "scores").glob("*.json")}
    check(present <= set(EXPERIMENTS), f"Unexpected scores: {present - set(EXPERIMENTS)}")
    if not args.partial:
        check(present == set(EXPERIMENTS), f"Missing scores: {set(EXPERIMENTS) - present}")
        check({p.stem for p in (DEST / "predictions").glob("*.json")} == present, "Prediction archive cases")
        check({p.stem for p in (DEST / "training").glob("*.json")} == set(JOBS), "Training archive jobs")
    old = read(OUT / "metrics.json")
    scores = {k: old[k] for k in ("source", "high")}
    scores.update({k: read(DEST / "scores" / f"{k}.json") for k in EXPERIMENTS if k in present})
    verify_table(scores)
    verify_partitions()
    reference = source_reference()
    for name in EXPERIMENTS:
        if name in present:
            verify_case(name, scores[name], reference)
            print(f"Verified {name}", flush=True)
    print(f"Checked {len(present)} of {len(EXPERIMENTS)} configurations and {len(scores)} comparison rows.")


if __name__ == "__main__":
    main()
