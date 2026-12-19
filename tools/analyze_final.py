"""Score the E5 archives, select on validation, and save auditable report inputs."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from evaluation import iou_xywh
from final_metrics import VAL_OVERLAP, Review, calibrate, coco, load_case
from predict_final import CASES, OUT
from project_paths import ROOT, RUNS
from train_final import JOBS


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table(rows, path):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_id(im):
    path = Path(im["file_name"])
    number = int(re.sub(r"\D", "", path.stem) or "0")
    return path.parent.name, number // 10


def ap50_from_ranks(matches, multiplicity, total):
    """Replicate whole groups using their multiplicity in the sorted detection list."""
    if total <= 0 or not len(matches):
        return 0.0
    tp = np.cumsum(matches * multiplicity)
    n = np.cumsum(multiplicity)
    precision = tp / np.maximum(1, n)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(tp / total, np.linspace(0, 1, 101))
    return float(np.append(envelope, 0)[idx].mean())


def grouped(gt, review, records, expected, reps=2000):
    """Rows use the same sampled TACO groups across all inference conditions."""
    keys = sorted({group_id(im) for im in gt["images"]})
    ids = {im["id"]: keys.index(group_id(im)) for im in gt["images"]}
    n = len(keys)
    stats = np.zeros((n, 5), dtype=int)
    for k in ids.values():
        stats[k, 0] += 1
    for a in gt["annotations"]:
        k = ids[a["image_id"]]
        stats[k, 1] += 1
        stats[k, 2] += a["area"] < 1024
    for iid, _, size, _ in review.match(0.25, 0.25):
        stats[ids[iid], 3] += size == "small"
        stats[ids[iid], 4] += size == "fp"
    group = np.array([ids[iid] for iid, _, _ in records], dtype=int)
    hit = np.array([h for _, _, h in records], dtype=bool)
    check = ap50_from_ranks(hit, np.ones(len(hit), int), stats[:, 1].sum())
    np.testing.assert_allclose(check, expected, atol=1e-8)
    rng = np.random.default_rng(4220)
    draws = rng.multinomial(n, np.ones(n) / n, size=reps)
    samples = draws @ stats
    ap = [ap50_from_ranks(hit, row[group], total) for row, total in zip(draws, samples[:, 1])]
    return n, np.column_stack([ap, samples[:, 3] / samples[:, 2], samples[:, 4] / samples[:, 0]])


def intervals(samples):
    return dict(zip(["AP50", "small", "fp_image"], np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()))


def subsets(gt, dets):
    for key in sorted({im["group"] for im in gt["images"]}):
        images = [im for im in gt["images"] if im["group"] == key]
        ids = {im["id"] for im in images}
        sub = dict(gt, images=images, annotations=[a for a in gt["annotations"] if a["image_id"] in ids])
        pred = [d for d in dets if d["image_id"] in ids]
        yield (
            key,
            {
                "images": len(images),
                "targets": len(sub["annotations"]),
                "metrics": coco(sub, pred),
                "fixed": Review(sub, pred).point(),
            },
        )


def diagnostic(gt, ds, review, baseline):
    """Describe changes at .25 on identical labels, including poorly localized proposals."""
    labels = defaultdict(list)
    for a in gt["annotations"]:
        labels[a["image_id"]].append(a["bbox"])
    hits = {aid for _, _, _, aid in review.match(0.25, 0.25) if aid is not None}
    spans = {}
    for lo, hi in [(0, 8), (8, 16), (16, 32), (0, 32), (32, 96), (96, float("inf"))]:
        ids = {a["id"] for a in gt["annotations"] if lo**2 <= a["area"] < hi**2}
        spans[f"{lo}-{hi}"] = {
            "n": len(ids),
            "tp": len(hits & ids),
            "gained": len((hits - baseline) & ids),
            "lost": len((baseline - hits) & ids),
        }
    counts = Counter()
    for d in ds:
        if d["score"] >= 0.25:
            overlap = max((iou_xywh(d["bbox"], box) for box in labels[d["image_id"]]), default=0)
            counts["overlap" if overlap >= 0.5 else "partial" if overlap >= 0.1 else "background"] += 1
    # Every true positive has IoU >= .5 with a target, so the residual is unmatched.
    counts["overlap"] -= len(hits)
    assert sum(counts.values()) == review.point()["fp"]
    return {"size": spans, "fp_by_max_iou": dict(counts)}


def training():
    logs = OUT / "training"
    logs.mkdir(exist_ok=True)
    meta = {}
    for job in JOBS:
        src = RUNS / "final" / job
        shutil.copyfile(src / "results.csv", logs / (job + ".csv"))
        (logs / (job + ".yaml")).write_text((src / "args.yaml").read_text().replace(str(ROOT) + "/", ""))
        info = json.loads((src / "training.json").read_text())
        with (src / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        meta[job] = dict(
            info,
            best_epoch=int(best["epoch"]),
            val_ap=float(best["metrics/mAP50-95(B)"]),
            val_ap50=float(best["metrics/mAP50(B)"]),
            epochs=len(rows),
        )
    save(logs / "summary.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-archive", action="store_true", help="use published predictions without local weights"
    )
    args = parser.parse_args()
    if not args.from_archive:
        training()
    if set(json.loads((OUT / "taco_audit.json").read_text())["validation_exclude_ids"]) != VAL_OVERLAP:
        raise ValueError("Verify the train/validation duplicates before scoring this archive.")
    summary, rows = {}, []
    for case, (_, dataset, _, _) in CASES.items():
        meta = json.loads((OUT / "predictions" / (case + ".json")).read_text())
        if (
            not args.from_archive
            and hashlib.sha256((ROOT / meta["weights"]).read_bytes()).hexdigest() != meta["sha256"]
        ):
            raise ValueError(f"{case} predictions came from a different checkpoint")
        validation = load_case(case, "val")
        val = Review(*validation)
        selection, validation_curve = val.select()
        val_metrics = coco(*validation)
        gt, ds = load_case(case, "test")
        test = Review(gt, ds)
        item = {
            "validation": {"metrics": val_metrics, "selected": selection, "images": len(val.ids)},
            "images": len(gt["images"]),
            "counts": dict(test.targets),
            "fixed": test.point(),
            "calibration": calibrate(val, test),
            "latency": meta["test"],
            "policies": {k: test.point(*v["threshold"]) for k, v in selection.items()},
            "curve": [test.point(t, t) for t in np.arange(1, 40) / 40],
        }
        if dataset == "e5_1":
            # Secondary sensitivity check: how costly is the recall goal without the FP budget?
            feasible = [v for v in validation_curve if (v["small"] or 0) > 0.30]
            if feasible:
                chosen = max(feasible, key=lambda v: v["threshold"][0])
                item["recall_target"] = {"validation": chosen, "test": test.point(*chosen["threshold"])}
            metrics, matches = coco(gt, ds, return_matches=True)
            n, samples = grouped(gt, test, matches, metrics["AP50"])
            item.update(metrics=metrics, groups=n, ci95=intervals(samples))
        else:
            item["metrics"] = coco(gt, ds)
        if dataset == "campus":
            item["groups"] = dict(subsets(gt, ds))
        if case == "ten":
            # Compare the same post-NMS boxes with and without class labels.
            single, _ = load_case("source", "test")
            pooled = [dict(d, category_id=1) for d in ds]
            item["pooled"] = {"metrics": coco(single, pooled), "fixed": Review(single, pooled).point()}
        summary[case] = item
        row = dict(
            case=case,
            val_AP50=val_metrics["AP50"],
            **{k: item["metrics"][k] for k in ("AP50", "AP", "APs", "APm", "APl", "AR100")},
            **{k: v for k, v in item["fixed"].items() if k != "threshold"},
            ece=item["calibration"]["raw"]["ece"],
            **meta["test"],
        )
        rows.append(row)
        print(
            case,
            "AP50, AP, Rs, FP/image",
            *(round(row[k], 4) for k in ("AP50", "AP", "small", "fp_image")),
            flush=True,
        )

    table(rows, OUT / "comparison.csv")
    save(OUT / "metrics.json", summary)


if __name__ == "__main__":
    main()
