"""Benchmark extended checkpoints with the same image geometry and matcher as the original run."""

import argparse
import csv
import hashlib
import json
import shutil

import numpy as np
import yaml
from analyze_final import diagnostic, grouped, intervals, save, subsets, table
from final_metrics import Review, calibrate, coco, load_case
from predict_final import CASES, infer
from project_paths import RESULTS, ROOT, RUNS

DEST = RESULTS / "extended"
RUN = RUNS / "extended"
# Keys fix which checkpoint, evaluation target, inference scale and view policy are used.
EXPERIMENTS = {
    "e7_n100": ("e7_n100", "e5_1", 640, False),
    "e8_s100": ("e8_s100", "e5_1", 640, False),
    "e7_up": ("e7_n100", "e5_1", 1280, False),
    "e8_up": ("e8_s100", "e5_1", 1280, False),
    "e9_high": ("e9_high", "e5_1", 1280, False),
    "e9_seed43": ("e9_seed43", "e5_1", 1280, False),
    "e9_seed44": ("e9_seed44", "e5_1", 1280, False),
    "e9_tta": ("e9_high", "e5_1", 1280, False),
    "e9_seed43_tta": ("e9_seed43", "e5_1", 1280, False),
    "e9_seed44_tta": ("e9_seed44", "e5_1", 1280, False),
    "e9_down": ("e9_high", "e5_1", 640, False),
    "control20": ("control20", "e5_1", 640, False),
    "e10_tiles": ("e10_tiles", "e5_1", 640, False),
    "e10_control_slice": ("control20", "e5_1", 640, True),
    "e10_tiles_slice": ("e10_tiles", "e5_1", 640, True),
    "e11_p2": ("e11_p2", "e5_1", 640, False),
    "e12_paste": ("e12_paste", "e5_1", 640, False),
    "e13_neg": ("e13_neg", "e5_1", 640, False),
    "e14_joint": ("e14_joint", "e5_1", 640, False),
    "e14_campus": ("e14_joint", "campus", 640, False),
    "e15_broad": ("e15_broad", "e5_broad", 640, False),
    "e16_n_fp16": ("e7_n100", "e5_1", 640, False),
    "e16_s_fp16": ("e8_s100", "e5_1", 640, False),
    "e16_high_fp16": ("e9_high", "e5_1", 1280, False),
}


def archive_training(job):
    path = RUN / job
    dest = DEST / "training"
    dest.mkdir(exist_ok=True, parents=True)
    info = json.loads((path / "training.json").read_text())
    args = yaml.safe_load((path / "args.yaml").read_text())
    with (path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == info["epochs"] and int(rows[-1]["epoch"]) == info["epochs"]
    assert (
        int(rows[np.argmax([float(r["metrics/mAP50-95(B)"]) for r in rows])]["epoch"]) == info["best_epoch"]
    )
    assert info["epochs"] <= args["epochs"]
    shutil.copyfile(path / "results.csv", dest / f"{job}.csv")
    shutil.copyfile(path / "training.json", dest / f"{job}.json")
    (dest / f"{job}.yaml").write_text((path / "args.yaml").read_text().replace(str(ROOT) + "/", ""))
    return info


def point(review, policy):
    return review.point(*policy["threshold"])


def summarize(case):
    job, dataset, size, sliced = EXPERIMENTS[case]
    meta = json.loads((DEST / "predictions" / f"{case}.json").read_text())
    info = json.loads((DEST / "training" / f"{job}.json").read_text())
    assert (meta["dataset"], meta["imgsz"], meta["sliced"]) == (dataset, size, sliced)
    assert info["sha256"] == meta["sha256"]
    val = load_case(case, "val", dataset=dataset, out=DEST)
    validation = Review(*val)
    rules, curve = validation.select()
    val_res = {
        "images": len(validation.ids),
        "metrics": coco(*val),
        "fixed": validation.point(),
        "selected": rules,
    }
    gt, ds = load_case(case, "test", dataset=dataset, out=DEST)
    test = Review(gt, ds)
    summary = {
        "validation": val_res,
        "latency": meta["test"],
        "images": len(test.ids),
        "counts": dict(test.targets),
        "fixed": test.point(),
        "policies": {k: point(test, v) for k, v in rules.items()},
        "calibration": calibrate(validation, test),
        "curve": [test.point(t, t) for t in np.arange(1, 40) / 40],
    }
    if dataset == "e5_1":
        assert (len(validation.ids), len(test.ids), test.targets["small"]) == (197, 206, 333)
        ref_gt, ref_ds = load_case("source", "test")
        assert ref_gt["annotations"] == gt["annotations"] and ref_gt["images"] == gt["images"]
        metrics, matches = coco(gt, ds, return_matches=True)
        n, draws = grouped(gt, test, matches, metrics["AP50"])
        summary.update(metrics=metrics, groups=n, ci95=intervals(draws))
        feasible = [v for v in curve if v["small"] > 0.30]
        if feasible:
            chosen = max(feasible, key=lambda v: v["threshold"][0])
            summary["recall_target"] = {"validation": chosen, "test": point(test, chosen)}
        ref_test = Review(ref_gt, ref_ds)
        ref_metrics, ref_matches = coco(ref_gt, ref_ds, return_matches=True)
        _, ref_draws = grouped(ref_gt, ref_test, ref_matches, ref_metrics["AP50"])
        summary["paired_vs_source"] = intervals(draws - ref_draws)
        baseline = {aid for *_, aid in ref_test.match(0.25, 0.25) if aid is not None}
        summary["errors"] = diagnostic(gt, ds, test, baseline)
    else:
        summary["metrics"] = coco(gt, ds)
        if dataset == "e5_broad":
            summary.update(broad_comparison(gt, ds))
        if dataset == "campus":
            summary["groups"] = dict(subsets(gt, ds))
    save(DEST / "scores" / f"{case}.json", summary)
    return summary


def broad_comparison(gt, ds):
    # Re-score the existing ten-class detector after mapping every class to six.
    # Keep NMS and candidate order unchanged to isolate the label-space change.
    from prepare_joint import BROAD

    old_gt, old_ds = load_case("ten", "test")
    old_names = {c["id"]: c["name"] for c in old_gt["categories"]}
    new_ids = {c["name"]: c["id"] for c in gt["categories"]}
    mapping = {name: new_ids[b] for b, names in BROAD.items() for name in names}
    converted = [dict(d, category_id=mapping[old_names[d["category_id"]]]) for d in old_ds]
    assert [mapping[old_names[a["category_id"]]] for a in old_gt["annotations"]] == [
        a["category_id"] for a in gt["annotations"]
    ]
    single, _ = load_case("source", "test")
    pooled = [dict(d, category_id=1) for d in ds]
    return {
        "ten_in_six": {"metrics": coco(gt, converted), "fixed": Review(gt, converted).point()},
        "pooled": {"metrics": coco(single, pooled), "fixed": Review(single, pooled).point()},
    }


def report():
    old = json.loads((RESULTS / "final/metrics.json").read_text())
    scores = {"source": old["source"], "high": old["high"]}
    for case in EXPERIMENTS:
        p = DEST / "scores" / f"{case}.json"
        if p.is_file():
            scores[case] = json.loads(p.read_text())
    rows = []
    for case, s in scores.items():
        val, fixed, glob = s["validation"], s["fixed"], s["policies"]["global"]
        ds = EXPERIMENTS[case][1] if case in EXPERIMENTS else "e5_1"
        row = {"case": case, "dataset": ds, "validation_AP50": val["metrics"]["AP50"]}
        row.update({x: s["metrics"][x] for x in ("AP50", "AP", "APs")})
        row.update({k: v for k, v in fixed.items() if k != "threshold"})
        row.update(
            default_threshold=glob["threshold"][0],
            default_F1=glob["f1"],
            default_small=glob["small"],
            default_fp_image=glob["fp_image"],
            p50_ms=s["latency"]["p50_ms"],
            p95_ms=s["latency"]["p95_ms"],
            peak_MiB=s["latency"]["peak_MiB"],
            raw_ECE=s["calibration"]["raw"]["ece"],
        )
        rows.append(row)
    table(rows, DEST / "comparison.csv")
    if "e9_high" in scores and "e15_broad" in scores:
        campus = max(("adapt", "adapt_high"), key=lambda k: old[k]["validation"]["metrics"]["AP50"])
        app = {"campus_selection": campus}
        for key, case in (("adapted", campus), ("classes", "ten")):
            job, _, size, _ = CASES[case]
            app[key] = f"runs/final/{job}/weights/best.pt"
            app[f"{key}_imgsz"] = size
            app[f"{key}_threshold"] = old[case]["policies"]["global"]["threshold"][0]
        primary = max(
            (name for name in ("e9_high", "e9_tta") if name in scores),
            key=lambda name: scores[name]["validation"]["metrics"]["AP50"],
        )
        app.update(
            selection=primary,
            augment=primary == "e9_tta",
            weights="runs/extended/e9_high/weights/best.pt",
            imgsz=1280,
            threshold=scores[primary]["policies"]["global"]["threshold"][0],
            broad="runs/extended/e15_broad/weights/best.pt",
            broad_imgsz=640,
            broad_threshold=scores["e15_broad"]["policies"]["global"]["threshold"][0],
        )
        save(DEST / "app.json", app)


def run(case, device, from_archive=False):
    config = EXPERIMENTS[case]
    job = config[0]
    (DEST / "predictions").mkdir(exist_ok=True, parents=True)
    (DEST / "scores").mkdir(exist_ok=True, parents=True)
    if not from_archive:
        info = archive_training(job)
        weight = RUN / job / "weights/best.pt"
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == info["sha256"]
        infer(case, device, config=config, out=DEST, weight=weight, half=case.endswith("_fp16"))
    summary = summarize(case)
    print(case, summary["metrics"]["AP50"], summary["fixed"], flush=True)
    report()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", nargs="*", metavar="CASE", help="One or more named configurations")
    ap.add_argument("--device", default="0")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--from-archive", action="store_true", help="Rescore saved predictions, all cases by default")
    mode.add_argument("--infer-all", action="store_true", help="Regenerate all predictions with existing checkpoints")
    args = ap.parse_args(argv)
    if args.infer_all and args.cases:
        ap.error("--infer-all cannot be combined with named cases.")
    if not (args.cases or args.from_archive or args.infer_all):
        ap.error("Specify a case, --infer-all, or --from-archive.")
    if set(args.cases) - EXPERIMENTS.keys():
        ap.error(f"Available cases: {', '.join(EXPERIMENTS)}")
    for name in args.cases or EXPERIMENTS:
        run(name, args.device, args.from_archive)


if __name__ == "__main__":
    main()
