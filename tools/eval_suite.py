#!/usr/bin/env python3
"""Run every compared detector over one split and produce a single results file.

For each model this reports COCO-style AP overall and per area bucket (computed
with pycocotools, which filters *both* ground truth and detections by area), the
average recall, plus a greedy-matched recall breakdown at fixed confidence
thresholds so that the operating-point behaviour can be discussed.

Outputs runs/eval/baselines.json and a markdown table on stdout.

Example:
    python tools/eval_suite.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys

from evaluation import MODELS, predict, recall_by_bucket, score
from project_paths import ROOT, RUNS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/yolo_1cls_full")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", default="T0,T1,T2a,T2b")
    ap.add_argument("--out", default=RUNS / "eval" / "baselines.json")
    args = ap.parse_args()

    ds = ROOT / args.dataset
    gt_path = ds / f"gt_coco_{args.split}.json"
    results = {}

    for tag in args.models.split(","):
        tag = tag.strip()
        if tag not in MODELS:
            ap.error(f"Unknown model {tag}. Choose from {list(MODELS)}")
        spec = MODELS[tag]
        wpath = spec["weights"]
        if spec["mode"] == "trained" and not (ROOT / wpath).is_file():
            print(f"[skip] {tag}: weights not found ({wpath})")
            continue
        print(f"[run] {tag}  {spec['label']}  ({wpath})", flush=True)
        gt, dets, dt = predict(spec, ds, args.split, args.imgsz, args.conf, args.device)
        s = score(gt_path, dets)
        s.update(recall_by_bucket(gt, dets))
        s.update({"label": spec["label"], "weights": wpath,
                  "imgsz": args.imgsz, "infer_sec": round(dt, 1)})
        results[tag] = s
        print(f"      mAP50={s['mAP50']:.4f}  mAP={s['mAP']:.4f}  APs={s['APs']:.4f}  "
              f"det={s['n_det']}  {dt:.0f}s", flush=True)

    if not results:
        ap.error("No models were evaluated. Check the selected checkpoints.")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "dataset": args.dataset, "results": results}, f, indent=1)

    hdr = ["ID", "Configuration", "mAP50", "mAP50-95", "APs", "APm", "APl", "AR100"]
    print("\n| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for tag, s in results.items():
        print(f"| {tag} | {s['label']} | {s['mAP50']:.3f} | {s['mAP']:.3f} | {s['APs']:.3f} | "
              f"{s['APm']:.3f} | {s['APl']:.3f} | {s['AR100']:.3f} |")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
