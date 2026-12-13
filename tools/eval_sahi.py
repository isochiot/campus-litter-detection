#!/usr/bin/env python3
"""E4: sliced inference (SAHI) on the held-out test split.

Each thumbnail is tiled into overlapping slices. SAHI runs the detector and
merges predictions in the coordinates of the original thumbnail.

Example:
    python tools/eval_sahi.py --slice 320 --overlap 0.2
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from evaluation import MODELS, recall_by_bucket, score
from project_paths import ROOT, RUNS, model_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/yolo_1cls_full")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default=MODELS["T2b"]["weights"])
    ap.add_argument("--slice", type=int, default=320)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=RUNS / "eval" / "e4_sahi.json")
    args = ap.parse_args()

    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    ds = ROOT / args.dataset
    gt_path = ds / f"gt_coco_{args.split}.json"
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)

    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=model_path(args.weights),
        confidence_threshold=args.conf, device=args.device,
    )

    dets = []
    t0 = time.time()
    for i, im in enumerate(gt["images"], 1):
        p = ds / "images" / args.split / im["file_name"]
        r = get_sliced_prediction(
            str(p), det,
            slice_height=args.slice, slice_width=args.slice,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            verbose=0,
        )
        for a in r.to_coco_annotations():
            x, y, bw, bh = a["bbox"]
            dets.append({"image_id": im["id"], "category_id": 1,
                         "bbox": [float(x), float(y), float(bw), float(bh)],
                         "score": float(a["score"])})
        if i % 50 == 0:
            print(f"  {i}/{len(gt['images'])}  {len(dets)} 框  {time.time()-t0:.0f}s", flush=True)

    s = score(gt_path, dets)
    s.update(recall_by_bucket(gt, dets))
    s.update({"slice": args.slice, "overlap": args.overlap, "imgsz": args.slice,
              "n_det": len(dets), "infer_sec": round(time.time() - t0, 1)})

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "dataset": args.dataset, "results": {"SAHI": s}}, f, indent=1)

    print(f"SAHI slice={args.slice} overlap={args.overlap}")
    print(f"  mAP50 {s['mAP50']:.4f}  mAP {s['mAP']:.4f}  APs {s['APs']:.4f} "
          f"APm {s['APm']:.4f}  APl {s['APl']:.4f}  AR100 {s['AR100']:.4f}")
    for thr in ("0.25", "0.5"):
        q = s[thr]
        print(f"  conf>={thr}: small {q['small']:.3f} med {q['medium']:.3f} large {q['large']:.3f}"
              f"  P {q['precision']:.3f}  R {q['overall']:.3f}  FP/img {q['fp_per_image']:.2f}")
    print(f"  det={len(dets)}  {time.time()-t0:.0f}s")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
