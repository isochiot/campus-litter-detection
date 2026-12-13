#!/usr/bin/env python3
"""Single-model evaluation on TACO, with optional prediction previews.

All modes produce COCO-format predictions for single-class ("Litter") evaluation.

  coco   YOLO COCO weights. Only detections whose class is in the COCO subset
         that could plausibly be litter (bottle, wine glass, cup, fork, knife,
         spoon, bowl) are kept and relabelled as Litter. Everything else is
         discarded -- a COCO detector cannot name a cigarette butt.

  world  YOLO-World with a custom vocabulary set through set_classes().
         Every detection is relabelled as Litter. This is the "no training,
         right vocabulary" baseline.

  trained  Fine-tuned YOLO11n, using T2a unless --weights is provided.

Scoring uses pycocotools COCOeval, which gives mAP50, mAP50-95 and the
small/medium/large area buckets that the project proposal asks for.

Example:
    python tools/eval_zeroshot.py --mode coco  --split val
    python tools/eval_zeroshot.py --mode world --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from statistics import median

from evaluation import DEFAULT_VOCAB, MODELS, predict
from project_paths import ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("coco", "world", "trained"), required=True)
    ap.add_argument("--weights", default=None, help="default: yolo11n.pt for coco, yolov8s-worldv2.pt for world")
    ap.add_argument("--dataset", default="data/yolo_1cls")
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05, help="low threshold so COCOeval can sweep PR")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--device", default="0")
    ap.add_argument("--save-vis", type=int, default=0, help="save N annotated preview images")
    ap.add_argument("--out", default=None, help="predictions json path")
    args = ap.parse_args()

    tag = {"coco": "T0", "world": "T1", "trained": "T2a"}[args.mode]
    spec = MODELS[tag].copy()
    if args.weights:
        spec["weights"] = args.weights
    ds = ROOT / args.dataset
    gt_path = ds / f"gt_coco_{args.split}.json"
    out_json = ROOT / args.out if args.out else ds / f"pred_{args.mode}_{args.split}.json"
    print(f"mode={args.mode}  weights={spec['weights']}  split={args.split}  imgsz={args.imgsz}")
    gt, dets, elapsed = predict(spec, ds, args.split, args.imgsz, args.conf, args.device,
                                vocab=args.vocab, max_det=args.max_det, save_vis=args.save_vis)
    per_image = {im["id"]: 0 for im in gt["images"]}
    for detection in dets:
        per_image[detection["image_id"]] += 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(dets, f)

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(gt_path))
    n_images = len(gt["images"])
    n_gt = len(gt["annotations"])
    print(f"\nGT: {n_images} 张图 / {n_gt} 个 Litter 实例   保留预测 {len(dets)} 个")
    print(f"有框的图片 {sum(bool(x) for x in per_image.values())}/{n_images}，"
          f"每图保留中位数 {median(per_image.values()) if per_image else 0:.1f}，耗时 {elapsed:.1f}s")

    if not dets:
        print("\n没有任何保留的预测，mAP 记为 0。")
        return 0

    coco_dt = coco_gt.loadRes(str(out_json))
    E = COCOeval(coco_gt, coco_dt, "bbox")
    E.params.imgIds = sorted(coco_gt.getImgIds())
    E.evaluate()
    E.accumulate()
    E.summarize()

    s = E.stats
    print("\n==== 汇总 ====")
    print(f"  mAP50      {s[1]:.4f}")
    print(f"  mAP50-95   {s[0]:.4f}")
    print(f"  AP small   {s[3]:.4f}   (<32^2 px)")
    print(f"  AP medium  {s[4]:.4f}   (32^2-96^2 px)")
    print(f"  AP large   {s[5]:.4f}   (>96^2 px)")
    print(f"  AR@100     {s[8]:.4f}")
    print(f"  AR small   {s[9]:.4f}")
    print(f"\n预测已保存 {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
