"""Shared single-class models, COCO metrics and confidence-threshold diagnostics."""

from __future__ import annotations

import json
import time
from collections import defaultdict

from project_paths import model_path

# YOLO COCO indices that could plausibly be called litter.
COCO_LITTER_IDS = {39, 40, 41, 42, 43, 44, 45}
DEFAULT_VOCAB = ("litter,trash,cigarette butt,plastic bottle,aluminum can,plastic bag,"
                 "plastic wrapper,paper cup,bottle cap,broken glass")

MODELS = {
    "T0": {"mode": "coco", "weights": "yolo11n.pt",
           "label": "COCO weights, zero-shot"},
    "T1": {"mode": "world", "weights": "yolov8s-worldv2.pt",
           "label": "YOLO-World, 10-term vocabulary"},
    "T2a": {"mode": "trained", "weights": "runs/detect/taco_1cls_y11n/weights/best.pt",
            "label": "YOLO11n, 1034-image subset, 30 ep"},
    "T2b": {"mode": "trained", "weights": "runs/detect/taco_full_y11n/weights/best.pt",
            "label": "YOLO11n, full data, 100 ep"},
}


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def make_model(spec, vocab=DEFAULT_VOCAB):
    from ultralytics import YOLO, YOLOWorld

    weights = model_path(spec["weights"])
    if spec["mode"] == "world":
        model = YOLOWorld(weights)
        model.set_classes([term.strip() for term in vocab.split(",") if term.strip()])
        return model
    return YOLO(weights)


def predict(spec, ds, split, imgsz, conf, device, *, vocab=DEFAULT_VOCAB, max_det=300, save_vis=0):
    gt_path = ds / f"gt_coco_{split}.json"
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)
    model = make_model(spec, vocab)
    dets = []
    img_dir = ds / "images" / split
    t0 = time.time()
    for i, im in enumerate(gt["images"], 1):
        r = model.predict(str(img_dir / im["file_name"]), imgsz=imgsz, conf=conf,
                          max_det=max_det, device=device, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, cf, cl):
                if spec["mode"] == "coco" and k not in COCO_LITTER_IDS:
                    continue
                dets.append({"image_id": im["id"], "category_id": 1,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "score": float(c)})
        if i <= save_vis:
            output = ds / "vis" / spec["mode"]
            output.mkdir(parents=True, exist_ok=True)
            r.save(filename=str(output / im["file_name"].replace("/", "_")))
    return gt, dets, time.time() - t0


def score(gt_path, dets):
    if not dets:
        return {"mAP50": 0.0, "mAP": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0,
                "AR100": 0.0, "n_det": 0}
    import io
    import contextlib
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(gt_path))
        cd = cg.loadRes(dets)
        E = COCOeval(cg, cd, "bbox")
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats
    return {"mAP50": float(s[1]), "mAP": float(s[0]), "APs": float(s[3]),
            "APm": float(s[4]), "APl": float(s[5]), "AR100": float(s[8]),
            "n_det": len(dets)}


def bucket_of(area):
    return "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large")


def recall_by_bucket(gt, dets, thresholds=(0.05, 0.25, 0.5)):
    gt_by = {image["id"]: [] for image in gt["images"]}
    for a in gt["annotations"]:
        gt_by[a["image_id"]].append((a["bbox"], bucket_of(a["area"])))
    tot = {"small": 0, "medium": 0, "large": 0}
    n_targets = len(gt["annotations"])
    for v in gt_by.values():
        for _, b in v:
            tot[b] += 1

    out = {}
    for thr in thresholds:
        by = defaultdict(list)
        for d in dets:
            if d["score"] >= thr:
                by[d["image_id"]].append(d)
        hit = defaultdict(int)
        fp = 0
        for iid, gts in gt_by.items():
            used = [False] * len(gts)
            for d in sorted(by.get(iid, []), key=lambda x: -x["score"]):
                best, bi = -1.0, -1
                for j, (g, _) in enumerate(gts):
                    if used[j]:
                        continue
                    v = iou_xywh(d["bbox"], g)
                    if v > best:
                        best, bi = v, j
                if best >= 0.5:
                    used[bi] = True
                    hit[gts[bi][1]] += 1
                else:
                    fp += 1
        tp = sum(hit.values())
        out[str(thr)] = {
            "small": hit["small"] / tot["small"] if tot["small"] else 0.0,
            "medium": hit["medium"] / tot["medium"] if tot["medium"] else 0.0,
            "large": hit["large"] / tot["large"] if tot["large"] else 0.0,
            "overall": tp / n_targets if n_targets else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "fp_per_image": fp / len(gt_by) if gt_by else 0.0,
            "n_det": sum(len(v) for v in by.values()),
        }
    out["counts"] = dict(tot)
    return out
