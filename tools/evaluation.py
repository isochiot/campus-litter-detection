"""Shared IoU, size buckets and independent single-class recall checks."""

from collections import defaultdict


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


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
