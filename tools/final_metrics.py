"""Common 640-long-edge coordinates, COCO AP and review metrics for E5."""

import contextlib
import io
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from evaluation import bucket_of, iou_xywh
from predict_final import CASES, OUT
from project_paths import ROOT
from scipy.optimize import minimize
from scipy.special import expit, logit

GRID = [i / 40 for i in range(1, 21)] + [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]
BUCKETS = ("small", "medium", "large")
# Manually confirmed near-duplicate scenes in the training fold (audit_taco.py).
VAL_OVERLAP = {1084, 1157}


def ground_truth(dataset, split):
    path = ROOT / "data" / dataset / f"gt_coco_{split}.json"
    if not path.is_file():
        archive = OUT if dataset != "e5_broad" else OUT.parent / "extended"
        path = archive / "ground_truth" / dataset / path.name
    gt = json.loads(path.read_text())
    scales = {}
    for im in gt["images"]:
        s = 640 / max(im["width"], im["height"])
        scales[im["id"]] = s
        im["width"], im["height"] = im["width"] * s, im["height"] * s
    for a in gt["annotations"]:
        a["bbox"] = [x * scales[a["image_id"]] for x in a["bbox"]]
        a["area"] = a["bbox"][2] * a["bbox"][3]
    return gt, scales


def load_case(name, split, *, dataset=None, out=OUT):
    dataset = dataset or CASES[name][1]
    gt, scales = ground_truth(dataset, split)
    with np.load(out / "predictions" / f"{name}_{split}.npz") as f:
        if f["ids"].tolist() != list(scales):
            raise ValueError("Split or image order has changed")
        rows = f["boxes"].tolist()
    dets = []
    for iid, x, y, x2, y2, score, cls in rows:
        s = scales[iid]
        box = [x * s, y * s, (x2 - x) * s, (y2 - y) * s]
        if box[2] > 0 and box[3] > 0:
            dets.append({"image_id": int(iid), "bbox": box, "category_id": 1 + int(cls), "score": score})
    if split == "val" and dataset.startswith("e5_"):
        gt["images"] = [im for im in gt["images"] if im["id"] not in VAL_OVERLAP]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] not in VAL_OVERLAP]
        dets = [d for d in dets if d["image_id"] not in VAL_OVERLAP]
    return gt, dets


def coco(gt, dets, *, return_matches=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        data = COCO()
        data.dataset = gt
        data.createIndex()
        if dets:
            pred = data.loadRes([d.copy() for d in dets])
        else:
            pred = COCO()
            pred.dataset = {**gt, "annotations": []}
            pred.createIndex()
        ev = COCOeval(data, pred, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    result = dict(
        zip(
            ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100"],
            [float(x) if x >= 0 else None for x in ev.stats],
        )
    )
    if len(gt["categories"]) > 1:
        result["classes"] = {}
        for k, cat in enumerate(gt["categories"]):
            pr = ev.eval["precision"][:, :, k, 0, -1]
            result["classes"][cat["name"]] = {
                "AP": float(pr[pr >= 0].mean()) if (pr >= 0).any() else None,
                "AP50": float(pr[0][pr[0] >= 0].mean()) if (pr[0] >= 0).any() else None,
            }
    if return_matches:
        assert len(gt["categories"]) == 1
        # First area range is 'all'. Each row already uses COCO's maxDets=100.
        records = [
            (r["image_id"], s, hit > 0)
            for r in ev.evalImgs[: len(gt["images"])]
            if r is not None
            for s, hit in zip(r["dtScores"], r["dtMatches"][0])
        ]
        return result, sorted(records, key=lambda r: -r[1])
    return result


class Review:
    """Score-ordered, one-to-one matching at IoU .5, with reusable candidate pairs."""

    def __init__(self, gt, dets):
        self.ids = [im["id"] for im in gt["images"]]
        by_id = defaultdict(list)
        self.targets = Counter()
        self.empty = set(self.ids)
        for a in gt["annotations"]:
            self.empty.discard(a["image_id"])
            self.targets[bucket_of(a["area"])] += 1
            by_id[a["image_id"]].append(a)
        self.events = []
        for d in sorted(dets, key=lambda item: -item["score"]):
            if d["score"] < 0.025:
                break
            box = d["bbox"]
            pairs = []
            for a in by_id[d["image_id"]]:
                if a["category_id"] == d["category_id"]:
                    iou = iou_xywh(box, a["bbox"])
                    if iou >= 0.5:
                        pairs.append((iou, a["id"], bucket_of(a["area"])))
            self.events.append((d["score"], box[2] * box[3] < 1024, d["image_id"], sorted(pairs, reverse=True)))

    def match(self, small, other):
        used = set()
        for score, tiny, iid, pairs in self.events:
            if score < (small if tiny else other):
                continue
            for _, aid, size in pairs:
                if aid not in used:
                    used.add(aid)
                    yield iid, score, size, aid
                    break
            else:
                yield iid, score, "fp", None

    def point(self, small=0.25, other=0.25):
        counts = Counter()
        fp_empty = Counter()
        for iid, _, size, _ in self.match(small, other):
            counts[size] += 1
            if iid in self.empty:
                fp_empty[iid] += 1
        n, fp, total = len(self.ids), counts["fp"], sum(self.targets.values())
        tp = sum(counts.values()) - fp
        return dict(
            threshold=[small, other],
            tp=tp,
            fp=fp,
            fn=total - tp,
            fp_image=fp / n,
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, total),
            f1=2 * tp / max(1, total + tp + fp),
            empty=len(self.empty),
            empty_fp=sum(fp_empty.values()),
            empty_triggered=len(fp_empty),
            **{k: counts[k] / self.targets[k] if self.targets[k] else None for k in BUCKETS},
        )

    def select(self):
        """Validation only. Re-match after filtering, since thresholds can undo duplicate hits."""
        curve, best = [], {}
        for a, b in product(GRID, repeat=2):
            p = self.point(a, b)
            if a == b:
                curve.append(p)
            if p["fp_image"] <= 1:
                for key in ["global", "size"] if a == b else ["size"]:
                    rank = (p["f1"], -p["fp"], -abs(a - b), a, b)
                    if key not in best or rank > best[key][0]:
                        best[key] = rank, p
        return {k: v[1] for k, v in best.items()}, curve

    def calibration_data(self):
        pairs = [(s, float(size != "fp")) for _, s, size, _ in self.match(0.05, 0.05)]
        return np.asarray(pairs, dtype=float).reshape(-1, 2).T


def reliability(scores, hits):
    if not len(scores):
        return {"n": 0, "ece": None, "brier": None, "bins": []}
    idx = np.minimum((scores * 10).astype(int), 9)
    bins, error = [], 0.0
    for k in range(10):
        sel = idx == k
        if sel.any():
            n = int(sel.sum())
            conf, precision = float(scores[sel].mean()), float(hits[sel].mean())
            bins.append({"bin": k, "n": n, "conf": conf, "precision": precision})
            error += n * abs(conf - precision)
    return {
        "n": len(scores),
        "ece": error / len(scores),
        "brier": float(np.mean((scores - hits) ** 2)),
        "bins": bins,
    }


def calibrate(validation, test):
    """Fit a monotone logit-affine map on fixed validation candidates, never re-rank the boxes."""
    vs, vy = validation.calibration_data()
    ts, ty = test.calibration_data()
    x = logit(vs.clip(1e-6, 1 - 1e-6))

    def objective(params):
        z = params[0] * x + params[1]
        return np.mean(np.logaddexp(0.0, z) - vy * z)

    result = {"raw": reliability(ts, ty)}
    if len(set(vy)) == 2:
        fit = minimize(objective, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.01, 10.0), (-10.0, 10.0)])
        if not fit.success:
            raise RuntimeError(fit.message)
        a, b = fit.x
        result.update(
            coefficients=fit.x.tolist(), rescaled=reliability(expit(a * logit(ts.clip(1e-6, 1 - 1e-6)) + b), ty)
        )
    return result
