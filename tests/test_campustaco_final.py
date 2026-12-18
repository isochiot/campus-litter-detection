"""Independent checks of frozen CampusTACO predictions using only the NPZ archives and ground truth.

Run directly with --summary for AP50, false-positive types and per-image paired comparisons.
"""

import contextlib
import copy
import csv
import io
import json
import sys
import unittest
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1] / "results/campustaco_final"
IDS = tuple(range(1500, 1516))
DEV = set(range(1516, 1534))
GROUPS = {"campus_01": IDS[:7], "campus_02": IDS[7:]}
METHODS = ("e9", "repeat", "augmented", "mild")
VIEWS = {"single": 1, "tta": 3, "slice": 7}
CASES = [f"{m}_{v}" for m, v in product(METHODS, VIEWS)]
CUTS = (0.25, 0.475)


def load():
    gt = json.loads((ROOT / "ground_truth.json").read_text())
    small = set()
    targets = {i: {} for i in IDS}
    sizes = {im["id"]: max(im["width"], im["height"]) for im in gt["images"]}
    for a in gt["annotations"]:
        i = a["image_id"]
        x, y, w, h = a["bbox"]
        targets[i][a["id"]] = (x, y, x + w, y + h)
        if w * h * (640 / sizes[i]) ** 2 < 32**2:
            small.add(a["id"])
    arrays = {}
    for case in CASES:
        with np.load(ROOT / "predictions" / f"{case}.npz", allow_pickle=False) as f:
            arrays[case] = dict(f)
    return gt, targets, small, arrays


def iou(box, target):
    l, t, r, b = box
    x, y, u, v = target
    inter = max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y))
    return inter / ((r - l) * (b - t) + (u - x) * (v - y) - inter)


def match(boxes, targets):
    """Greedy matching in native pixels. Track maximum IoU even for unmatched predictions."""
    matched = {i: [] for i in targets}
    claimed = set()
    for iid, x, y, right, bottom, score, _ in sorted(boxes.tolist(), key=lambda b: -b[5]):
        if x >= right or y >= bottom:
            continue
        overlaps = [(iou((x, y, right, bottom), target), aid) for aid, target in targets[iid].items()]
        best, aid = max((o for o in overlaps if o[1] not in claimed), default=(0, None))
        if best < 0.5:
            aid = None
        else:
            claimed.add(aid)
        matched[iid].append((score, aid, max(overlaps, default=(0, None))[0]))
    return matched


def aggregate(rows, ids, threshold, small):
    result = Counter()
    for i in ids:
        for score, aid, overlap in rows[i]:
            if score < threshold:
                continue
            if aid is not None:
                result["tp"] += 1
                result["small"] += int(aid in small)
            else:
                result["fp"] += 1
                result["near_zero" if overlap < 0.1 else "partial" if overlap < 0.5 else "duplicate"] += 1
    return result


def ap50(rows, total):
    """Interpolate precision at 101 recall points after limiting to 100 detections per image."""
    ranked = sorted((r for items in rows.values() for r in items[:100]), key=lambda r: -r[0])
    tp = np.cumsum([aid is not None for _, aid, _ in ranked])
    precision = tp / np.arange(1, len(tp) + 1)
    return np.mean([precision[tp / total >= recall].max(initial=0.0) for recall in np.linspace(0, 1, 101)])


def coco_matches(gt, boxes):
    # A second matcher uses the official API, with raw pixels and the unrestricted area range.
    detections = [
        dict(image_id=int(i), category_id=1, bbox=[x, y, r - x, b - y], score=s)
        for i, x, y, r, b, s, _ in boxes.tolist()
        if r > x and b > y
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        data = COCO()
        data.dataset = copy.deepcopy(gt)
        data.createIndex()
        ev = COCOeval(data, data.loadRes(detections), "bbox")
        ev.evaluate()
        ev.accumulate()
    ref = {}
    for item in ev.evalImgs[: len(IDS)]:
        iid = item["image_id"]
        overlaps = np.asarray(ev.ious[(iid, 1)]).reshape(len(item["dtScores"]), len(item["gtIds"]))
        ref[iid] = list(zip(item["dtScores"], item["dtMatches"][0], overlaps.max(axis=1), strict=True))
    return ref, ev.eval["precision"][0, :, 0, 0, -1].mean()


class TestCampusTacoFinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt, cls.targets, cls.small, cls.archives = load()
        cls.rows = {case: match(a["boxes"], cls.targets) for case, a in cls.archives.items()}

    def test_coverage_and_split(self):
        self.assertEqual({p.stem for p in (ROOT / "predictions").glob("*.npz")}, set(CASES))
        images = self.gt["images"]
        self.assertEqual(tuple(i["id"] for i in images), IDS)
        self.assertEqual(len({i["sha256"] for i in images}), len(IDS))
        self.assertTrue(DEV.isdisjoint(im["id"] for im in images))
        for im in images:
            self.assertIn(im["id"], GROUPS[im["batch"]])
            path = Path(im["file_name"])
            self.assertEqual(path.parent, Path("images") / im["batch"])
            self.assertEqual(int(path.stem), im["id"] - 1499)
        anns = self.gt["annotations"]
        self.assertEqual(len(anns), 22)
        self.assertEqual(len({a["id"] for a in anns}), len(anns))
        self.assertTrue({a["id"] for a in anns}.isdisjoint(range(4811, 4834)))
        self.assertTrue(all(a["category_id"] == 1 and not a["iscrowd"] for a in anns))
        self.assertTrue(all(self.targets.values()))
        self.assertEqual(len(self.small), 10)
        for case, data in self.archives.items():
            with self.subTest(case=case):
                self.assertEqual(tuple(data["ids"]), IDS)
                self.assertTrue(DEV.isdisjoint(data["ids"]))
                self.assertEqual(data["ms"].shape, (len(IDS),))
                self.assertTrue(np.isfinite(data["ms"]).all() and (data["ms"] > 0).all())
                np.testing.assert_array_equal(data["views"], [VIEWS[case.split("_")[1]]] * len(IDS))
                boxes = data["boxes"]
                self.assertEqual(boxes.shape[1], 7)
                self.assertTrue(np.isfinite(boxes).all())
                self.assertTrue(set(boxes[:, 0]) <= set(IDS))
                self.assertTrue((boxes[:, 6] == 0).all())
                self.assertTrue(((boxes[:, 5] >= 0.001) & (boxes[:, 5] <= 1)).all())
                for im in images:
                    sub = boxes[boxes[:, 0] == im["id"]]
                    self.assertLessEqual(len(sub), 300)
                    self.assertTrue((sub[:, 1:5] >= 0).all())
                    self.assertTrue((sub[:, 1:5] <= [im["width"], im["height"]] * 2).all())
                    # Clipping can collapse a low-confidence candidate. Ignore it before computing AP.
                    reviewed = sub[sub[:, 5] >= min(CUTS)]
                    self.assertTrue((reviewed[:, 3:5] > reviewed[:, 1:3]).all())
                    self.assertLessEqual(len(reviewed), 100)

    def test_independent_ap_and_thresholds(self):
        for case, rows in self.rows.items():
            oracle, ref_ap = coco_matches(self.gt, self.archives[case]["boxes"])
            with self.subTest(case=case):
                self.assertAlmostEqual(ap50(rows, len(self.gt["annotations"])), ref_ap, places=10)
                for cut in CUTS:
                    total = aggregate(rows, IDS, cut, self.small)
                    grouped = Counter()
                    for group in GROUPS.values():
                        reference = Counter()
                        for i in group:
                            ours = [a or 0 for s, a, _ in rows[i] if s >= cut]
                            expected = [int(a) for s, a, _ in oracle[i] if s >= cut]
                            self.assertEqual(ours, expected)
                            reference["tp"] += sum(a > 0 for a in expected)
                            reference["fp"] += expected.count(0)
                            reference["small"] += sum(a in self.small for a in expected)
                            fp_iou = [v for s, a, v in oracle[i] if s >= cut and a == 0]
                            reference["near_zero"] += sum(v < 0.1 for v in fp_iou)
                            reference["duplicate"] += sum(v >= 0.5 for v in fp_iou)
                            reference["partial"] += sum(0.1 <= v < 0.5 for v in fp_iou)
                        actual = aggregate(rows, group, cut, self.small)
                        self.assertEqual(actual, reference)
                        grouped.update(actual)
                    self.assertEqual(total, grouped)
                    self.assertEqual(total["fp"], sum(total[k] for k in ("near_zero", "partial", "duplicate")))

    def test_reported_scores_and_image_ids(self):
        with (ROOT / "comparison.csv").open() as f:
            scores = list(csv.DictReader(f))
        with (ROOT / "per_image.csv").open() as f:
            details = list(csv.DictReader(f))
        with (ROOT / "fp_overlap.csv").open() as f:
            errors = list(csv.DictReader(f))
        self.assertEqual(len(scores), len(CASES) * len(CUTS) * 3)
        self.assertEqual(len(details), len(CASES) * len(CUTS) * len(IDS))
        self.assertEqual(len(errors), len(CASES) * len(CUTS))
        for r in scores:
            case = f"{r['method']}_{r['mode']}"
            ids = IDS if r["batch"] == "pooled" else GROUPS[r["batch"]]
            values = aggregate(self.rows[case], ids, float(r["cutoff"]), self.small)
            self.assertEqual(int(r["tp"]), values["tp"])
            self.assertEqual(int(r["fp"]), values["fp"])
            self.assertEqual(int(r["small_tp"]), values["small"])
            if r["batch"] == "pooled":
                self.assertAlmostEqual(float(r["AP50"]), ap50(self.rows[case], 22), places=10)
        for r in details:
            case = f"{r['method']}_{r['mode']}"
            iid = int(r["image_id"])
            ids = {a for s, a, _ in self.rows[case][iid] if s >= float(r["cutoff"]) and a}
            self.assertEqual(json.loads(r["hits"]), sorted(ids))
            self.assertEqual(json.loads(r["misses"]), sorted(self.targets[iid].keys() - ids))
        for r in errors:
            case = f"{r['method']}_{r['mode']}"
            values = aggregate(self.rows[case], IDS, float(r["cutoff"]), self.small)
            self.assertEqual(int(r["distant"]), values["near_zero"])
            self.assertEqual(int(r["partial"]), values["partial"])
            self.assertEqual(int(r["duplicate"]), values["duplicate"])

    def test_image_pairs_and_hit_identity(self):
        for variant, mode, cut in product(("augmented", "mild"), VIEWS, CUTS):
            left, right = (self.rows[f"{m}_{mode}"] for m in ("repeat", variant))
            with self.subTest(variant=variant, mode=mode, threshold=cut):
                base, changed = [aggregate(rows, IDS, cut, self.small) for rows in (left, right)]
                delta = Counter()
                for i in IDS:
                    a, b = ({aid for s, aid, _ in rows[i] if s >= cut and aid} for rows in (left, right))
                    delta["tp"] += len(b - a) - len(a - b)
                    delta["small"] += len((b - a) & self.small) - len((a - b) & self.small)
                    delta["fp"] += sum(s >= cut and not aid for s, aid, _ in right[i])
                    delta["fp"] -= sum(s >= cut and not aid for s, aid, _ in left[i])
                for key in ("tp", "fp", "small"):
                    self.assertEqual(changed[key] - base[key], delta[key])


def summary():
    gt, targets, small, archives = load()
    print("case,AP50,cutoff,tp,fp,small,IoU<0.1,0.1<=IoU<0.5,duplicate")
    for case, data in archives.items():
        rows = match(data["boxes"], targets)
        score = ap50(rows, len(gt["annotations"]))
        for cut in CUTS:
            c = aggregate(rows, IDS, cut, small)
            print(case, round(score, 6), cut, c["tp"], c["fp"], c["small"], c["near_zero"],
                  c["partial"], c["duplicate"], sep=",")
    for mode, cut in product(VIEWS, CUTS):
        a, b = [match(archives[f"{method}_{mode}"]["boxes"], targets) for method in ("repeat", "augmented")]
        print(mode, cut, "augmented minus repeat by image", IDS)
        for key in ("tp", "fp", "small"):
            print(key, [aggregate(b, [i], cut, small)[key] - aggregate(a, [i], cut, small)[key] for i in IDS])


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        unittest.main()
