"""Offline checks of final study protocols on synthetic boxes."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_final import ap50_from_ranks, group_id
from final_metrics import Review, calibrate, coco, reliability
from predict_final import views


class E5Tests(unittest.TestCase):
    def setUp(self):
        self.gt = {
            "info": {},
            "images": [{"id": 1}, {"id": 2}],
            "categories": [{"id": 1, "name": "litter"}],
            "annotations": [
                {"image_id": 1, "category_id": 1, "id": 1, "area": 900, "iscrowd": 0, "bbox": [0, 0, 30, 30]}
            ],
        }
        self.dets = [
            {"image_id": i, "score": s, "bbox": [0, 0, w, w], "category_id": 1}
            for i, s, w in [(1, 0.62, 33), (1, 0.45, 30), (2, 0.25, 22)]
        ]

    def test_rematch_uses_predicted_area_for_cutoff_and_true_area_for_recall(self):
        review = Review(self.gt, self.dets)
        fixed = review.point()
        self.assertEqual((fixed["tp"], fixed["fp"], fixed["empty_triggered"]), (1, 2, 1))
        split = review.point(0.4, 0.7)
        self.assertEqual((split["small"], split["fp"], split["tp"]), (1.0, 0, 1))
        self.assertIsNone(split["large"])
        policies, _ = review.select()
        self.assertLessEqual(policies["size"]["fp_image"], 1.0)
        self.assertGreaterEqual(policies["size"]["f1"], policies["global"]["f1"])

    def test_ap50_matches_coco_including_blank_prediction(self):
        result, records = coco(self.gt, self.dets, return_matches=True)
        hits = np.array([hit for _, _, hit in records])
        self.assertEqual(hits.tolist(), [True, False, False])
        self.assertAlmostEqual(ap50_from_ranks(hits, np.ones(3), 1), result["AP50"])
        self.assertEqual(coco(self.gt, [])["AP50"], 0)
        self.assertAlmostEqual(ap50_from_ranks(np.array([False, True]), np.array([0, 2]), 2), 1.0)

    def test_score_bins_and_no_fit_on_constant_labels(self):
        result = reliability(np.array([0.0, 0.19, 1.0]), np.array([0, 1, 1]))
        self.assertAlmostEqual(result["ece"], 0.27)
        self.assertEqual(result["bins"][-1]["bin"], 9)
        empty = Review(self.gt, [])
        self.assertNotIn("rescaled", calibrate(empty, empty))

    def test_class_mismatch_is_a_miss(self):
        wrong = dict(self.dets[0], category_id=2)
        p = Review(self.gt, [wrong]).point()
        self.assertEqual((p["fp"], p["fn"]), (1, 1))

    def test_tiling_covers_both_orientation_edges(self):
        for h, w in [(576, 1024), (1024, 576), (360, 1280)]:
            image = np.zeros((h, w, 3), np.uint8)
            crops, starts = views(image, True)
            seen = np.zeros((h, w), bool)
            for crop, (x, y) in list(zip(crops, starts))[1:]:
                seen[y : y + crop.shape[0], x : x + crop.shape[1]] = True
            self.assertTrue(seen.all())

    def test_frozen_partitions(self):
        split = json.loads((ROOT / "configs/splits/full.json").read_text())["split_of"]
        groups = {}
        for im in json.loads((ROOT / "data/annotations.json").read_text())["images"]:
            part = split[str(im["id"])]
            self.assertEqual(groups.setdefault(group_id(im), part), part)
        self.assertEqual(list(groups.values()).count("test"), 25)
        campus = json.loads((ROOT / "configs/splits/campus.json").read_text())
        self.assertEqual(len(campus["split_of"]), 234)
        self.assertEqual(campus["groups"]["data7_DJI"], "test")
        self.assertTrue(all(p == "test" for i, p in campus["split_of"].items() if int(i) >= 7000))


if __name__ == "__main__":
    unittest.main()
