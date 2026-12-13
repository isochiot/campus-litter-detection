"""Offline checks for the single-class operating points and COCO size buckets."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluation import bucket_of, iou_xywh, recall_by_bucket


class EvaluationTests(unittest.TestCase):
    def test_size_boundaries(self):
        self.assertEqual(bucket_of(32**2 - 1), "small")
        self.assertEqual(bucket_of(32**2), "medium")
        self.assertEqual(bucket_of(96**2), "large")

    def test_iou(self):
        self.assertEqual(iou_xywh([0, 0, 4, 4], [0, 0, 2, 4]), 0.5)
        self.assertEqual(iou_xywh([0, 0, 4, 4], [4, 0, 4, 4]), 0.0)

    def test_one_match_per_target_and_background_false_positives(self):
        box = [0, 0, 10, 10]
        gt = {
            "images": [{"id": 1}, {"id": 2}],
            "annotations": [{"image_id": 1, "bbox": box, "area": 100}],
        }
        predictions = [
            {"image_id": 1, "bbox": box, "score": 0.25},
            {"image_id": 1, "bbox": box, "score": 0.90},
            {"image_id": 2, "bbox": box, "score": 0.40},
        ]
        metrics = recall_by_bucket(gt, predictions)
        self.assertEqual(metrics["0.25"]["small"], 1.0)
        self.assertEqual(metrics["0.25"]["precision"], 1 / 3)
        self.assertEqual(metrics["0.25"]["fp_per_image"], 1.0)
        self.assertEqual(metrics["0.5"]["precision"], 1.0)

    def test_background_only(self):
        gt = {"images": [{"id": 1}], "annotations": []}
        pred = [{"image_id": 1, "bbox": [0, 0, 8, 8], "score": 0.5}]
        metrics = recall_by_bucket(gt, pred)["0.25"]
        self.assertEqual(metrics["overall"], 0.0)
        self.assertEqual(metrics["fp_per_image"], 1.0)
