"""Check published splits and run a miniature conversion without network or GPU."""

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class DatasetTests(unittest.TestCase):
    def test_frozen_splits(self):
        meta = read_json(ROOT / "data/annotations.json")
        full = read_json(ROOT / "configs/splits/full.json")["split_of"]
        subset = read_json(ROOT / "configs/splits/subset.json")["split_of"]
        self.assertEqual(set(full), {str(im["id"]) for im in meta["images"]})
        self.assertEqual(Counter(full.values()), {"train": 1095, "val": 199, "test": 206})
        self.assertEqual(Counter(subset.values()), {"train": 729, "val": 149, "test": 156})
        self.assertLessEqual(subset.items(), full.items())
        targets = Counter(full[str(ann["image_id"])] for ann in meta["annotations"])
        self.assertEqual(targets, {"train": 3450, "val": 690, "test": 644})
        for path in (ROOT / "results").glob("*.json"):
            report = read_json(path)
            for metrics in report["results"].values():
                self.assertEqual(sum(metrics["counts"].values()), targets[report["split"]])

    def test_thumbnail_conversion_and_overwrite_protection(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            image = base / "thumb640x/batch_1/000001.jpg"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (100, 50)).save(image)
            ann_path = base / "annotations.json"
            ann_path.write_text(json.dumps({
                "images": [{"id": 0, "file_name": "batch_1/000001.jpg", "width": 200, "height": 100}],
                "annotations": [{"image_id": 0, "category_id": 1, "bbox": [20, 10, 40, 30]}],
                "categories": [{"id": 1, "name": "Cigarette"}],
            }), encoding="utf-8")
            out = base / "converted"
            command = [
                sys.executable, "-X", "utf8", str(ROOT / "tools/taco2yolo.py"),
                "--annotations", str(ann_path), "--source", "thumb640x",
                "--reuse-split", "configs/splits/full.json", "--out", str(out),
            ]
            subprocess.run(command, cwd=tmp, check=True, capture_output=True)
            part = read_json(ROOT / "configs/splits/full.json")["split_of"]["0"]
            gt = read_json(out / f"gt_coco_{part}.json")
            self.assertEqual(gt["annotations"][0]["bbox"], [10, 5, 20, 15])
            self.assertTrue((out / "images" / part / "batch_1/000001.jpg").is_file())
            sentinel = out / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            retry = subprocess.run(command, cwd=tmp, capture_output=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
