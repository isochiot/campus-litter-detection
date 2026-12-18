"""Check same-image Copy-Paste and verify the complete prepared set when available."""

import hashlib
import json
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_paste import (
    BASE,
    OUT,
    REPORT,
    clear,
    composite,
    cutout,
    isolated,
    read_gt,
    training_pool,
    yolo,
)


class CopyPasteTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 320, 3), dtype=np.uint8)
        self.image[75:85, 150:160, 0] = 200
        self.image[75:85, 160:170, 1] = 200
        self.donor = {
            "id": 300,
            "image_id": 2,
            "bbox": [300, 150, 20, 20],
            "iscrowd": 0,
            "segmentation": [[300, 150, 320, 150, 300, 170]],
        }
        self.box = (150, 75, 10, 10)

    def test_train_whitelist_and_upright_scaling(self):
        im = {"id": 2, "width": 320, "height": 160, "file_name": "sample.jpg"}
        train = {"images": [im], "annotations": [{"image_id": 2, "bbox": self.box}]}
        meta = {
            "images": [dict(im, width=640, height=320)],
            "annotations": [self.donor, {"image_id": 3}],
        }
        images, labels, donors = training_pool(meta, train)
        self.assertEqual(set(images), {2})
        self.assertEqual(labels[2], [self.box])
        self.assertEqual(dict(donors), {2: [(self.donor, 0.5, 0.5)]})

    def test_polygon_not_rectangle_and_reproducible(self):
        donor = (self.donor, 0.5, 0.5)
        patch, _, _ = cutout(self.image, donor, random.Random(42))
        self.assertTrue((patch[:, :, 3] == 0).any())
        self.assertTrue((patch[:, :, 3] == 1).any())
        self.assertTrue((patch[:, :, 1:] <= 1).all())
        original = self.image.copy()
        modified, records = composite(self.image, [donor], [self.box], random.Random(42))
        self.assertEqual(len(records), 1)
        self.assertEqual(records, composite(self.image, [donor], [self.box], random.Random(42))[1])
        self.assertTrue(np.array_equal(original, self.image))
        x, y, w, h = records[0]["bbox"]
        self.assertTrue(clear((x, y, w, h), [self.box]))
        self.assertGreater(modified[y : y + h, x : x + w, 0].max(), 100)
        modified[y : y + h, x : x + w] = original[y : y + h, x : x + w]
        np.testing.assert_array_equal(modified, original)

    def test_occluded_or_attached_parts_are_not_copied(self):
        self.assertTrue(isolated(self.box, [self.box, (159, 75, 10, 10)]))
        self.assertFalse(isolated(self.box, [self.box, (158, 75, 10, 10)]))
        self.assertFalse(isolated(self.box, [self.box, (100, 60, 100, 70)]))

    def test_no_valid_destination_preserves_pixels(self):
        out, copies = composite(self.image, [(self.donor, 0.5, 0.5)], [(0, 0, 320, 160)], random.Random(1))
        self.assertEqual(copies, [])
        np.testing.assert_array_equal(out, self.image)
        self.assertFalse(clear((2, 2, 10, 10), [(11, 10, 5, 6)]))
        self.assertTrue(clear((2, 2, 10, 10), [(15, 2, 10, 10)]))

    @unittest.skipUnless((OUT / "manifest.json").exists(), "Run prepare_paste.py for the dataset check")
    def test_manifest_and_all_written_labels(self):
        report = json.loads(REPORT.read_text())
        manifest = (OUT / "manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), report["manifest_sha256"])
        records = json.loads(manifest)
        self.assertEqual(len(records), 1095)
        config = yaml.safe_load((OUT / "data.yaml").read_text())
        self.assertEqual(config["names"], {0: "Litter"})
        self.assertNotIn("test", config)
        for split, n in (("train", 2190), ("val", 199)):
            for folder, suffix in (("images", ".jpg"), ("labels", ".txt")):
                path = Path(folder) / split
                self.assertEqual(sum(f.suffix.lower() == suffix for f in (OUT / path).rglob("*")), n)
                for im in read_gt(split)["images"]:
                    rel = Path(im["file_name"])
                    file = path / (rel if folder == "images" else rel.with_suffix(suffix))
                    self.assertTrue((BASE / file).samefile(OUT / file))

        images, labels, donors = training_pool(
            json.loads((ROOT / "data/annotations.json").read_text()), read_gt("train")
        )
        total, small, pasted = 0, 0, 0
        for r in records:
            iid = r["parent_id"]
            im = images[iid]
            w, h = im["width"], im["height"]
            rel = Path(r["file_name"])
            with Image.open(OUT / "images/train" / rel) as pic:
                self.assertEqual(pic.size, (w, h))
                self.assertEqual(pic.getexif().get(274, 1), 1)
            expected = (BASE / "labels/train" / Path(im["file_name"]).with_suffix(".txt")).read_text()
            self.assertIn(len(r["copies"]), (1, 2, 3))
            boxes = labels[iid].copy()
            for c in r["copies"]:
                self.assertIn(c["annotation_id"], {a["id"] for a, _, _ in donors[iid]})
                self.assertTrue(clear(c["bbox"], boxes))
                x, y, bw, bh = c["bbox"]
                self.assertTrue(0 <= x < x + bw <= w and 0 <= y < y + bh <= h)
                self.assertLess(bw * bh * (640 / max(w, h)) ** 2, 1024)
                expected += yolo(c["bbox"], w, h)
                boxes.append(c["bbox"])
                pasted += 1
            self.assertEqual((OUT / "labels/train" / rel.with_suffix(".txt")).read_text(), expected)
            total += len(boxes)
            small += sum(bw * bh * (640 / max(w, h)) ** 2 < 1024 for _, _, bw, bh in boxes)
        self.assertEqual(total + 3450, report["train"]["boxes"])
        self.assertEqual(small + 1721, report["train"]["small"])
        self.assertEqual(pasted, report["derived"]["pasted"])


if __name__ == "__main__":
    unittest.main()
