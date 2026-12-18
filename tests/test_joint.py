"""Check E14/15 using the archived labels. No images or model weights are required."""

import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prepare_joint import (
    BROAD,
    CAMPUS_OFFSET,
    DATA,
    PARTS,
    REPORT,
    collapse,
    load_partition,
    materialize,
    plans,
    summary,
)

GT = ROOT / "results/final/ground_truth"


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = plans(GT)

    def test_joint_is_train_only_with_no_collisions(self):
        joint = self.datasets["ext_joint"]
        campus_train = load_partition(GT, "campus", "train")
        new = [i for i in joint["train"]["images"] if i["file_name"].startswith("haida/")]
        self.assertEqual(len(new), 75)
        for i, c in zip(new, campus_train["images"], strict=True):
            self.assertEqual(i, {**c, "id": CAMPUS_OFFSET + c["id"], "file_name": "haida/" + c["file_name"]})
        ids = [i["id"] for p in PARTS for i in joint[p]["images"]]
        self.assertEqual(len(set(ids)), 1575)
        self.assertEqual(len(ids), len(set(ids)))
        boxes = joint["train"]["annotations"]
        self.assertEqual(len(boxes), 3894)
        self.assertEqual(len({a["id"] for a in boxes}), len(boxes))
        self.assertEqual({a["category_id"] for a in boxes}, {1})
        taco_train = load_partition(GT, "e5_1", "train")
        self.assertEqual(joint["train"]["images"][:1095], taco_train["images"])
        self.assertEqual(boxes[:3450], taco_train["annotations"])
        for a, c in zip(boxes[3450:], campus_train["annotations"], strict=True):
            self.assertEqual(a["image_id"], c["image_id"] + CAMPUS_OFFSET)
            self.assertEqual(a["bbox"], c["bbox"])
        for part in ("val", "test"):
            self.assertEqual(joint[part], load_partition(GT, "e5_1", part))

    def test_broad_is_a_lossless_partition_of_the_original_boxes(self):
        members = [member for labels in BROAD.values() for member in labels]
        self.assertEqual((len(BROAD), len(members), len(set(members))), (6, 10, 10))
        for p in PARTS:
            ten = load_partition(GT, "e5_10", p)
            six = self.datasets["e5_broad"][p]
            self.assertCountEqual(members, [cat["name"] for cat in ten["categories"]])
            self.assertEqual(six["images"], ten["images"])
            self.assertEqual([cat["name"] for cat in six["categories"]], list(BROAD))
            src = {cat["id"]: cat["name"] for cat in ten["categories"]}
            dst = {cat["id"]: cat["name"] for cat in six["categories"]}
            for old, new in zip(ten["annotations"], six["annotations"], strict=True):
                self.assertEqual(old, dict(new, category_id=old["category_id"]))
                self.assertIn(src[old["category_id"]], BROAD[dst[new["category_id"]]])
        with self.assertRaises(ValueError):
            collapse(dict(ten, categories=ten["categories"][:-1]))

    def test_audit_matches_archived_data(self):
        report = summary(self.datasets)
        self.assertNotIn(str(ROOT), REPORT.read_text())
        self.assertEqual(report, json.loads(REPORT.read_text()))
        self.assertEqual(report["ext_joint"]["train"]["campus_instances"], 444)
        self.assertEqual([report["e5_broad"][p]["images"] for p in PARTS], [1095, 199, 206])
        self.assertEqual([report["e5_broad"][p]["instances"] for p in PARTS], [3450, 690, 644])

    def test_materialize_keeps_source_and_rejects_geometry_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "e5_10"
            parts = {}
            for iid, p in enumerate(PARTS):
                (src / "images" / p).mkdir(parents=True)
                (src / "labels" / p).mkdir(parents=True)
                (src / "images" / p / "tiny.jpg").write_bytes(b"original image")
                (src / "labels" / p / "tiny.txt").write_text("9 0.5 0.5 0.25 0.5\n")
                parts[p] = {
                    "images": [{"id": iid, "file_name": "tiny.jpg", "width": 100, "height": 100}],
                    "annotations": [{"image_id": iid, "category_id": 5, "bbox": [37.5, 25, 25, 50]}],
                    "categories": [{"name": n} for n in BROAD],
                }
            materialize("e5_broad", parts, root / "out", root)
            self.assertEqual((root / "out/labels/train/tiny.txt").read_text(), "4 0.5 0.5 0.25 0.5\n")
            self.assertEqual((src / "labels/train/tiny.txt").read_text(), "9 0.5 0.5 0.25 0.5\n")
            self.assertEqual((root / "out/images/test/tiny.jpg").read_bytes(), b"original image")
            parts["train"]["annotations"][0]["bbox"][2] = 50
            with self.assertRaisesRegex(ValueError, "geometry"):
                materialize("e5_broad", parts, root / "changed", root)

    @unittest.skipUnless((DATA / "e5_broad").is_dir() and (DATA / "ext_joint").is_dir(), "local images absent")
    def test_all_materialized_files(self):
        for name, parts in self.datasets.items():
            root = DATA / name
            cfg = yaml.safe_load((root / "data.yaml").read_text())
            self.assertEqual(cfg["names"], {c["id"] - 1: c["name"] for c in parts["train"]["categories"]})
            for part, gt in parts.items():
                self.assertEqual(json.loads((root / f"gt_coco_{part}.json").read_text()), gt)
                folder = root / cfg[part]
                self.assertEqual(
                    {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()},
                    {i["file_name"] for i in gt["images"]},
                )
                by_id = defaultdict(list)
                for a in gt["annotations"]:
                    by_id[a["image_id"]].append(a["category_id"] - 1)
                for i in gt["images"]:
                    rows = (root / "labels" / part / Path(i["file_name"]).with_suffix(".txt")).read_text().splitlines()
                    self.assertEqual([int(r.split()[0]) for r in rows], by_id[i["id"]])


if __name__ == "__main__":
    unittest.main()
