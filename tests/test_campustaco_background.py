"""Offline checks for the screened CampusTACO background crops. No inference required."""

import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/campustaco_background"
RUN = ROOT / "runs/campustaco_background"
SOURCE = ROOT / "CampusTACO"
EVAL = list(range(1500, 1516))
DEV = list(range(1516, 1534))
METHODS = {"e9", "repeat", "augmented", "mild"}
CUTS = (0.25, 0.475)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestCampusTacoBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((OUT / "regions.json").read_text())
        cls.items = cls.record["items"]

    def test_parents_and_exclusions(self):
        self.assertEqual(sha(OUT / "regions.json"), (OUT / "regions.sha256").read_text().split()[0])
        self.assertEqual([r["id"] for r in self.items], EVAL + DEV)
        for key in ("source_sha256", "sha256"):
            self.assertEqual(len({r[key] for r in self.items}), 34)
        seen, candidates = set(), {}
        for item in self.items:
            iid = item["id"]
            name = f"{iid - 1499:06d}"
            batch = "campus_01" if iid < 1507 else "campus_02" if iid in EVAL else "campus_03"
            split = "eval" if iid in EVAL else "dev"
            self.assertEqual((item["name"], item["batch"], item["split"]), (name, batch, split))
            self.assertEqual(Path(item["source"]).with_suffix(""), Path(batch) / name)
            self.assertEqual(item["src"], f"images/{split}/{name}.png")
            width, height = item["size"]
            short = min(width, height)
            x, y, w, h = item["roi"]
            self.assertTrue(all(type(v) is int for v in item["roi"]))
            self.assertTrue(0 <= x < x + w <= width and 0 <= y < y + h <= height)
            if split == "eval":
                self.assertEqual((w, h), (round(short / 2), round(3 * short / 8)))
            gaps = []
            for obj in item["excluded"]:
                aid = obj["id"]
                self.assertNotIn(aid, seen)
                seen.add(aid)
                self.assertIs(type(obj["candidate"]), bool)
                if obj["candidate"]:
                    candidates[aid] = iid
                a, b, u, v = obj["bbox"]
                self.assertTrue(0 <= a < a + u <= width and 0 <= b < b + v <= height)
                # A box padded by ceil(5% of the short side) may touch, but never enter, the crop.
                horizontal = max(x, a) - min(x + w, a + u)
                vertical = max(y, b) - min(y + h, b + v)
                gaps.append(max(horizontal, vertical))
                self.assertGreaterEqual(gaps[-1], math.ceil(short / 20), (iid, aid))
            self.assertAlmostEqual(min(gaps), item["clearance"])
        self.assertEqual(seen, set(range(4784, 4835)))
        self.assertEqual(candidates, {4794: 1504, 4795: 1505, 4796: 1506, 4809: 1514, 4810: 1514, 4834: 1528})

    def test_thresholds_and_tables(self):
        record = self.record
        self.assertEqual(tuple(record["scores"]), CUTS)
        self.assertEqual((record["mode"], record["size"], record["half"]), ("tta", 1280, False))
        folder = OUT / "predictions"
        self.assertEqual(set(record["weights"]), METHODS)
        self.assertEqual({p.stem for p in folder.glob("*.npz")}, METHODS)
        with (OUT / "per_crop.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with (OUT / "comparison.csv").open() as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual((len(rows), len(summaries)), (128, 24))
        per_crop = {(r["method"], float(r["threshold"]), int(r["parent"])): r for r in rows}
        pooled = {(r["method"], float(r["threshold"]), r["batch"]): r for r in summaries}
        for method in METHODS:
            archive = folder / f"{method}.npz"
            meta = json.loads(archive.with_suffix(".json").read_text())
            self.assertEqual(meta["method"], method)
            self.assertEqual(meta["predictions_sha256"], sha(archive))
            self.assertEqual(meta["regions_sha256"], sha(OUT / "regions.json"))
            self.assertEqual([meta["weights"], meta["sha256"]], record["weights"][method])
            with np.load(archive, allow_pickle=False) as data:
                self.assertEqual(data["ids"].tolist(), EVAL)
                boxes = data["boxes"].astype(float)
            self.assertEqual(boxes.shape[1], 7)
            self.assertTrue(np.isfinite(boxes).all() and set(boxes[:, 0]) <= set(EVAL))
            self.assertTrue((boxes[:, 6] == 0).all() and ((0 <= boxes[:, 5]) & (boxes[:, 5] <= 1)).all())
            for cut in CUTS:
                groups = {"pooled": [], "campus_01": [], "campus_02": []}
                for r in self.items:
                    if r["id"] not in EVAL:
                        continue
                    sub = boxes[boxes[:, 0] == r["id"]]
                    lo, hi = sub[:, 1:3], sub[:, 3:5]
                    self.assertTrue((lo >= 0).all() and (lo <= hi).all() and (hi <= r["roi"][2:]).all())
                    n = int(np.count_nonzero((hi > lo).all(axis=1) & (sub[:, 5] >= cut)))
                    row = per_crop[method, cut, r["id"]]
                    self.assertEqual((row["batch"], row["file"], int(row["fp"])), (r["batch"], r["name"], n))
                    groups[r["batch"]].append(n)
                    groups["pooled"].append(n)
                for batch, counts in groups.items():
                    row = pooled[method, cut, batch]
                    alerted = np.count_nonzero(counts)
                    fields = [int(row[k]) for k in ("crops", "fp", "alerted")]
                    self.assertEqual(fields, [len(counts), sum(counts), alerted])
                    self.assertAlmostEqual(float(row["fp_per_crop"]), np.mean(counts))
                    self.assertAlmostEqual(float(row["alert_rate"]), alerted / len(counts))

    def test_pixels_if_local(self):
        if not all((SOURCE / r["source"]).is_file() and (RUN / r["src"]).is_file() for r in self.items):
            self.skipTest("Local CampusTACO photos and crops are optional")
        import cv2

        for r in self.items:
            source, crop = SOURCE / r["source"], RUN / r["src"]
            self.assertEqual((sha(source), sha(crop)), (r["source_sha256"], r["sha256"]))
            original, patch = cv2.imread(str(source)), cv2.imread(str(crop))
            self.assertEqual(list(original.shape[1::-1]), r["size"])
            x, y, w, h = r["roi"]
            self.assertTrue(np.array_equal(original[y : y + h, x : x + w], patch), r["src"])


if __name__ == "__main__":
    unittest.main()
