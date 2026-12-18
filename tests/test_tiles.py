"""Verify E10 geometry and sampling without requiring the TACO image archives."""

import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prepare_tiles import (
    ANNOTATIONS,
    DEST,
    SIDE,
    SOURCE,
    STATS,
    Tile,
    contained,
    offsets,
    plan,
    render,
)


class TileTests(unittest.TestCase):
    def test_terminal_alignment_and_small_frames(self):
        self.assertEqual(offsets(959), [])
        self.assertEqual(offsets(960), [0])
        self.assertEqual(offsets(3264), [0, 768, 1536, 2304])
        self.assertEqual(offsets(2448), [0, 768, 1488])

    def test_partial_objects_reject_the_crop(self):
        a = {"id": 1, "bbox": [0, 0, 40, 50]}
        b = {"id": 2, "bbox": [960, 0, 20, 20]}
        self.assertEqual(contained(0, 0, [a, b]), (1,))
        self.assertEqual(contained(0, 0, [b]), ())
        self.assertIsNone(contained(1, 0, [a, b]))
        self.assertIsNone(contained(1, 0, [b]))
        self.assertIsNone(contained(0, 0, [{"id": 3, "bbox": [-1, -1, 970, 970]}]))

    def test_upright_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for folder in ("images", "labels"):
                (out / folder / "train/tiles").mkdir(parents=True)
            src = out / "original.jpg"
            photo = Image.new("RGB", (960, 1200), "white")
            photo.paste("red", (0, 0, 960, 120))
            exif = photo.getexif()
            exif[274] = 6
            photo.save(src, exif=exif)
            tile = Tile(4, 240, 0, (8,))
            lookup = {8: {"image_id": 4, "bbox": [1080, 0, 120, 960]}}
            tag = render(src, {"width": 1200, "height": 960}, [tile], lookup, out)
            self.assertEqual(tag, 6)
            with Image.open(out / "images/train" / tile.path) as crop:
                self.assertEqual(crop.size, (960, 960))
                self.assertLess(crop.getpixel((930, 400))[1], 5)
                self.assertGreater(crop.getpixel((600, 400))[1], 250)
            label = (out / "labels/train" / tile.path.with_suffix(".txt")).read_text()
            self.assertEqual(list(map(float, label.split())), [0, .9375, .5, .125, 1.0])

    def test_frozen_plan_and_all_intersections(self):
        split = json.loads((ROOT / "configs/splits/full.json").read_text())["split_of"]
        meta = json.loads(ANNOTATIONS.read_text())
        train = {i["id"]: i for i in meta["images"] if split[str(i["id"])] == "train"}
        boxes = defaultdict(list)
        for a in meta["annotations"]:
            if a["image_id"] in train:
                boxes[a["image_id"]].append(a)
        tiles, small, _ = plan(train, boxes)
        audit = json.loads(STATS.read_text())
        self.assertEqual(len(tiles), 1095)
        self.assertEqual(len({t.path for t in tiles}), 1095)
        self.assertEqual(len(small), audit["train_full_small"])
        self.assertEqual(sum(not t.ids for t in tiles), audit["background_crops"])
        manifest = "".join(json.dumps(vars(t), sort_keys=True) + "\n" for t in tiles)
        self.assertEqual(hashlib.sha256(manifest.encode()).hexdigest(), audit["manifest_sha256"])
        seen = set()
        for t in tiles:
            self.assertIn(t.image_id, train)
            self.assertLessEqual(t.x + SIDE, train[t.image_id]["width"])
            self.assertLessEqual(t.y + SIDE, train[t.image_id]["height"])
            if t.ids:
                self.assertTrue(set(t.ids) - seen)
                seen.update(t.ids)
            for a in boxes[t.image_id]:
                x, y, w, h = a["bbox"]
                iw = max(0, min(t.x + SIDE, x + w) - max(x, t.x))
                ih = max(0, min(t.y + SIDE, y + h) - max(y, t.y))
                self.assertAlmostEqual(iw * ih, w * h if a["id"] in t.ids else 0)
        self.assertEqual(len(seen), audit["distinct_crop_boxes"])
        self.assertLessEqual(max(Counter(t.image_id for t in tiles).values()), 3)

    @unittest.skipUnless((DEST / "data.yaml").is_file(), "Run prepare_tiles.py for local file checks")
    def test_materialized_dataset(self):
        self.assertFalse((DEST / "images/test").exists())
        for part, n in [("train", 2190), ("val", 199)]:
            for folder, pattern in [("images", "*.[jJ][pP][gG]"), ("labels", "*.txt")]:
                old = SOURCE / folder / part
                new = DEST / folder / part
                self.assertEqual(len(list(new.rglob(pattern))), n)
                for path in old.rglob(pattern):
                    self.assertTrue(path.samefile(new / path.relative_to(old)))
        self.assertTrue((DEST / "gt_coco_val.json").samefile(SOURCE / "gt_coco_val.json"))
        lookup = {a["id"]: a for a in json.loads(ANNOTATIONS.read_text())["annotations"]}
        for line in (DEST / "tiles.jsonl").read_text().splitlines():
            tile = Tile(**json.loads(line))
            with Image.open(DEST / "images/train" / tile.path) as image:
                self.assertEqual(image.size, (SIDE, SIDE))
                image.verify()
            target = DEST / "labels/train" / tile.path.with_suffix(".txt")
            self.assertEqual(target.read_text(), tile.labels(lookup))


if __name__ == "__main__":
    unittest.main()
