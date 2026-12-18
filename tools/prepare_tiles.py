"""Build E10 full-frame + raw JPEG crops. Run after tools/prepare_final.py."""

import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
from project_paths import ANNOTATIONS, RESULTS, ROOT

DATA = ROOT / "data"
SOURCE = DATA / "e5_1"
DEST = DATA / "ext_tiles"
STATS = RESULTS / "extended/tiles.json"
SIDE, STEP, SEED = 960, 768, 42
MAX_POSITIVE = 3


def offsets(length):
    """Anchor the last square to the far edge, skipping undersized photos."""
    end = length - SIDE
    return list(range(0, end, STEP)) + [end] if end >= 0 else []


def contained(x, y, annotations):
    """Reject the whole crop on *any* partial intersection, even a one-pixel sliver."""
    ids = []
    for a in annotations:
        l, t, w, h = a["bbox"]
        r, b = l + w, t + h
        if r <= x or b <= y or l >= x + SIDE or t >= y + SIDE:
            continue
        if l < x or t < y or r > x + SIDE or b > y + SIDE:
            return None
        ids.append(a["id"])
    return tuple(ids)


@dataclass(frozen=True)
class Tile:
    image_id: int
    x: int
    y: int
    ids: tuple

    @property
    def path(self):
        return Path("tiles") / f"taco_{self.image_id}_{self.x}_{self.y}.jpg"

    def labels(self, lookup):
        lines = []
        for aid in self.ids:
            a = lookup[aid]
            if a["image_id"] != self.image_id:
                raise ValueError("Mismatched crop annotation")
            l, t, w, h = a["bbox"]
            box = ((l - self.x + w / 2) / SIDE, (t - self.y + h / 2) / SIDE, w / SIDE, h / SIDE)
            lines.append("0 " + " ".join(f"{n:.8f}" for n in box) + "\n")
        return "".join(lines)


def plan(images, annotations):
    """Select complete, complementary positive crops and distinct background sources."""
    rng = random.Random(SEED)
    counts = Counter()
    positives, backgrounds = [], []
    small = set()
    for iid, im in sorted(images.items()):
        w, h = im["width"], im["height"]
        boxes = annotations[iid]
        small.update(a["id"] for a in boxes if a["bbox"][2] * a["bbox"][3] * (640 / max(w, h)) ** 2 < 32**2)
        choices, empty = [], []
        for y in offsets(h):
            for x in offsets(w):
                ids = contained(x, y, boxes)
                if ids is None:
                    counts["partial_rejected"] += 1
                elif ids:
                    counts["positive"] += 1
                    choices.append(Tile(iid, x, y, ids))
                else:
                    counts["background"] += 1
                    empty.append(Tile(iid, x, y, ()))
        if not choices:
            if empty:
                backgrounds.append(rng.choice(empty))
            continue

        # Shuffle once to break ties reproducibly. Never add an all-repeat positive.
        rng.shuffle(choices)
        seen = set()
        for _ in range(MAX_POSITIVE):
            def priority(tile, seen=seen):
                new = set(tile.ids) - seen
                return len(new & small), len(new)

            winner = max(choices, key=priority)
            if not set(winner.ids) - seen:
                break
            positives.append(winner)
            seen.update(winner.ids)

    n_background = len(images) - len(positives)
    if not 0 < n_background <= len(backgrounds):
        raise ValueError("The frozen TACO sample cannot supply the planned crop mix")
    selected = positives + rng.sample(backgrounds, n_background)
    return selected, small, counts


def render(path, im, tiles, lookup, out):
    with Image.open(path) as src, ImageOps.exif_transpose(src) as pic:
        if pic.size != (im["width"], im["height"]):
            raise ValueError(f"Unexpected upright dimensions: {path}")
        for tile in tiles:
            x, y = tile.x, tile.y
            crop = pic.crop((x, y, x + SIDE, y + SIDE)).convert("RGB")
            crop.save(out / "images/train" / tile.path, quality=95, subsampling=0)
            (out / "labels/train" / tile.path.with_suffix(".txt")).write_text(tile.labels(lookup))
        return src.getexif().get(274, 1)


def link_full_frames(out, images, split):
    for iid, im in images.items():
        part = split[str(iid)]
        if part not in ("train", "val"):
            continue
        name = Path(im["file_name"])
        for folder, rel in [("images", name), ("labels", name.with_suffix(".txt"))]:
            path = Path(folder) / part / rel
            (out / path).parent.mkdir(exist_ok=True, parents=True)
            os.link(SOURCE / path, out / path)
    os.link(SOURCE / "gt_coco_val.json", out / "gt_coco_val.json")


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to replace existing data in {DEST}")
    frozen = json.loads((ROOT / "configs/splits/full.json").read_text())["split_of"]
    base = json.loads((SOURCE / "split.json").read_text())
    if base["split_of"] != frozen or base["classes"] != ["Litter"]:
        raise ValueError("Expected the original e5_1 single-class split")
    meta = json.loads(ANNOTATIONS.read_text())
    images = {i["id"]: i for i in meta["images"]}
    train = {k: i for k, i in images.items() if frozen[str(k)] == "train"}
    if len(train) != 1095 or Counter(frozen.values()) != {"train": 1095, "val": 199, "test": 206}:
        raise ValueError("Unexpected TACO partition")
    annotations = defaultdict(list)
    lookup = {}
    for a in meta["annotations"]:
        if a["image_id"] in train:
            annotations[a["image_id"]].append(a)
            lookup[a["id"]] = a
    tiles, tiny, counts = plan(train, annotations)
    selected = defaultdict(list)
    for tile in tiles:
        if tile.image_id not in train or contained(tile.x, tile.y, annotations[tile.image_id]) != tile.ids:
            raise ValueError("Crop outside training set or incomplete labels")
        selected[tile.image_id].append(tile)
    if len({t.path for t in tiles}) != len(train):
        raise ValueError("Duplicate or missing crop")
    orientations = Counter()
    print(f"Decoding {len(selected)} original train images for {len(tiles)} crops", flush=True)
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".e10-") as tmp:
        out = Path(tmp) / DEST.name
        for folder in ("images", "labels"):
            (out / folder / "train/tiles").mkdir(parents=True)
        link_full_frames(out, images, frozen)
        for n, (iid, group) in enumerate(sorted(selected.items()), 1):
            im = train[iid]
            tag = render(DATA / im["file_name"], im, group, lookup, out)
            orientations[tag] += 1
            if n % 100 == 0:
                print(f"{n}/{len(selected)}", flush=True)
        manifest = "".join(json.dumps(vars(t), sort_keys=True) + "\n" for t in tiles)
        (out / "tiles.jsonl").write_text(manifest)
        (out / "data.yaml").write_text(
            f"path: {DEST.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: Litter\n"
        )
        out.rename(DEST)

    ids = [aid for tile in tiles for aid in tile.ids]
    enlarged = {aid for aid in set(ids) & tiny
                if lookup[aid]["bbox"][2] * lookup[aid]["bbox"][3] * (640 / SIDE)**2 >= 32**2}
    stats = {
        "seed": SEED, "tile_side": SIDE, "stride": STEP, "max_tiles_per_parent": MAX_POSITIVE,
        "candidate_windows": dict(counts), "train_full": len(train), "train_crops": len(tiles),
        "train_total": len(train) + len(tiles), "val_full": 199, "val_crops": 0,
        "train_full_boxes": len(lookup), "train_full_small": len(tiny), "crop_boxes": len(ids),
        "train_total_boxes": len(lookup) + len(ids), "distinct_crop_boxes": len(set(ids)),
        "distinct_small_boxes_recropped": len(set(ids) & tiny), "small_to_non_small": len(enlarged),
        "distinct_crop_parents": len(selected), "crop_parent_orientation_tags": dict(sorted(orientations.items())),
        "positive_crops": sum(bool(t.ids) for t in tiles),
        "crops_with_originally_small": sum(bool(tiny.intersection(t.ids)) for t in tiles),
        "background_crops": sum(not t.ids for t in tiles),
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
    }
    STATS.parent.mkdir(exist_ok=True, parents=True)
    STATS.write_text(json.dumps(stats, indent=2) + "\n")
    print(STATS.read_text())


if __name__ == "__main__":
    main()
