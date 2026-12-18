"""Check export geometry and identify leakage across the two development folds."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from project_paths import ROOT


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def intersects(a, b):
    x, y, w, h = a
    u, v, p, q = b
    return x < u + p and u < x + w and y < v + q and v < y + h


def verify(root):
    dev = ROOT / "runs/campustaco_v03/dev"
    orig = json.loads((dev / "annotations.json").read_text())
    photos = {i["id"]: i for i in orig["images"]}
    src = {a["id"]: a for a in orig["annotations"]}
    expected = set(range(1516, 1534))
    require(set(photos) == expected and len(src) == 23, "Unexpected development split")
    folds = {iid: "A" if iid <= 1526 else "B" for iid in expected}
    variants = {"orig", "view1", "view2", "neg", "paste1", "paste2", "mix1", "mix2"}
    gt = json.loads((root / "annotations.json").read_text())
    images = {i["id"]: i for i in gt["images"]}
    require(len(images) == len(gt["images"]) == 144, "Image IDs")
    require(len({a["id"] for a in gt["annotations"]}) == len(gt["annotations"]) == 223, "Box IDs")
    boxes = defaultdict(list)
    for a in gt["annotations"]:
        require(a["image_id"] in images and a["category_id"] == 1, a["id"])
        boxes[a["image_id"]].append(a)
    fingerprints, files = set(), set()
    index = defaultdict(set)
    counts = Counter()
    for iid, im in images.items():
        role, parent = im["variant"], im["parent_id"]
        name = f"{parent - 1499:06d}_{role}"
        path = root / "images/train" / (name + ".jpg")
        require(parent in expected and role in variants and im["fold"] == folds[parent], name)
        require(im["file_name"] == str(path.relative_to(root)) and name not in files, name)
        files.add(name)
        digest = hashlib.sha256(path.read_bytes()).digest()
        require(digest not in fingerprints, f"Duplicate {name}")
        fingerprints.add(digest)
        index["train_" + im["fold"]].add("./" + im["file_name"])
        if role == "orig":
            require((dev / photos[parent]["file_name"]).read_bytes() == path.read_bytes(), name)
            index["val_" + im["fold"]].add("./" + im["file_name"])
        pixels = cv2.imread(str(path))
        w, h = im["width"], im["height"]
        require(pixels is not None and pixels.shape[:2] == (h, w), name)
        rows = (root / "labels/train" / (name + ".txt")).read_text().splitlines()
        anns = boxes[iid]
        require(len(rows) == len(anns) and (not rows) == (role == "neg"), name)
        copied = [a for a in anns if a["pasted"]]
        require(len(copied) == (int(role[-1]) if role.startswith(("mix", "paste")) else 0), name)
        inherited = {a["source_id"] for a in anns if not a["pasted"]}
        originals = {k for k, a in src.items() if a["image_id"] == parent}
        require(inherited == (set() if role in ("neg", "paste1", "paste2") else originals), name)
        if role == "neg":
            crop = im["transform"]["crop"]
            require(crop[2:] == [w, h] and all(not intersects(crop, src[j]["bbox"]) for j in originals), name)
        for a, row in zip(anns, rows, strict=True):
            aid = a["source_id"]
            donor = src[aid]["image_id"]
            require(folds[donor] == im["fold"] and (parent != donor) == a["pasted"], name)
            x, y, bw, bh = a["bbox"]
            require(0 <= x < x + bw <= w and 0 <= y < y + bh <= h, name)
            require(math.isclose(bw * bh, a["area"]), name)
            cls, cx, cy, nw, nh = map(float, row.split())
            coords = [(cx - nw / 2) * w, (cy - nh / 2) * h, nw * w, nh * h]
            require(cls == 0 and np.allclose(coords, a["bbox"], atol=0.0001, rtol=0), name)
            if a["pasted"]:
                require(all(not intersects(a["bbox"], b["bbox"]) for b in anns if a != b), name)
            elif role.startswith("view"):
                mask = cv2.imread(str(dev / "masks" / f"{aid:06d}.png"), 0)
                mat = np.array(im["transform"]["matrix"])
                warped = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST)
                require(list(cv2.boundingRect(warped)) == a["bbox"], name)
            else:
                require(src[aid]["bbox"] == a["bbox"], name)
            counts["small"] += int(bw * bh * (640 / max(w, h)) ** 2 < 1024)
            counts["pasted"] += int(a["pasted"])
    require(counts == {"small": 92, "pasted": 108}, counts)
    for key, names in index.items():
        txt = (root / (key + ".txt")).read_text().splitlines()
        require(set(txt) == names and len(txt) == len(names), key)
    for train, val in (("A", "B"), ("B", "A")):
        cfg = yaml.safe_load((root / f"train_{train}.yaml").read_text())
        require(cfg == {"train": f"train_{train}.txt", "val": f"val_{val}.txt", "names": {0: "Litter"}}, cfg)
    print(
        f"Verified {len(files)} unique images, 223 boxes, {counts['small']} small and {counts['pasted']} pasted."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/campustaco_aug")
    verify(parser.parse_args().root)
