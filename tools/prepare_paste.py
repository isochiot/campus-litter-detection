"""E12: offline same-image Copy-Paste, using only the E5 training partition."""

import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from project_paths import ANNOTATIONS, RESULTS, ROOT
from pycocotools import mask

BASE = ROOT / "data/e5_1"
OUT = ROOT / "data/ext_paste"
REPORT = RESULTS / "extended/paste.json"
SEED = 42


def isolated(box, labels):
    """Skip occluded fragments and attached parts, e.g. a cap inside a bottle box."""
    x, y, w, h = box
    overlaps = 0
    for u, v, a, b in labels:
        iw = max(0, min(u + a, x + w) - max(u, x))
        ih = max(0, min(v + b, y + h) - max(v, y))
        overlaps += iw * ih > 0.10 * w * h
    return overlaps == 1  # Only the donor itself may have substantial overlap.


def training_pool(meta, train):
    """Whitelist parents before grouping original COCO polygons. IDs differ from E5 box IDs."""
    images = {im["id"]: im for im in train["images"]}
    original = {im["id"]: im for im in meta["images"] if im["id"] in images}
    labels, eligible = defaultdict(list), defaultdict(list)
    for a in train["annotations"]:
        labels[a["image_id"]].append(a["bbox"])
    for a in meta["annotations"]:
        iid = a["image_id"]
        if iid not in images:
            continue
        old, im = original[iid], images[iid]
        if old["file_name"] != im["file_name"]:
            raise ValueError("Image ID does not match the upright cache")
        sx, sy = im["width"] / old["width"], im["height"] / old["height"]
        box = [v * s for v, s in zip(a["bbox"], (sx, sy, sx, sy))]
        _, _, w, h = box
        d = sqrt(w * h) * 640 / max(im["width"], im["height"])
        if 4 <= d < 32 and a["segmentation"] and not a["iscrowd"]:
            if not any(tuple(box) == tuple(b) for b in labels[iid]):
                raise ValueError(f"Polygon coordinate mismatch for training image {iid}")
            if isolated(box, labels[iid]):
                eligible[iid].append((a, sx, sy))
    return images, labels, eligible


def cutout(image, donor, rng):
    """Rasterize all parts in a local ROI and interpolate premultiplied colors."""
    a, sx, sy = donor
    height, width = image.shape[:2]
    polys = [np.asarray(p).reshape(-1, 2) * [sx, sy] for p in a["segmentation"]]
    points = np.concatenate(polys)
    x, y = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    x2, y2 = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int))
    if x2 <= x or y2 <= y:
        return None
    local = [(p - [x, y]).ravel().tolist() for p in polys]
    alpha = mask.decode(mask.merge(mask.frPyObjects(local, int(y2 - y), int(x2 - x))))
    if alpha.sum() < 16:
        return None
    dx, dy, w, h = cv2.boundingRect(alpha)
    x, y = int(x + dx), int(y + dy)
    alpha = alpha[dy : dy + h, dx : dx + w].astype(np.float32)
    scale = 640 / max(height, width)
    ratio = min(rng.uniform(0.9, 1.25), 31 / (scale * sqrt(w * h)))
    size = round(w * ratio), round(h * ratio)
    if min(size) < 3 or scale * sqrt(size[0] * size[1]) >= 32:
        return None
    colors = image[y : y + h, x : x + w] * alpha[:, :, None]
    rgba = cv2.resize(np.dstack([colors, alpha]), size, interpolation=cv2.INTER_LINEAR)
    flip = rng.random() < 0.5
    if flip:
        rgba = rgba[:, ::-1]
    return rgba, (x, y, w, h), flip


def clear(box, occupied, pad=3):
    """Leave a margin between each new label and every existing label."""
    x, y, w, h = box
    return all(
        x + w + pad <= u or u + a + pad <= x or y + h + pad <= v or v + b + pad <= y
        for u, v, a, b in occupied
    )


def surrounding_color(image, box):
    """Sample background just outside the object's bounding box."""
    x, y, w, h = box
    xs = np.linspace(x - 3, x + w + 2, 6).round().astype(int).clip(0, image.shape[1] - 1)
    ys = np.linspace(y - 3, y + h + 2, 6).round().astype(int).clip(0, image.shape[0] - 1)
    edges = np.vstack([image[ys[0], xs], image[ys[-1], xs], image[ys, xs[0]], image[ys, xs[-1]]])
    return edges.mean(axis=0)


def location(image, donor_box, size, occupied, rng):
    """Search locally, preferring similar background colors at a similar vertical position."""
    height, width = image.shape[:2]
    w, h = size
    length = max(height, width)
    x, y, sw, sh = donor_box
    cx, cy = x + sw / 2, y + sh / 2
    bg = surrounding_color(image, donor_box)
    best, cost = None, float("inf")
    for _ in range(32):
        u = round(cx + rng.uniform(-0.25, 0.25) * length - w / 2)
        v = round(cy + rng.uniform(-0.12, 0.12) * length - h / 2)
        box = (u, v, w, h)
        if u < 3 or v < 3 or u + w + 3 > width or v + h + 3 > height or not clear(box, occupied):
            continue
        score = np.abs(surrounding_color(image, box) - bg).mean() + 120 * abs(v + h / 2 - cy) / length
        if score < cost:
            best, cost = box, score
    return best


def composite(image, donors, labels, rng):
    occupied, copies = list(labels), []
    output = image.copy()
    target = rng.randint(1, min(3, len(donors)))
    for donor in rng.sample(donors, len(donors)):
        obj = cutout(image, donor, rng)
        if obj is None:
            continue
        rgba, origin, flip = obj
        box = location(image, origin, rgba.shape[1::-1], occupied, rng)
        if box is None:
            continue
        x, y, w, h = box
        view = output[y : y + h, x : x + w]
        view[:] = np.rint(rgba[:, :, :3] + (1 - rgba[:, :, 3:]) * view).clip(0, 255)
        occupied.append(box)
        copies.append({"annotation_id": donor[0]["id"], "bbox": box, "flip": flip})
        if len(copies) == target:
            break
    return output, copies


def yolo(box, width, height):
    x, y, w, h = box
    values = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
    return "0 " + " ".join(f"{v:.8f}" for v in values) + "\n"


def link_split(output, part, gt):
    for im in gt["images"]:
        rel = Path(im["file_name"])
        for folder, name in [("images", rel), ("labels", rel.with_suffix(".txt"))]:
            path = Path(folder) / part / name
            (output / path).parent.mkdir(parents=True, exist_ok=True)
            os.link(BASE / path, output / path)


def read_gt(part):
    gt = json.loads((BASE / f"gt_coco_{part}.json").read_text())
    split = json.loads((ROOT / "configs/splits/full.json").read_text())["split_of"]
    expected = {int(k) for k, v in split.items() if v == part}
    if {im["id"] for im in gt["images"]} != expected or len(gt["images"]) != len(expected):
        raise ValueError(f"Unexpected E5 {part} partition")
    return gt


def prepare(output):
    rng = random.Random(SEED)
    train = read_gt("train")
    meta = json.loads(ANNOTATIONS.read_text())
    images, labels, eligible = training_pool(meta, train)
    link_split(output, "train", train)
    for folder in ("images", "labels"):
        (output / folder / "train/paste").mkdir()
    records, seen = [], set()
    inherited, pasted, skipped = 0, 0, 0
    added_sizes, categories = Counter(), Counter()
    cat = {c["id"]: c["name"] for c in meta["categories"]}
    anns = {a["id"]: a for a in meta["annotations"] if a["image_id"] in images}
    while len(records) < len(images):
        start = len(records)
        for iid in rng.sample(sorted(eligible), len(eligible)):
            im = images[iid]
            name, w, h = Path(im["file_name"]), im["width"], im["height"]
            with Image.open(BASE / "images/train" / name) as src:
                if src.size != (w, h) or src.getexif().get(274, 1) != 1:
                    raise ValueError(f"Expected upright E5 image {name}")
                modified, copies = composite(np.asarray(src.convert("RGB")), eligible[iid], labels[iid], rng)
            key = (
                iid,
                tuple((c["annotation_id"], c["bbox"], c["flip"]) for c in copies),
            )
            if not copies or key in seen:
                skipped += 1
                continue
            seen.add(key)
            stem = f"paste/{len(records):05d}_{iid}"
            Image.fromarray(modified).save(
                output / "images/train" / (stem + ".jpg"), quality=95, subsampling=0
            )
            original = (BASE / "labels/train" / name.with_suffix(".txt")).read_text()
            if len(original.splitlines()) != len(labels[iid]) or not original.endswith("\n"):
                raise ValueError(f"Inconsistent base labels for {name}")
            extra = "".join(yolo(c["bbox"], w, h) for c in copies)
            (output / "labels/train" / (stem + ".txt")).write_text(original + extra)
            records.append({"file_name": stem + ".jpg", "parent_id": iid, "copies": copies})
            inherited += len(labels[iid])
            pasted += len(copies)
            for c in copies:
                a = anns[c["annotation_id"]]
                if a["image_id"] != iid:
                    raise ValueError("Cross-image donor")
                categories[cat[a["category_id"]]] += 1
                d = sqrt(c["bbox"][2] * c["bbox"][3]) * 640 / max(w, h)
                added_sizes["0-8" if d < 8 else "8-16" if d < 16 else "16-32"] += 1
            if len(records) == len(images):
                break
        if len(records) == start:
            raise ValueError("No placeable small instances in training split")

    manifest = json.dumps(records, sort_keys=True) + "\n"
    (output / "manifest.json").write_text(manifest)
    # Validation is linked only after training generation is complete. No test images are needed.
    val = read_gt("val")
    link_split(output, "val", val)
    config = {
        "path": str(OUT),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "Litter"},
    }
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    parents = Counter(r["parent_id"] for r in records)
    small = Counter(
        a["image_id"]
        for a in train["annotations"]
        if a["area"] * (640 / max(images[a["image_id"]]["width"], images[a["image_id"]]["height"])) ** 2
        < 1024
    )
    n = len(train["annotations"])
    return {
        "seed": SEED,
        "base": "data/e5_1",
        "output": "data/ext_paste",
        "original": {
            "images": len(images),
            "boxes": n,
            "small": sum(small.values()),
            "images_with_small": len(small),
        },
        "derived": {
            "images": len(records),
            "parents": len(parents),
            "eligible": len(eligible),
            "eligible_instances": sum(map(len, eligible.values())),
            "skipped": skipped,
            "inherited": inherited,
            "pasted": pasted,
            "copies_per_image": Counter(len(r["copies"]) for r in records),
            "images_per_parent": Counter(parents.values()),
            "pasted_by_size": added_sizes,
            "pasted_by_source_class": categories,
        },
        "train": {
            "images": len(images) + len(records),
            "boxes": n + inherited + pasted,
            "small": sum(small.values()) + sum(small[i] * v for i, v in parents.items()) + pasted,
        },
        "val": {"images": len(val["images"]), "boxes": len(val["annotations"])},
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
    }


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve or move the existing dataset at {OUT} before regenerating")
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        output = Path(tmp) / "dataset"
        result = prepare(output)
        output.rename(OUT)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(REPORT.read_text())


if __name__ == "__main__":
    main()
