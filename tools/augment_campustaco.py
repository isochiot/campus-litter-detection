"""Build a detection dataset from CampusTACO v0.3 dev photographs and instance masks only."""

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from evaluation import bucket_of
from prepare_paste import clear, yolo
from project_paths import ROOT, RUNS

DEV = RUNS / "campustaco_v03/dev"
SPLIT = ROOT / "configs/splits/campustaco_v03.json"
GROUND = ROOT / "configs/splits/campustaco_ground.json"
OUT = ROOT / "data/campustaco_aug"
SEED = 4220


def fold(iid):
    # Keep cups, bags and masks together. Files 20/21 and 26/27 also share scenery.
    if 1516 <= iid <= 1526:
        return "A"
    if 1527 <= iid <= 1533:
        return "B"
    raise ValueError(f"Image {iid} is outside the frozen development set")


def load():
    data = json.loads((DEV / "annotations.json").read_text())
    split = json.loads(SPLIT.read_text())["split_of"]
    allowed = {int(i) for i, role in split.items() if role == "dev"}
    images = {i["id"]: i for i in data["images"]}
    if allowed != set(range(1516, 1534)) or set(images) != allowed or len(data["images"]) != 18:
        raise ValueError("Expected only the 18 v0.3 development images")
    ground = json.loads(GROUND.read_text())
    labels = defaultdict(list)
    masks, photos, cuts = {}, {}, {}
    for iid, im in images.items():
        stem = f"{iid - 1499:06d}"
        if im["file_name"] != f"images/campus_03/{stem}.jpg":
            raise ValueError("Unexpected source path")
        photo = cv2.imread(str(DEV / im["file_name"]))
        if photo is None or photo.shape[:2] != (im["height"], im["width"]):
            raise ValueError(f"Dimensions changed for {stem}")
        photos[iid] = photo
    for ann in data["annotations"]:
        iid, aid = ann["image_id"], ann["id"]
        if iid not in allowed or aid in masks or not 4811 <= aid <= 4833:
            raise ValueError(f"Unexpected annotation {aid}")
        mask = cv2.imread(str(DEV / "masks" / f"{aid:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != photos[iid].shape[:2] or not np.any(mask):
            raise ValueError(f"Invalid binary mask {aid}")
        masks[aid] = mask
        x, y, w, h = cv2.boundingRect(mask)
        alpha = mask[y : y + h, x : x + w, None].astype(np.float32) / 255
        # Premultiply before interpolation to keep the donor's background out of edges.
        cuts[aid] = np.dstack([photos[iid][y : y + h, x : x + w] * alpha, alpha])
        labels[iid].append(ann)
    if set(masks) != set(range(4811, 4834)):
        raise ValueError("Incomplete development masks")
    for iid, image in photos.items():
        box = ground[f"{iid - 1499:06d}"]
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) < 300 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"Invalid ground crop for {iid}")
        if not clear(box, [ann["bbox"] for ann in labels[iid]], pad=20):
            raise ValueError(f"Ground crop too close to a label in {iid}")
    return images, labels, photos, masks, cuts, ground


def lighting(photo, gamma, tint):
    ramp = 255 * (np.arange(256) / 255.0) ** gamma
    lut = np.stack([ramp * (1 - tint), ramp, ramp * (1 + tint)], axis=1)
    return cv2.LUT(photo, np.clip(np.rint(lut), 0, 255).astype(np.uint8).reshape(256, 1, 3))


def transformed(photo, anns, masks, flip, rng):
    """Use a common affine map for color and masks, without padding or clipped instances."""
    h, w = photo.shape[:2]
    for _ in range(80):
        angle = rng.uniform(-6, 6)
        rad = math.radians(angle)
        zoom = math.cos(rad) + abs(math.sin(rad)) * max(w / h, h / w) + rng.uniform(0.002, 0.035)
        affine = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, zoom)
        if flip:
            affine[0] *= -1
            affine[0, 2] += w - 1
        boxes = []
        for a in anns:
            mask = masks[a["id"]]
            corners = cv2.transform(cv2.findNonZero(mask).astype(np.float32), affine).reshape(-1, 2)
            if np.any(corners < 1) or np.any(corners > [w - 2, h - 2]):
                break
            warped = cv2.warpAffine(mask, affine, (w, h), flags=cv2.INTER_NEAREST)
            boxes.append((a, list(cv2.boundingRect(warped)), False))
        if len(boxes) == len(anns):
            gamma = rng.uniform(0.78, 0.94) if flip else rng.uniform(1.08, 1.26)
            tint = rng.uniform(-0.045, 0.045)
            output = lighting(cv2.warpAffine(photo, affine, (w, h)), gamma, tint)
            return output, boxes, {"matrix": affine.tolist(), "gamma": gamma, "tint": tint}
    raise RuntimeError("No lossless framing for this source")


def rotate_cut(cut, target, rng):
    h, w = cut.shape[:2]
    affine = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), rng.uniform(-175, 175), 1)
    side = math.ceil(math.hypot(h, w)) + 2
    affine[:, 2] += [(side - w) / 2, (side - h) / 2]
    tmp = cv2.warpAffine(cut, affine, (side, side))
    x, y, tw, th = cv2.boundingRect((tmp[:, :, 3] > 0.35).astype(np.uint8))
    factor = min(target / math.sqrt(tw * th), 1.3)
    size = (max(4, round(tw * factor)), max(4, round(th * factor)))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(tmp[y : y + th, x : x + tw], size, interpolation=interp)


def blend(photo, patch, x, y):
    """Composite a soft contact shadow followed by the premultiplied foreground."""
    h, w = patch.shape[:2]
    sigma = max(0.65, min(h, w) * 0.038)
    pad = math.ceil(sigma * 4) + 3
    alpha = patch[:, :, 3]
    canvas = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    offset = max(1, round(sigma * 0.7))
    canvas[pad + offset : pad + offset + h, pad : pad + w] = alpha
    view = photo[y - pad : y + h + pad, x - pad : x + w + pad]
    if view.shape[:2] != canvas.shape:
        raise ValueError("Shadow extends beyond frame")
    shadow = cv2.GaussianBlur(canvas, (0, 0), sigma)
    view[:] = np.rint(view * (1 - 0.22 * shadow[:, :, None])).astype(np.uint8)
    region = photo[y : y + h, x : x + w]
    gain = np.clip(0.90 + (region.mean() - 95) / 950, 0.81, 1.04)
    pixels = gain * patch[:, :, :3] + (1 - alpha[:, :, None]) * region
    region[:] = np.rint(pixels).clip(0, 255).astype(np.uint8)


def add_objects(photo, zone, base, donors, cuts, uses, count, rng):
    output = photo.copy()
    x, y, w, h = zone
    occupied = [b for _, b, _ in base]
    avoid = {a["category_id"] for a, _, _ in base}
    copies = []
    scale = max(photo.shape[:2]) / 640
    for slot in range(count):
        # Keep naturally tiny items small. Vary both the scene and the donor type.
        low, high = ((12, 28) if count == 1 else (9, 21)) if slot == 0 else (37, 59)
        pool = [
            a
            for a in donors
            if a["category_id"] not in avoid and (not slot or a["category_id"] not in {7, 50, 59})
        ]
        if not pool:
            raise ValueError("Insufficient donor diversity")
        donor = min(pool, key=lambda a: uses[a["id"]] + rng.random())
        aid = donor["id"]
        patch = rotate_cut(cuts[aid], rng.uniform(low, high) * scale, rng)
        ph, pw = patch.shape[:2]
        margin = math.ceil(max(0.65, min(ph, pw) * 0.038) * 4) + 4
        dx, dy, bw, bh = cv2.boundingRect((patch[:, :, 3] >= 0.30).astype(np.uint8))
        if min(bw, bh) < 3:
            raise ValueError("Tiny pasted object")
        for _ in range(100):
            px = rng.randint(x + margin, x + w - pw - margin)
            py = rng.randint(y + margin, y + h - ph - margin)
            box = [px + dx, py + dy, bw, bh]
            if clear(box, occupied, pad=max(margin, round(0.035 * min(w, h)))):
                break
        else:
            raise RuntimeError("Unable to place separate targets")
        blend(output, patch, px, py)
        copies.append((donor, box, True))
        occupied.append(box)
        avoid.add(donor["category_id"])
        uses[aid] += 1
    return output, base + copies


def prepare(out):
    images, labels, photos, masks, cuts, ground = load()
    for kind in ("images", "labels"):
        (out / kind / "train").mkdir(parents=True)
    records, boxes, usage = [], [], Counter()
    counts = defaultdict(Counter)
    splits = defaultdict(list)
    cat = [{"id": 1, "name": "Litter", "supercategory": "Litter"}]

    def save(iid, variant, pic, items, params):
        name = f"{iid - 1499:06d}_{variant}"
        path = Path("images/train") / f"{name}.jpg"
        h, w = pic.shape[:2]
        if variant == "orig":
            shutil.copyfile(DEV / images[iid]["file_name"], out / path)
        elif not cv2.imwrite(str(out / path), pic, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(path)
        rid = len(records) + 1
        records.append(
            {
                "id": rid,
                "file_name": str(path),
                "width": w,
                "height": h,
                "parent_id": iid,
                "fold": fold(iid),
                "variant": variant,
                "transform": params,
            }
        )
        stats = counts[variant]
        stats["images"] += 1
        splits["train_" + fold(iid)].append(f"./{path}")
        if variant == "orig":
            splits["val_" + fold(iid)].append(f"./{path}")
        lines = []
        for a, box, pasted in items:
            area = box[2] * box[3]
            boxes.append(
                {
                    "id": len(boxes) + 1,
                    "image_id": rid,
                    "category_id": 1,
                    "bbox": box,
                    "area": area,
                    "iscrowd": 0,
                    "source_id": a["id"],
                    "pasted": pasted,
                }
            )
            lines.append(yolo(box, w, h))
            stats["boxes"] += 1
            stats[bucket_of(area * (640 / max(h, w)) ** 2)] += 1
            stats["pasted"] += int(pasted)
        (out / "labels/train" / f"{name}.txt").write_text("".join(lines))

    for iid, photo in sorted(photos.items()):
        rng = random.Random(SEED + iid)
        crop = ground[f"{iid - 1499:06d}"]
        x, y, w, h = crop
        patch = photo[y : y + h, x : x + w]
        orig = [(a, a["bbox"], False) for a in labels[iid]]
        save(iid, "orig", photo, orig, {})
        save(iid, "neg", patch, [], {"crop": crop})
        for j in (1, 2):
            framed, rows, params = transformed(photo, labels[iid], masks, j == 1, rng)
            save(iid, f"view{j}", framed, rows, params)
        donors = [
            a for other in sorted(labels) if other != iid and fold(other) == fold(iid) for a in labels[other]
        ]
        for n in (1, 2):
            full, rows = add_objects(photo, crop, orig, donors, cuts, usage, n, rng)
            save(iid, f"mix{n}", full, rows, {"zone": crop})
            inserted, rows = add_objects(patch, [0, 0, w, h], [], donors, cuts, usage, n, rng)
            save(iid, f"paste{n}", inserted, rows, {"crop": crop})

    # A fold sees only the untouched originals of the other fold for validation.
    for key, paths in splits.items():
        (out / f"{key}.txt").write_text("\n".join(paths) + "\n")
    for train, val in (("A", "B"), ("B", "A")):
        cfg = {"train": f"train_{train}.txt", "val": f"val_{val}.txt", "names": {0: "Litter"}}
        (out / f"train_{train}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    info = {"description": "CampusTACO v0.3 development only. Single-class boxes.", "seed": SEED}
    data = {"info": info, "images": records, "annotations": boxes, "categories": cat}
    (out / "annotations.json").write_text(json.dumps(data, indent=2) + "\n")
    template = Path(__file__).with_name("campustaco_preview.html").read_text(encoding="utf-8")
    (out / "preview.html").write_text(template.replace("__CAMPUS_DATA__", json.dumps(data)), encoding="utf-8")
    stats = {
        "seed": SEED,
        "source_images": len(images),
        "source_instances": len(masks),
        "source_annotations_sha256": hashlib.sha256((DEV / "annotations.json").read_bytes()).hexdigest(),
        "ground_sha256": hashlib.sha256(GROUND.read_bytes()).hexdigest(),
        "variants": counts,
        "total": sum(counts.values(), Counter()),
        "donor_uses": usage,
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    out = ap.parse_args().out.resolve()
    if out.exists():
        ap.error(f"{out} exists. Specify a new directory with --out.")
    cv2.setNumThreads(1)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "dataset"
        stats = prepare(folder)
        folder.rename(out)
    print(out, dict(stats["total"]))


if __name__ == "__main__":
    main()
