"""Download and prepare a sequence-held-out NTOU campus/coast bottle subset of HAIDA.

Run after tools/prepare_final.py for the cross-dataset duplicate audit. Requires
bsdtar (libarchive) because HAIDA.zip contains PPMd-compressed members.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import requests
import yaml
from project_paths import ANNOTATIONS, RESULTS, ROOT

ARCHIVE = ROOT / "data/HAIDA.zip"
OUT = ROOT / "data/campus"
SPLIT = ROOT / "configs/splits/campus.json"
AUDIT = RESULTS / "final/campus_data.json"
SOURCE = "https://github.com/LiaoSteve/HAIDA-Trash-Dataset-High-Resolution-Aerial-image"
PAPER = "https://doi.org/10.3390/aerospace10010084"
URL = (
    "https://drive.usercontent.google.com/download?"
    "id=12ieYe9479Yee9eYADrGal6CYKxg2lwG_&export=download&confirm=t"
)
SHA256 = "64ed1b86fe0b5833e1c7b2385e623fc8eb4fb24f7fb6f9aea05acf46243fda6b"

# Split before campus adaptation. Keep even the two separate Sept. 25 clips
# together. Original movie names come from the VOC <filename> metadata.
SCHEDULE = {
    "20190919_trash.mp4": "train",
    "0925_001.mp4": "train",
    "0925_002.mp4": "train",
    "20191010.mp4": "val",
    "20191104.mp4": "test",
    "data7_DJI": "test",
}


def get_archive(path):
    digest = hashlib.sha256()
    temp = path.with_suffix(".zip.part")
    if path.is_file():
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
    else:
        with requests.get(URL, timeout=(15, 90), stream=True) as response:
            response.raise_for_status()
            with temp.open("wb") as dst:
                for chunk in response.iter_content(1 << 20):
                    digest.update(chunk)
                    dst.write(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Archive checksum mismatch. Expected the original HAIDA.zip, not HAIDA2.")
    if not path.is_file():
        temp.replace(path)


def unpack(path, root):
    if not shutil.which("bsdtar"):
        raise RuntimeError("Install bsdtar (libarchive-tools) to read HAIDA's PPMd compression.")
    patterns = [
        f"{d}/{prefix}_*.{ext}"
        for d, ext in (("Annotations", "xml"), ("JPEGImages", "jpg"))
        for prefix in ("data1", "data7_DJI")
    ]
    subprocess.run(["bsdtar", "-xf", str(path), "-C", str(root), *patterns], check=True)


def read_frame(xml):
    tree = ElementTree.parse(xml)
    width = int(tree.findtext("size/width"))
    height = int(tree.findtext("size/height"))
    prefix, frame = xml.stem.rsplit("_", 1)
    group = tree.findtext("filename").rsplit("_", 1)[0] if prefix == "data1" else prefix
    iid = {"data1": 1000, "data7_DJI": 7000}[prefix] + int(frame)
    boxes = []
    for obj in tree.findall("object"):
        if obj.findtext("name") != "bottle" or obj.findtext("difficult") != "0":
            raise ValueError(f"Unexpected target in {xml.name}")
        # Pascal VOC is 1-based with inclusive maxima. COCO starts at zero.
        x1, y1, x2, y2 = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not (1 <= x1 <= x2 <= width and 1 <= y1 <= y2 <= height):
            raise ValueError(f"Invalid box in {xml.name}")
        boxes.append([x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1])
    if len(boxes) != len(set(map(tuple, boxes))):
        raise ValueError(f"Duplicate annotation in {xml.name}")
    image = {"id": iid, "width": width, "height": height, "file_name": xml.stem + ".jpg", "group": group}
    return SCHEDULE[group], image, boxes


def fingerprint(path):
    raw = path.read_bytes()
    # One consistent fingerprint across resolutions. Exclude the DC term.
    pixels = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(pixels, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    freq = cv2.dct(small)[:8, :8].ravel()[1:]
    bits = int.from_bytes(np.packbits(freq > np.median(freq)).tobytes(), "big")
    return hashlib.sha256(raw).hexdigest(), bits, pixels.shape


def compare(a, b):
    same = sum(sha1 == sha2 for sha1, _, _ in a for sha2, _, _ in b)
    distances = Counter((x ^ y).bit_count() for _, x, _ in a for _, y, _ in b)
    if same:
        raise ValueError("Identical images detected across partitions.")
    return {
        "pairs": len(a) * len(b),
        "exact_pairs": same,
        "min_phash_distance": min(distances),
        "pairs_within_six_bits": sum(n for d, n in distances.items() if d <= 6),
    }


def generate(root, output):
    by_split = {
        p: {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "litter", "supercategory": "litter"}],
        }
        for p in ("train", "val", "test")
    }
    for p in by_split:
        for folder in ("images", "labels"):
            (output / folder / p).mkdir(parents=True)
    records = [read_frame(f) for f in sorted((root / "Annotations").glob("*.xml"))]
    split_of = {}
    counts = {}
    fingerprints = {p: [] for p in by_split}
    for part, image, boxes in sorted(records, key=lambda rec: rec[1]["id"]):
        iid, width, height = image["id"], image["width"], image["height"]
        if str(iid) in split_of:
            raise ValueError(f"Duplicate image id {iid}")
        split_of[str(iid)] = part
        gt = by_split[part]
        gt["images"].append(image)
        src = root / "JPEGImages" / image["file_name"]
        fp = fingerprint(src)
        if fp[2] != (height, width):
            raise ValueError(f"Annotation and image size disagree in {src.name}")
        fingerprints[part].append(fp)
        shutil.copyfile(src, output / "images" / part / src.name)
        labels = []
        for x, y, w, h in boxes:
            gt["annotations"].append(
                {
                    "id": len(gt["annotations"]) + 1,
                    "image_id": iid,
                    "category_id": 1,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            values = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
            labels.append("0 " + " ".join(f"{v:.8f}" for v in values) + "\n")
        (output / "labels" / part / (src.stem + ".txt")).write_text("".join(labels))
    if len(split_of) != 234 or sum(len(gt["annotations"]) for gt in by_split.values()) != 1052:
        raise ValueError("Incomplete subset.")
    for part, gt in by_split.items():
        (output / f"gt_coco_{part}.json").write_text(json.dumps(gt))
        images = gt["images"]
        gt_ids = {a["image_id"] for a in gt["annotations"]}
        scale = {i["id"]: 640 / max(i["width"], i["height"]) for i in images}
        counts[part] = {
            "images": len(images),
            "instances": len(gt["annotations"]),
            "empty": len(images) - len(gt_ids),
            "small_at_640": sum(a["area"] * scale[a["image_id"]] ** 2 < 1024 for a in gt["annotations"]),
            "videos": dict(Counter(i["group"] for i in images)),
        }
    manifest = {
        "source": "HAIDA",
        "sha256": SHA256,
        "classes": ["litter"],
        "groups": SCHEDULE,
        "split_of": split_of,
    }
    if SPLIT.exists() and json.loads(SPLIT.read_text()) != manifest:
        raise ValueError("Generated partition differs from the frozen split.")
    (output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    cfg = {"path": str(OUT), **{p: f"images/{p}" for p in by_split}, "nc": 1, "names": {0: "litter"}}
    (output / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    taco = [ROOT / "data/upright1280" / im["file_name"] for im in json.loads(ANNOTATIONS.read_text())["images"]]
    with ThreadPoolExecutor(4) as pool:
        taco_hashes = list(pool.map(fingerprint, taco))
    audit = {
        a + "_" + b: compare(fingerprints[a], fingerprints[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }
    audit["campus_taco"] = compare([f for part in fingerprints.values() for f in part], taco_hashes)
    return {
        "source": SOURCE,
        "archive": URL,
        "sha256": SHA256,
        "reference": PAPER,
        "subset": "data1 and data7_DJI. NTOU campus and coastal UAV scenes inferred from Figure 2a-b.",
        "labels": "Only annotated bottles mapped to litter. Empty means no annotated bottles.",
        "geometry": "Original JPEGs, 1-based inclusive VOC converted to zero-based xywh.",
        "split": "Whole videos, same date kept together. data7_DJI treated as one sequence.",
        "caveat": "Frames are correlated. Camera pose, physical items and locations may recur between dates.",
        "license": "The repository lists MIT. No separate image license was identified in the Drive archive.",
        "fingerprint": "JPEG SHA-256 and 63 DCT bits on 32x32 grayscale images, median threshold without DC.",
        "counts": counts,
        "audit": audit,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    args = ap.parse_args()
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists. Preserve or move the existing dataset first.")
    get_archive(args.archive)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        root = Path(tmp)
        unpack(args.archive, root)
        report = generate(root, root / "yolo")
        (root / "yolo").rename(OUT)
    if not SPLIT.exists():
        shutil.copyfile(OUT / "split.json", SPLIT)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
