#!/usr/bin/env python3
"""Convert TACO's COCO annotations into a YOLO detection dataset.

Outputs (under --out):
    images/{train,val,test}/*.jpg
    labels/{train,val,test}/*.txt
    data.yaml
    split.json          image_id -> split, class mapping and source
    gt_coco_{split}.json  COCO ground truth for evaluation

Example:
    python tools/taco2yolo.py --source upright1280 --map map_1 --out data/e5_1 --reuse-split configs/splits/full.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict

from PIL import Image

from project_paths import ANNOTATIONS, MAPS, ROOT


def load_class_map(path: os.PathLike) -> dict[str, str]:
    """Reads a taco_config map csv (taco_name,new_name). No header row."""
    mapping: dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            mapping[parts[0]] = parts[1]
    return mapping


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default=ANNOTATIONS)
    ap.add_argument("--source", default="upright1280",
                    help="subdirectory under data/ holding the images: upright1280 | orig")
    ap.add_argument("--map", default="map_1", help="map_1 | map_10 | path to a csv")
    ap.add_argument("--out", default="data/e5_1")
    ap.add_argument("--reuse-split", default="configs/splits/full.json", help="frozen capture-group split")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        ap.error(f"输出目录非空，请用 --out 指定新目录，已有文件会保留：{out_dir}")

    ann_path = ROOT / args.annotations
    with open(ann_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    map_arg = ROOT / args.map if args.map.lower().endswith(".csv") else MAPS / f"{args.map}.csv"
    name_map = load_class_map(map_arg)

    cat_name = {c["id"]: c["name"] for c in meta["categories"]}
    # Preserve the order the map file lists new classes in.
    ordered: list[str] = []
    for taco_name in name_map.values():
        if taco_name not in ordered:
            ordered.append(taco_name)
    cls_index = {n: i for i, n in enumerate(ordered)}

    data_dir = os.path.dirname(ann_path)
    # "orig" means the batch_N/ trees live directly under data/
    src_dir = data_dir if args.source == "orig" else os.path.join(data_dir, args.source)
    if not os.path.isdir(src_dir):
        print(f"源目录不存在: {src_dir}")
        return 2

    images_by_id = {im["id"]: im for im in meta["images"]}
    anns_by_img: dict[int, list] = defaultdict(list)
    dropped = defaultdict(int)
    for a in meta["annotations"]:
        taco_name = cat_name.get(a["category_id"])
        new_name = name_map.get(taco_name)
        if new_name is None:
            dropped[taco_name] += 1
            continue
        anns_by_img[a["image_id"]].append((a, new_name))

    # Only keep images whose pixels are actually on disk.
    usable = []
    missing = 0
    for im in meta["images"]:
        p = os.path.join(src_dir, im["file_name"])
        if os.path.isfile(p):
            usable.append(im)
        else:
            missing += 1

    if not usable:
        ap.error(f"源目录下未找到标注对应的图片：{src_dir}")

    # Group by capture session to keep near-duplicates together.
    groups: dict[tuple, list] = defaultdict(list)
    for im in usable:
        batch = im["file_name"].split("/")[0]
        stem = os.path.splitext(os.path.basename(im["file_name"]))[0]
        digits = "".join(ch for ch in stem if ch.isdigit()) or "0"
        groups[(batch, int(digits) // 10)].append(im["id"])

    frozen = json.loads((ROOT / args.reuse_split).read_text())
    split_of = {}
    for ids in groups.values():
        parts = {frozen["split_of"][str(i)] for i in ids}
        if len(parts) != 1 or not parts <= {"train", "val", "test"}:
            ap.error(f"Invalid or overlapping capture group: {ids}")
        part = parts.pop()
        split_of.update((i, part) for i in ids)

    for part in ("train", "val", "test"):
        os.makedirs(os.path.join(out_dir, "images", part), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", part), exist_ok=True)

    stats = defaultdict(lambda: {"images": 0, "instances": 0})
    coco_gt = {part: {"info": {}, "licenses": [], "images": [], "annotations": [], "categories": []}
               for part in ("train", "val", "test")}
    for part in coco_gt:
        coco_gt[part]["categories"] = [{"id": i + 1, "name": n, "supercategory": n} for i, n in enumerate(ordered)]
    cat_id_of = {n: i + 1 for i, n in enumerate(ordered)}
    ann_counter = 0
    skipped_no_label = 0

    for img_id, part in split_of.items():
        im = images_by_id[img_id]
        src = os.path.join(src_dir, im["file_name"])
        # Keep the batch_N/ prefix: every batch restarts numbering at 000000, so
        # flattening the basename would silently overwrite files across batches.
        rel = im["file_name"]
        dst_img = os.path.join(out_dir, "images", part, rel)
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        # Hard-link when possible: the original-image dataset would otherwise
        # duplicate 4.7 GB and take minutes to copy.
        try:
            os.link(src, dst_img)
        except OSError:
            shutil.copy2(src, dst_img)

        with Image.open(src) as pil:
            w, h = pil.size
        sx, sy = w / im["width"], h / im["height"]

        items = anns_by_img.get(img_id, [])
        if not items:
            skipped_no_label += 1

        lines = []
        for a, new_name in items:
            x, y, bw, bh = a["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            x, y, bw, bh = x * sx, y * sy, bw * sx, bh * sy
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            nw, nh = bw / w, bh / h
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            nw, nh = min(max(nw, 1e-6), 1.0), min(max(nh, 1e-6), 1.0)
            lines.append(f"{cls_index[new_name]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            coco_gt[part]["annotations"].append({
                "id": len(coco_gt[part]["annotations"]) + 1,
                "image_id": img_id,
                "category_id": cat_id_of[new_name],
                "bbox": [x, y, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
                "segmentation": [],
            })
            ann_counter += 1

        label_path = os.path.join(out_dir, "labels", part, os.path.splitext(rel)[0] + ".txt")
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        stats[part]["images"] += 1
        stats[part]["instances"] += len(items)
        # image_id must stay a stable int for COCOeval to line up.
        coco_gt[part]["images"].append({
            "id": img_id, "file_name": rel,
            "width": w, "height": h,
        })

    for part in coco_gt:
        with open(os.path.join(out_dir, f"gt_coco_{part}.json"), "w", encoding="utf-8") as f:
            json.dump(coco_gt[part], f)

    with open(os.path.join(out_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"split_of": {str(k): v for k, v in split_of.items()},
                   "source": args.source, "map": os.path.basename(map_arg),
                   "classes": ordered, "seed": frozen.get("seed", 0), "group_size": 10}, f, indent=1)

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {out_dir.as_posix()}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(ordered)}\nnames:\n")
        for i, n in enumerate(ordered):
            f.write(f"  {i}: {n}\n")

    print(f"source={args.source}  map={os.path.basename(map_arg)}  classes={len(ordered)}:{ordered}")
    print(f"可用图片 {len(usable)}  缺失 {missing}  采集组 {len(groups)}  实例 {ann_counter}")
    print(f"丢弃（映射表无此类别） {sum(dropped.values())} 个实例；无标注图 {skipped_no_label} 张")
    for part in ("train", "val", "test"):
        s = stats[part]
        print(f"  {part:<6} {s['images']:>4} 张  {s['instances']:>4} 实例")
    print(f"输出 {out_dir}")
    print(f"data.yaml -> {yaml_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
