"""Build E14 mixed-domain and E15 six-class datasets using only the frozen E5 partitions."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from project_paths import RESULTS, ROOT

DATA = ROOT / "data"
REPORT = RESULTS / "extended/joint_data.json"
PARTS = ("train", "val", "test")
CAMPUS_OFFSET = 10_000  # HAIDA's IDs overlap TACO's even when filenames differ.
BROAD = {
    "Bottle": ["Bottle"],
    "Can or cup": ["Can", "Cup"],
    "Container accessory": ["Bottle cap", "Lid", "Pop tab", "Straw"],
    "Plastic bag or wrapper": ["Plastic bag + wrapper"],
    "Cigarette": ["Cigarette"],
    "Other": ["Other"],
}


def load_partition(root, dataset, part):
    split = "campus" if dataset == "campus" else "full"
    frozen = json.loads((ROOT / f"configs/splits/{split}.json").read_text())
    gt = json.loads((root / dataset / f"gt_coco_{part}.json").read_text())
    expected = {int(k) for k, v in frozen["split_of"].items() if v == part}
    images = gt["images"]
    if len(images) != len(expected) or {i["id"] for i in images} != expected:
        raise ValueError(f"{dataset}/{part} differs from the frozen partition")
    if any(a["image_id"] not in expected for a in gt["annotations"]):
        raise ValueError(f"Unexpected annotation in {dataset}/{part}")
    if dataset == "campus" and any(frozen["groups"][i["group"]] != part for i in images):
        raise ValueError("Unexpected HAIDA sequence")
    return gt


def collapse(ten):
    """Preserve image order, annotation IDs, geometry and all other fields."""
    index = {name: idx for idx, members in enumerate(BROAD.values(), 1) for name in members}
    if {c["name"] for c in ten["categories"]} != set(index):
        raise ValueError("The source taxonomy differs from the ten-class map")
    mapping = {c["id"]: index[c["name"]] for c in ten["categories"]}
    categories = [{"id": i, "name": name, "supercategory": name} for i, name in enumerate(BROAD, 1)]
    annotations = [dict(a, category_id=mapping[a["category_id"]]) for a in ten["annotations"]]
    return dict(ten, categories=categories, annotations=annotations)


def plans(root=DATA):
    joint = {p: load_partition(root, "e5_1", p) for p in PARTS}
    broad = {p: collapse(load_partition(root, "e5_10", p)) for p in PARTS}
    for p in PARTS:
        if joint[p]["images"] != broad[p]["images"] or joint[p]["annotations"] != [
            dict(a, category_id=1) for a in broad[p]["annotations"]
        ]:
            raise ValueError(f"Inconsistent TACO geometry in {p}")

    # No HAIDA validation or test annotation file is needed for this merge.
    campus = load_partition(root, "campus", "train")
    train = joint["train"]
    if [c["name"] for c in train["categories"]] != ["Litter"] or len(campus["categories"]) != 1:
        raise ValueError("Expected single-class source datasets")
    for im in campus["images"]:
        train["images"].append(dict(im, id=CAMPUS_OFFSET + im["id"], file_name="haida/" + im["file_name"]))
    for a in campus["annotations"]:
        train["annotations"].append(
            dict(a, id=len(train["annotations"]) + 1, image_id=CAMPUS_OFFSET + a["image_id"], category_id=1)
        )
    return {"ext_joint": joint, "e5_broad": broad}


def summary(datasets):
    report = {"broad_classes": BROAD, "campus_train_id_offset": CAMPUS_OFFSET}
    for name, parts in datasets.items():
        report[name] = {}
        for p, gt in parts.items():
            images, boxes = gt["images"], gt["annotations"]
            by_class = Counter(a["category_id"] for a in boxes)
            campus_ids = {i["id"] for i in images if i["file_name"].startswith("haida/")}
            report[name][p] = {
                "images": len(images),
                "instances": len(boxes),
                "campus_images": len(campus_ids),
                "campus_instances": sum(a["image_id"] in campus_ids for a in boxes),
                "instances_by_class": {c["name"]: by_class[c["id"]] for c in gt["categories"]},
            }
    return report


def materialize(name, parts, dest, root=DATA):
    """Link only the original images. Always create independent label files."""
    classes = [c["name"] for c in parts["train"]["categories"]]
    split_of = {}
    for p, gt in parts.items():
        (dest / "images" / p).mkdir(parents=True)
        (dest / "labels" / p).mkdir(parents=True)
        (dest / f"gt_coco_{p}.json").write_text(json.dumps(gt))
        by_image = defaultdict(list)
        for a in gt["annotations"]:
            by_image[a["image_id"]].append(a)
        for im in gt["images"]:
            iid = str(im["id"])
            if iid in split_of:
                raise ValueError(f"Duplicate image ID {iid}")
            split_of[iid] = p
            rel = Path(im["file_name"])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Invalid relative image path {rel}")
            if rel.parts[0] == "haida":
                source, original = "campus", rel.relative_to("haida")
            else:
                source, original = ("e5_1" if name == "ext_joint" else "e5_10"), rel
            src = root / source / "images" / p / original
            dst = dest / "images" / p / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                dst.hardlink_to(src)
            except FileExistsError:
                raise
            except OSError:
                shutil.copyfile(src, dst)

            # Copy the original normalized coordinates verbatim after a COCO geometry check.
            rows = (root / source / "labels" / p / original.with_suffix(".txt")).read_text().splitlines()
            labels = []
            for row, a in zip(rows, by_image[im["id"]], strict=True):
                _, *coords = row.split()
                x, y, w, h = a["bbox"]
                W, H = im["width"], im["height"]
                expected = [(x + w / 2) / W, (y + h / 2) / H, w / W, h / H]
                if not all(abs(float(v) - e) <= 5.01e-7 for v, e in zip(coords, expected, strict=True)):
                    raise ValueError(f"Inconsistent COCO and YOLO geometry for {rel}")
                labels.append(" ".join([str(a["category_id"] - 1), *coords]) + "\n")
            out = dest / "labels" / p / rel.with_suffix(".txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(labels))
    # Ultralytics uses the YAML parent when path is omitted.
    cfg = {**{p: f"images/{p}" for p in PARTS}, "nc": len(classes), "names": dict(enumerate(classes))}
    (dest / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dest / "split.json").write_text(json.dumps({"classes": classes, "split_of": split_of}, indent=2) + "\n")


def main():
    datasets = plans()
    for name in datasets:
        if (DATA / name).exists():
            raise FileExistsError(f"Please preserve or move the existing data/{name} before rebuilding")
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        for name, parts in datasets.items():
            materialize(name, parts, Path(temp) / name)
        for name in datasets:
            (Path(temp) / name).rename(DATA / name)
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(json.dumps(summary(datasets), indent=2) + "\n")
    print(REPORT.read_text())


if __name__ == "__main__":
    main()
