"""Export separate local CampusTACO development and test sets without changing the originals."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from evaluation import bucket_of
from project_paths import ROOT, RUNS

SOURCE = ROOT / "CampusTACO"
PLAN = ROOT / "configs/splits/campustaco_v03.json"


def load_split():
    config = json.loads(PLAN.read_text())
    raw = (SOURCE / "annotations.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["annotations_sha256"]:
        raise ValueError("CampusTACO annotations changed. Review the new labels and preserve the test IDs.")
    data = json.loads(raw)
    parts = config["split_of"]
    if {str(im["id"]) for im in data["images"]} != set(parts):
        raise ValueError("CampusTACO image IDs differ from the frozen split.")
    for im in data["images"]:
        path = Path(im["file_name"])
        if path.parent.name not in config["batches"] or len(path.parts) != 2:
            raise ValueError(f"Unexpected CampusTACO path: {path}")
        if parts[str(im["id"])] != config["batches"][path.parent.name]:
            raise ValueError(f"Image split disagrees with its batch: {path}")
    return data, parts


def export(data, parts, split, out):
    dest = out / split
    images = [im for im in data["images"] if parts[str(im["id"])] == split]
    ids = {im["id"] for im in images}
    boxes = [a for a in data["annotations"] if a["image_id"] in ids]
    scenes = [s for s in data["scene_annotations"] if s["image_id"] in ids]
    grouped = defaultdict(list)
    (dest / "masks").mkdir(parents=True)
    for ann in boxes:
        grouped[ann["image_id"]].append(ann)
        mask = Path("masks") / f"{ann['id']:06d}.png"
        shutil.copyfile(SOURCE / mask, dest / mask)

    sizes = Counter()
    for im in images:
        rel = Path(im["file_name"])
        image = dest / "images" / rel
        label = dest / "labels" / rel.with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / rel, image)
        w, h = im["width"], im["height"]
        rows = []
        for a in grouped[im["id"]]:
            x, y, bw, bh = a["bbox"]
            sizes[bucket_of(bw * bh * (640 / max(w, h)) ** 2)] += 1
            norm = ((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h)
            rows.append("0 " + " ".join(f"{n:.9f}" for n in norm) + "\n")
        label.write_text("".join(rows), encoding="utf-8")

    subset = dict(data, images=images, annotations=boxes, scene_annotations=scenes)
    subset["images"] = [dict(im, file_name="images/" + im["file_name"]) for im in images]
    subset["info"] = dict(data["info"], description=f"CampusTACO v0.3 {split}. AI-assisted draft labels.")
    (dest / "annotations.json").write_text(json.dumps(subset, indent=2) + "\n", encoding="utf-8")
    role = "独立测试集。请勿用于训练、早停、模型选择或阈值调整。" if split == "test" else "开发集。可用于试验和调试。"
    summary = {
        "images": len(images),
        "instances": len(boxes),
        "small": sizes["small"],
        "medium": sizes["medium"],
        "large": sizes["large"],
        "empty": len(ids - set(grouped)),
    }
    (dest / "README.md").write_text(
        f"# CampusTACO v0.3 · {split}\n\n{role}\n\n"
        f"共 {len(images)} 张照片、{len(boxes)} 个目标，其中 {sizes['small']} 个小目标。"
        "小目标按图像长边缩至 640 后外接框面积小于 32² 像素统计。\n\n"
        "从本目录读取 annotations.json 和其中的 file_name。COCO 保留原类别、ID 与分割多边形，"
        "masks 下的 PNG 按标注 ID 命名。labels 是 YOLO 单类检测框，所有类别统一映射到 0（垃圾）。\n\n"
        "标注为部分经拍摄者确认的 AI 辅助初标。未纳入复核页的额外候选。仅供本地项目使用。\n",
        encoding="utf-8",
    )
    with ZipFile(out / f"{split}.zip", "x", compression=ZIP_STORED) as archive:
        for file in sorted(dest.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(out))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "campustaco_v03")
    out = parser.parse_args().out.resolve()
    if out.exists():
        parser.error(f"Output already exists. Use --out with an unused directory: {out}")
    data, parts = load_split()
    out.mkdir(parents=True)
    result = {name: export(data, parts, name, out) for name in ("dev", "test")}
    shutil.copyfile(PLAN, out / "split.json")
    text = json.dumps(result, indent=2)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(out, text, sep="\n")


if __name__ == "__main__":
    main()
