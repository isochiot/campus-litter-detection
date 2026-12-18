"""Extract and score fixed, real background regions without modifying the source images."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from campustaco_exclusions import exclusions
from eval_campustaco_final import SPEC, csv_bytes, encode, protocol, save_once, sha
from predict_final import predict_one
from prepare_campustaco import SOURCE, load_split
from project_paths import RESULTS, ROOT, RUNS

RUN = RUNS / "campustaco_background"
OUT = RESULTS / "campustaco_background"
MANIFEST = OUT / "regions.json"
LOCK = OUT / "regions.sha256"
GROUND = ROOT / "configs/splits/campustaco_ground.json"
EXTRACTOR = ROOT / ".local/clean/extract_campus_roi"
TEMPLATE = ROOT / "tools/campustaco_background.html"
THRESHOLDS = (0.25, 0.475)
os.environ.setdefault("YOLO_OFFLINE", "true")


def gap(roi, box):
    """Largest axis separation in original pixels. Nonpositive means contact or overlap."""
    x, y, w, h = roi
    a, b, c, d = box
    return max(a - x - w, x - a - c, b - y - h, y - b - d)


def windows(width, height, boxes):
    """Prefer the bottom centre. Try horizontal offsets first, then move up."""
    s = min(width, height)
    w, h = round(0.5 * s), round(0.375 * s)
    margin = math.ceil(0.05 * s)
    cx = (width - w) // 2
    xs = {0, width - w} | set(range(cx, width - w + 1, margin)) | set(range(cx, -1, -margin))
    for y in [*range(height - h - round(s / 16), 0, -margin), 0]:
        for x in sorted(xs, key=lambda value: (abs(value - cx), value)):
            roi = [x, y, w, h]
            if all(gap(roi, b["bbox"]) >= margin for b in boxes):
                yield roi


def regions():
    data, parts = load_split()
    boxes = exclusions()
    dev = json.loads(GROUND.read_text())
    for im in sorted(data["images"], key=lambda i: i["id"]):
        iid, file = im["id"], Path(im["file_name"])
        group = "eval" if parts[str(iid)] == "test" else "dev"
        w, h = im["width"], im["height"]
        if group == "eval":
            roi = next(windows(w, h, boxes[iid]))
            # Visual screening before any crop predictions. Avoid a foreground bag (01),
            # a triangular piece at the wall (05), and pale specks in the grass (07) and on paving (15).
            if iid in (1500, 1514):
                roi[0] = w - roi[2]
            elif iid == 1506:
                roi[0] = 420
            elif iid == 1504:
                roi[0] = 0
        else:
            roi = dev[file.stem]
        x, y, dx, dy = roi
        clearance = min(gap(roi, b["bbox"]) for b in boxes[iid])
        if not (0 <= x < x + dx <= w and 0 <= y < y + dy <= h and clearance >= math.ceil(0.05 * min(w, h))):
            raise ValueError(f"Unsafe ROI {file} at {roi}, gap {clearance}")
        yield {
            "id": iid,
            "name": file.stem,
            "batch": file.parent.name,
            "split": group,
            "src": f"images/{group}/{file.stem}.png",
            "roi": roi,
            "size": [w, h],
            "source": str(file),
            "source_sha256": sha(SOURCE / file),
            "clearance": clearance,
            "excluded": boxes[iid],
        }


def extract(info, folder, extractor=EXTRACTOR):
    """Use a native lossless extractor and verify every decoded channel against the dataset reader."""
    import cv2

    path = folder / info["src"]
    path.parent.mkdir(exist_ok=True, parents=True)
    source = SOURCE / info["source"]
    if not path.exists():
        subprocess.run([str(extractor), str(source), str(path), *map(str, info["roi"])], check=True)
    img = cv2.imread(str(source))
    x, y, w, h = info["roi"]
    patch = cv2.imread(str(path))
    if list(img.shape[1::-1]) != info["size"] or not np.array_equal(img[y : y + h, x : x + w], patch):
        raise ValueError(f"Pixel mismatch: {path}")
    return sha(path)


def prepare(extractor):
    OUT.mkdir(exist_ok=True, parents=True)
    plan, weights = protocol(False)
    items = list(regions())
    expected = {"dev": plan["train_ids"], "eval": plan["test_ids"]}
    for split, ids in expected.items():
        if [item["id"] for item in items if item["split"] == split] != ids:
            raise ValueError(f"Unexpected parent IDs for {split}")
        labels = RUN / "labels" / split
        labels.mkdir(exist_ok=True, parents=True)
        for item in items:
            if item["split"] == split:
                item["sha256"] = extract(item, RUN, extractor)
                save_once(labels / (item["name"] + ".txt"), b"")
    protocol_record = {
        "description": "Post hoc negative controls from CampusTACO v0.3. One screened region per parent. "
        "Only the held-out parent regions are evaluated. These are not additional independent scenes.",
        "selection": "Half by three-eighths of the short side for evaluation. Prefer lower centre, inset one sixteenth. "
        "Avoid all default and review-only boxes by 5% of short side. Visual shifts on 01,05,07,15. "
        "Development regions reuse the separate ground windows from augmentation.",
        "original_protocol_sha256": sha(SPEC),
        "annotations_sha256": sha(SOURCE / "annotations.json"),
        "review_sha256": sha(SOURCE / "review.html"),
        "ground_windows_sha256": sha(GROUND),
        "weights": weights,
        "scores": THRESHOLDS,
        "mode": "tta",
        "size": 1280,
        "half": False,
        "items": items,
    }
    save_once(MANIFEST, encode(protocol_record))
    save_once(LOCK, f"{sha(MANIFEST)}  {MANIFEST.relative_to(ROOT)}\n".encode())
    print(f"Verified {len(items)} windows and their pixels. Locked {sha(MANIFEST)}")


def frozen():
    if LOCK.read_text().split()[0] != sha(MANIFEST):
        raise ValueError("Crop manifest differs from the frozen selection")
    record = json.loads(MANIFEST.read_text())
    plan, weights = protocol(False)
    if (
        record["original_protocol_sha256"] != sha(SPEC)
        or {k: tuple(v) for k, v in record["weights"].items()} != weights
        or tuple(record["scores"]) != THRESHOLDS
        or record["mode"] != "tta"
        or record["size"] != 1280
        or record["half"]
    ):
        raise ValueError("Inference settings or weights changed")
    for group, key in [("eval", "test_ids"), ("dev", "train_ids")]:
        if [r["id"] for r in record["items"] if r["split"] == group] != plan[key]:
            raise ValueError("Unexpected crop partition")
    return record


def predict(record):
    import cv2
    import torch
    from ultralytics import YOLO

    folder = OUT / "predictions"
    folder.mkdir(exist_ok=True)
    items = [r for r in record["items"] if r["split"] == "eval"]
    for case, (weight, digest) in record["weights"].items():
        archive = folder / (case + ".npz")
        meta = folder / (case + ".json")
        if archive.exists() or meta.exists():
            load_detections(record, case)
            continue
        if sha(ROOT / weight) != digest:
            raise ValueError(weight)
        model = YOLO(str(ROOT / weight))
        rows = []
        for r in items:
            path = RUN / r["src"]
            if sha(path) != r["sha256"]:
                raise ValueError(path)
            img = cv2.imread(str(path))
            boxes, n = predict_one(model, img, record["size"], False, "0", augment=True, half=False)
            if model.predictor.model.fp16 or len(model.names) != 1 or n != 3:
                raise ValueError("Expected single-class FP32 TTA")
            rows.append(np.column_stack((np.full(len(boxes), r["id"], np.float32), boxes)))
        with archive.open("xb") as f:
            np.savez_compressed(f, ids=[r["id"] for r in items], boxes=np.concatenate(rows))
        save_once(
            meta,
            encode(
                {
                    "method": case,
                    "weights": weight,
                    "sha256": digest,
                    "regions_sha256": sha(MANIFEST),
                    "predictions_sha256": sha(archive),
                    "device": torch.cuda.get_device_name(),
                }
            ),
        )
        print("Archived", case, len(items), flush=True)
        del model
        torch.cuda.empty_cache()


def load_detections(record, case):
    folder = OUT / "predictions"
    archive = folder / (case + ".npz")
    meta = json.loads((folder / (case + ".json")).read_text())
    if (
        meta["method"] != case
        or [meta["weights"], meta["sha256"]] != record["weights"][case]
        or meta["regions_sha256"] != sha(MANIFEST)
        or meta["predictions_sha256"] != sha(archive)
    ):
        raise ValueError(case)
    with np.load(archive) as f:
        ids, detections = f["ids"].tolist(), f["boxes"]
    dims = {r["id"]: r["roi"][2:] for r in record["items"] if r["split"] == "eval"}
    if ids != list(dims) or detections.ndim != 2 or detections.shape[1] != 7 or not np.isfinite(detections).all():
        raise ValueError(case)
    by_id = {i: [] for i in ids}
    for i, x, y, x2, y2, s, c in detections.tolist():
        w, h = dims[i]
        if not (c == 0 and 0 <= s <= 1 and 0 <= x <= x2 <= w and 0 <= y <= y2 <= h):
            raise ValueError(f"Invalid prediction {case} {i}")
        if x2 > x and y2 > y and s >= min(THRESHOLDS):
            by_id[i].append([x, y, x2, y2, s])
    return by_id


def report(record, check):
    all_boxes = {case: load_detections(record, case) for case in record["weights"]}
    rows, summary = [], []
    for case, boxes in all_boxes.items():
        for t in THRESHOLDS:
            counts = []
            for r in record["items"]:
                if r["split"] != "eval":
                    continue
                fp = sum(b[4] >= t for b in boxes[r["id"]])
                row = {
                    "method": case,
                    "threshold": t,
                    "batch": r["batch"],
                    "parent": r["id"],
                    "file": r["name"],
                    "fp": fp,
                }
                rows.append(row)
                counts.append(row)
            for batch in ("pooled", "campus_01", "campus_02"):
                values = [r["fp"] for r in counts if batch in ("pooled", r["batch"])]
                alerted = sum(n > 0 for n in values)
                summary.append(
                    {
                        "method": case,
                        "threshold": t,
                        "batch": batch,
                        "crops": len(values),
                        "fp": sum(values),
                        "fp_per_crop": sum(values) / len(values),
                        "alerted": alerted,
                        "alert_rate": alerted / len(values),
                    }
                )
    save_once(OUT / "comparison.csv", csv_bytes(summary), check)
    save_once(OUT / "per_crop.csv", csv_bytes(rows), check)
    print(f"Verified {len(rows)} crop counts and {len(summary)} aggregate rows")
    return all_boxes


def package(record, boxes):
    items = []
    for r in record["items"]:
        if sha(RUN / r["src"]) != r["sha256"]:
            raise ValueError(r["src"])
        row = {k: r[k] for k in ["id", "name", "batch", "split", "src", "roi"]}
        row["predictions"] = {case: b[r["id"]] for case, b in boxes.items()} if r["split"] == "eval" else None
        items.append(row)
    template = TEMPLATE.read_text()
    if template.count("__BACKGROUND_DATA__") != 1:
        raise ValueError("Template placeholder missing")
    (RUN / "index.html").write_text(template.replace("__BACKGROUND_DATA__", json.dumps({"items": items})))
    (RUN / "README.txt").write_text(
        "CampusTACO v0.3 校园背景裁片\n解压后直接打开 index.html。图片为无损 PNG，未烧录预测框。\n"
        "images/eval 为前两批 16 张评估图各取一个背景区域，仅用于补充误报评估。\n"
        "images/dev 为第 3 批开发集的 18 个背景区域，已用于构造训练数据，不参与测试。\n"
        "labels 下为空白 YOLO 标签。regions.json 记录来源、坐标与哈希。roi 采用原图 x、y、宽、高。\n"
        "目检未见明显垃圾。裁片与来源照片共享场景，不能作为新增独立清洁照片。仅供项目内部使用。\n"
    )
    dest = RUN / "CampusTACO-background.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_STORED) as z:
        for name in ("index.html", "README.txt"):
            z.write(RUN / name, name)
        for name in ("regions.json", "comparison.csv", "per_crop.csv"):
            z.write(OUT / name, name)
        for r in record["items"]:
            z.write(RUN / r["src"], r["src"])
            label = Path("labels") / r["split"] / (r["name"] + ".txt")
            if (RUN / label).read_bytes():
                raise ValueError(label)
            z.write(RUN / label, str(label))
    with ZipFile(dest.with_suffix(".tmp")) as z:
        if z.testzip() is not None or len(z.namelist()) != 73:
            raise ValueError("Invalid crop dataset archive")
    dest.with_suffix(".tmp").replace(dest)
    print(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "infer", "check", "package"])
    ap.add_argument("--extractor", type=Path, default=EXTRACTOR)
    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args.extractor)
    else:
        rec = frozen()
        if args.action == "infer":
            predict(rec)
        boxes = report(rec, check=args.action != "infer")
        if args.action == "package":
            package(rec, boxes)
