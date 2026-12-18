"""Mine difficult background crops from training images only, then replay a reviewed allowlist."""

import argparse
import json
import os
import shutil
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np
import yaml
from project_paths import RESULTS, ROOT, RUNS

SOURCE = ROOT / "data/e5_1"
OUTPUT = ROOT / "data/ext_neg"
WORK = RUNS / "extended/mining"
REVIEW = ROOT / "configs/splits/negatives.json"
WEIGHT = RUNS / "final/source/weights/best.pt"


def backgrounds(width, height, labels, side=480):
    side = min(side, width, height)
    for x, y in product((0, (width - side) // 2, width - side), (0, (height - side) // 2, height - side)):
        if all(
            x + side + 8 <= a or y + side + 8 <= b or x >= a + w + 8 or y >= b + h + 8
            for a, b, w, h in labels
        ):
            yield x, y, side


def candidates():
    gt = json.loads((SOURCE / "gt_coco_train.json").read_text())
    by_id = defaultdict(list)
    for a in gt["annotations"]:
        by_id[a["image_id"]].append(a["bbox"])
    rng = np.random.default_rng(42)
    for im in gt["images"]:
        options = sorted(set(backgrounds(im["width"], im["height"], by_id[im["id"]])))
        if options:
            x, y, side = options[rng.integers(len(options))]
            yield {"id": im["id"], "image": im["file_name"], "crop": [x, y, side]}


def crop(row):
    pic = cv2.imread(str(SOURCE / "images/train" / row["image"]))
    x, y, side = row["crop"]
    return pic[y : y + side, x : x + side].copy()


def mine():
    from ultralytics import YOLO

    model = YOLO(str(WEIGHT))
    rows = list(candidates())
    WORK.mkdir(exist_ok=True, parents=True)
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        preds = model.predict(
            [crop(row) for row in batch],
            imgsz=640,
            rect=False,
            device="cpu",
            conf=0.001,
            iou=0.7,
            max_det=300,
            verbose=False,
        )
        for row, pred in zip(batch, preds, strict=True):
            row["score"] = float(pred.boxes.conf.max()) if len(pred.boxes) else 0
    rows.sort(key=lambda row: -row["score"])
    (WORK / "ranked.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        "Eligible images",
        len(rows),
        "counts",
        [(s, sum(row["score"] >= s for row in rows)) for s in (0.01, 0.05, 0.10, 0.25, 0.50)],
    )
    contact(rows)


def contact(rows):
    for page in range(4):
        board = np.full((6 * 162, 8 * 144, 3), 245, dtype=np.uint8)
        for k, row in enumerate(rows[page * 48 : (page + 1) * 48]):
            x, y = k % 8 * 144, k // 8 * 162
            board[y : y + 144, x : x + 144] = cv2.resize(
                crop(row), (144, 144), interpolation=cv2.INTER_AREA
            )
            cv2.putText(
                board,
                f"{row['id']}  {row['score']:.3f}",
                (x + 3, y + 157),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (15, 20, 30),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(WORK / f"sheet{page}.jpg"), board, [cv2.IMWRITE_JPEG_QUALITY, 94])


def prepare():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    spec = json.loads(REVIEW.read_text())
    eligible = {r["id"]: r for r in candidates()}
    assert len(spec["keep"]) == len(set(spec["keep"]))
    assert set(spec["keep"]) <= eligible.keys()
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        dest = Path(tmp) / "yolo"
        for part in ("train", "val"):
            for folder in ("images", "labels"):
                shutil.copytree(
                    SOURCE / folder / part,
                    dest / folder / part,
                    copy_function=os.link,
                    ignore=shutil.ignore_patterns("*.cache"),
                )
        for key in spec["keep"]:
            p = dest / f"images/train/background_{key}.jpg"
            if not cv2.imwrite(str(p), crop(eligible[key]), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(p)
            (dest / f"labels/train/background_{key}.txt").write_text("")
        config = {
            "path": str(OUTPUT),
            "train": "images/train",
            "val": "images/val",
            "nc": 1,
            "names": {0: "Litter"},
        }
        (dest / "data.yaml").write_text(yaml.safe_dump(config))
        dest.rename(OUTPUT)
    stats = {
        "eligible": len(eligible),
        "training_images": 1095 + len(spec["keep"]),
        "reviewed_backgrounds": [eligible[i] for i in spec["keep"]],
    }
    (RESULTS / "extended/negatives.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mine", action="store_true", help="Regenerate scored contact sheets for review.")
    if ap.parse_args().mine:
        mine()
    else:
        prepare()
