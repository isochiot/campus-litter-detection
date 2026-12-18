"""Train three last-EMA models on all 18 CampusTACO development images.

Run with --method all (default) or one of repeat, augmented, mild.
Use --check to verify local datasets, archived records and weights without running a model.
"""

import argparse
import csv
import gc
import json
import os
import shutil
from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import yaml
from pilot_campustaco import AUG, DEV, IDS, ROOT, SOURCE, TRAIN, examples, ground_truth, image_name, save, sha

RUN = ROOT / "runs/campustaco_final"
OUT = ROOT / "results/campustaco_final/training"
BOXES = {"repeat": 184, "augmented": 223, "mild": 215}
os.environ["YOLO_CONFIG_DIR"] = str(RUN / "settings")
os.environ["YOLO_OFFLINE"] = "true"


def rel(path):
    return str(path.relative_to(ROOT))


def index_sources(method):
    gt = ground_truth()
    parents = {a["id"]: a["image_id"] for a in gt["annotations"]}
    if method == "repeat":
        images = {i["id"]: (i, image_name(i["id"])) for i in gt["images"]}
        annotations = gt["annotations"]
    else:
        data = json.loads((AUG / "annotations.json").read_text())
        images = {i["id"]: (i, image_name(i["parent_id"]) + "_" + i["variant"]) for i in data["images"]}
        annotations = data["annotations"]
        if len(images) != 144 or any(i["file_name"] != f"images/train/{s}.jpg" for i, s in images.values()):
            raise ValueError("Unexpected augmented images")
    labels, sources = defaultdict(list), defaultdict(list)
    for a in annotations:
        im, stem = images[a["image_id"]]
        aid = a.get("source_id", a["id"])
        if parents[aid] not in IDS or a["category_id"] != 1:
            raise ValueError("Non-development object")
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        labels[stem].append([0, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H])
        sources[stem].append(aid)
    return labels, sources


def dataset(method, check=False):
    """Stage or verify just the 144 specified training pairs, including all donor IDs."""
    ds = RUN / "datasets" / method
    img, lab = ds / "images/train", ds / "labels/train"
    yml = ds / "data.yaml"
    # The dataset parser needs a val key. The trainer below creates no validation iterator.
    config = "train: images/train\nval: images/train\nnc: 1\nnames: [Litter]\n"
    if not check:
        img.mkdir(parents=True)
        lab.mkdir(parents=True)
        yml.write_text(config)
    labels, sources = index_sources(method)
    manifest, stems = [], set()
    for iid in IDS:
        for slot, (pic, txt) in enumerate(examples(iid, method)):
            base = DEV if method == "repeat" else AUG
            if any(p.is_symlink() or not p.resolve().is_relative_to(base.resolve()) for p in (pic, txt)):
                raise ValueError("Unexpected training source")
            rows = sorted([float(v) for v in row.split()] for row in txt.read_text().splitlines())
            if len(rows) != len(labels[pic.stem]) or not np.allclose(rows, sorted(labels[pic.stem]), atol=1e-7, rtol=0):
                raise ValueError(f"Label mismatch for {pic.stem}")
            stem = f"{image_name(iid)}_{slot}"
            stems.add(stem)
            row = dict(part="train", parent=iid, slot=slot, variant=pic.stem, boxes=len(rows),
                       source_ids=sources[pic.stem], image=rel(pic), label=rel(txt))
            for src, folder, key in ((pic, img, "image_sha256"), (txt, lab, "label_sha256")):
                dest = folder / (stem + src.suffix)
                if not check:
                    shutil.copyfile(src, dest)
                row[key] = sha(src)
                if dest.is_symlink() or sha(dest) != row[key]:
                    raise ValueError(dest)
            manifest.append(row)
    if (len(stems) != 144 or sum(r["boxes"] for r in manifest) != BOXES[method] or yml.read_text() != config
            or {p.name for p in img.iterdir()} != {s + ".jpg" for s in stems}
            or {p.name for p in lab.iterdir()} != {s + ".txt" for s in stems}):
        raise ValueError(f"Unexpected training inputs for {method}")
    path = OUT / f"{method}_manifest.json"
    if not check:
        save(path, manifest)
    elif json.loads(path.read_text()) != manifest:
        raise ValueError(f"Manifest mismatch for {method}")
    return yml


def train(method):
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    class TrainOnly(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                return SimpleNamespace(dataset=())
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            # Ultralytics still calls this on the final epoch with val=False.
            return {}, None

        def save_metrics(self, metrics):
            super().save_metrics({k: v for k, v in metrics.items() if k.startswith(("train/", "lr/"))})

        def save_model(self):
            if self.epoch + 1 != TRAIN["epochs"]:
                raise RuntimeError("Unexpected intermediate checkpoint")
            self.best = self.last
            return super().save_model()

        def final_eval(self):
            strip_optimizer(self.last)

    out = RUN / method
    if out.exists() or (OUT / f"{method}.json").exists():
        raise FileExistsError(method)
    data = dataset(method)
    initial_hash = sha(SOURCE)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trainer = TrainOnly(overrides=dict(**TRAIN, model=str(SOURCE), data=str(data), project=str(RUN),
                                       device="0", name=method))
    t0 = perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    seconds = perf_counter() - t0
    last = out / "weights/last.pt"
    if (trainer.epoch + 1, trainer.batch_size, trainer.ema.updates, len(trainer.train_loader.dataset),
            len(trainer.train_loader), trainer.last) != (5, 4, 180, 144, 36, last):
        raise RuntimeError("Incorrect training budget")
    args = (out / "args.yaml").read_text().replace(str(ROOT) + "/", "")
    (OUT / f"{method}.yaml").write_text(args)
    shutil.copyfile(out / "results.csv", OUT / f"{method}.csv")
    save(OUT / f"{method}.json", dict(
        method=method, train_ids=IDS, train_entries=144, boxes=BOXES[method], validation=False,
        epochs=trainer.epoch + 1, updates=trainer.ema.updates, seconds=seconds, checkpoint="last_ema",
        initial=rel(SOURCE), initial_sha256=initial_hash, weights=rel(last), sha256=sha(last),
        manifest=rel(OUT / f"{method}_manifest.json"), manifest_sha256=sha(OUT / f"{method}_manifest.json"),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        torch=str(torch.__version__), ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(),
    ))
    del trainer
    gc.collect()
    torch.cuda.empty_cache()


def check_run(method):
    data = dataset(method, check=True)
    args = yaml.safe_load((OUT / f"{method}.yaml").read_text())
    info = json.loads((OUT / f"{method}.json").read_text())
    last = RUN / method / "weights/last.pt"
    with (OUT / f"{method}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    required = dict(train_ids=IDS, epochs=5, updates=180, train_entries=144, boxes=BOXES[method],
                    initial=rel(SOURCE), initial_sha256=sha(SOURCE), weights=rel(last), sha256=sha(last),
                    manifest_sha256=sha(OUT / f"{method}_manifest.json"), validation=False)
    if (any(args[k] != v for k, v in dict(**TRAIN, model=rel(SOURCE), data=rel(data)).items())
            or any(info[k] != v for k, v in required.items()) or list(last.parent.glob("*.pt")) != [last]
            or [int(row["epoch"]) for row in rows] != [1, 2, 3, 4, 5]
            or any(k.startswith(("metrics/", "val/")) for k in rows[0])):
        raise ValueError(f"Failed audit for {method}")
    print(f"{method} verified: 18 parents, 144 entries, 5 epochs, 180 updates, {info['sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["all", *BOXES], default="all")
    parser.add_argument("--check", action="store_true", help="Check existing local artifacts without training")
    opts = parser.parse_args()
    for method in BOXES if opts.method == "all" else [opts.method]:
        if not opts.check:
            train(method)
        check_run(method)
