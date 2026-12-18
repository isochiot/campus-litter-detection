"""Validate local TACO archives and render the single shared high-detail source."""

import argparse
import json
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps
from project_paths import ANNOTATIONS, ROOT

DATA = ROOT / "data"
CACHE = DATA / "upright1280"


def extract(archive, valid):
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            rel = name.removeprefix("TACO/")
            if rel in valid:
                dest = DATA / rel
                dest.parent.mkdir(exist_ok=True, parents=True)
                if not dest.exists():
                    dest.write_bytes(z.read(name))


def render(im):
    dest = CACHE / im["file_name"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with Image.open(DATA / im["file_name"]) as src:
        orientation = src.getexif().get(274, 1)
        pic = ImageOps.exif_transpose(src)
        if pic.size != (im["width"], im["height"]):
            raise ValueError(f"Check orientation: {im['file_name']}")
        if not dest.exists():
            pic.thumbnail((1280, 1280), Image.Resampling.LANCZOS, reducing_gap=None)
            pic.convert("RGB").save(dest, quality=95, subsampling=0)
    return orientation


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    images = json.loads(ANNOTATIONS.read_text())["images"]
    names = {im["file_name"] for im in images}
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda p: extract(p, names), sorted(ROOT.glob("TACO_??_of_06.zip"))))
        print("Original JPEG orientation codes", Counter(pool.map(render, images)), flush=True)
    split = ROOT / "configs/splits/full.json"
    for n in (1, 10):
        ds = DATA / f"e5_{n}"
        if not (ds / "data.yaml").exists():
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/taco2yolo.py"),
                    "--source",
                    CACHE.name,
                    "--map",
                    f"map_{n}",
                    "--reuse-split",
                    str(split),
                    "--out",
                    str(ds),
                ],
                check=True,
            )
        if json.loads((ds / "split.json").read_text())["split_of"] != json.loads(split.read_text())["split_of"]:
            raise ValueError("Incomplete dataset or partition drift")


if __name__ == "__main__":
    main()
