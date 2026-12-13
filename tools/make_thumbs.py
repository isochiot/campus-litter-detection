#!/usr/bin/env python3
"""Regenerate a uniform 640px thumbnail cache from the original JPEGs.

The server-provided `flickr_640_url` thumbnails only cover 1034/1500 images, and
their JPEG encoder settings are unknown. Mixing those with locally resized files
would put two different compression profiles into the same training set, so this
script rebuilds all thumbnails from the originals with one fixed setting.

Long side is resized to --size (default 640) preserving aspect ratio, matching
the 640-on-long-side convention of the server thumbnails.

Example:
    python tools/make_thumbs.py --out data/thumb640x --size 640 --quality 88
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from PIL import Image

from project_paths import ANNOTATIONS, ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default=ANNOTATIONS)
    ap.add_argument("--src", default="data", help="directory holding the original batch_N/ trees")
    ap.add_argument("--out", default="data/thumb640x")
    ap.add_argument("--size", type=int, default=640, help="target long side in pixels")
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ann_path = ROOT / args.annotations
    src_dir = ROOT / args.src
    out_dir = ROOT / args.out

    with open(ann_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    done = skipped = missing = failed = 0
    total_bytes = 0
    for i, im in enumerate(meta["images"], 1):
        rel = im["file_name"]
        src = os.path.join(src_dir, rel)
        dst = os.path.join(out_dir, rel)
        if not os.path.isfile(src):
            missing += 1
            continue
        if os.path.isfile(dst) and not args.overwrite:
            skipped += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            with Image.open(src) as pil:
                if pil.mode != "RGB":
                    pil = pil.convert("RGB")
                w, h = pil.size
                scale = args.size / max(w, h)
                if scale < 1.0:
                    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
                    pil = pil.resize(new_size, Image.LANCZOS)
                pil.save(dst, "JPEG", quality=args.quality, optimize=True, progressive=False)
            total_bytes += os.path.getsize(dst)
            done += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {rel}: {type(exc).__name__}: {exc}", flush=True)

        if i % 200 == 0:
            print(f"  {i}/{len(meta['images'])}  生成 {done}  跳过 {skipped}  缺失 {missing}", flush=True)

    print(f"完成：生成 {done}  跳过 {skipped}  缺失原图 {missing}  失败 {failed}")
    if done:
        print(f"本次写入 {total_bytes/1e6:.1f} MB，均值 {total_bytes/done/1e3:.1f} KB/张")
    print(f"输出 {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
