#!/usr/bin/env python3
"""Parallel, resumable downloader for TACO images, with a live progress bar.

Features
--------
  * concurrent downloads, per-file retry with exponential backoff
  * fully resumable -- re-run the same command, finished files are skipped
  * writes to .part and renames on success, so an interrupted transfer is
    never mistaken for a complete file
  * live progress bar: count, percent, bytes on disk, speed, ETA, failures
  * Ctrl+C stops cleanly and prints a summary; nothing is corrupted

Usage
-----
    # original-resolution JPEGs, ~4.6 GB
    python tools/download_parallel.py --size orig --workers 48

    # Earlier subset of 1,034 thumbnails. Missing URLs are skipped by default.
    python tools/download_parallel.py --size 640 --workers 48

    # smoke test on the first 20 images
    python tools/download_parallel.py --limit 20

    # what would be fetched, without touching the network
    python tools/download_parallel.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from project_paths import ANNOTATIONS, ROOT

BAR_FULL = "\u2588"
BAR_EMPTY = "\u2591"


class Progress:
    """Thread-safe counter + single-line renderer."""

    def __init__(self, total: int, label: str, quiet: bool = False, ascii_bar: bool = False):
        self.total = total
        self.label = label
        self.quiet = quiet
        self.full = "#" if ascii_bar else BAR_FULL
        self.empty = "-" if ascii_bar else BAR_EMPTY
        self.lock = threading.Lock()
        self.done = 0
        self.ok = 0
        self.skipped = 0
        self.failed = 0
        self.bytes_new = 0
        self.bytes_disk = 0
        self.last_error = ""
        self.started = time.time()
        self._last_render = 0.0

    def update(self, status: str, nbytes: int, size_on_disk: int = 0, error: str = "") -> None:
        with self.lock:
            self.done += 1
            if status == "skip":
                self.skipped += 1
                self.bytes_disk += size_on_disk
            elif status == "ok":
                self.ok += 1
                self.bytes_new += nbytes
                self.bytes_disk += nbytes
            else:
                self.failed += 1
                self.last_error = error or self.last_error
            now = time.time()
            if self.quiet:
                return
            if now - self._last_render >= 0.2 or self.done == self.total:
                self._last_render = now
                self._render(now)

    def _render(self, now: float) -> None:
        frac = self.done / self.total if self.total else 1.0
        elapsed = max(now - self.started, 1e-6)
        speed = self.bytes_new / elapsed / 1e6
        if 0 < self.done < self.total:
            eta = elapsed * (self.total - self.done) / self.done
            eta_txt = f"ETA {fmt_dur(eta)}"
        else:
            eta_txt = f"用时 {fmt_dur(elapsed)}"

        width = max(shutil.get_terminal_size((100, 20)).columns, 60)
        bar_w = max(min(width - 74, 34), 12)
        filled = int(bar_w * frac)
        bar = self.full * filled + self.empty * (bar_w - filled)

        line = (
            f"{bar} {self.done}/{self.total} {frac*100:5.1f}%  "
            f"{self.bytes_disk/1e9:5.2f}GB  {speed:5.2f}MB/s  {eta_txt}"
        )
        if self.skipped:
            line += f"  跳过{self.skipped}"
        if self.failed:
            line += f"  失败{self.failed}"
        try:
            sys.stdout.write("\r\x1b[2K" + line)
            sys.stdout.flush()
        except UnicodeEncodeError:
            pass

    def finish(self) -> None:
        if not self.quiet:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()


def fmt_dur(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def pick_url(image: dict, size: str, fallback_orig: bool = False) -> str | None:
    if size == "640":
        thumb = image.get("flickr_640_url")
        if thumb:
            return thumb
        # 466/1500 images have no thumbnail; default is to skip them rather than
        # silently pull the multi-megabyte original into the thumbnail cache.
        return image.get("flickr_url") if fallback_orig else None
    return image.get("flickr_url")


def dest_path(data_dir: str, file_name: str, size: str) -> str:
    # Keep the batch_N/ layout for originals so the annotations stay valid;
    # park thumbnails in a parallel tree so both caches can coexist.
    if size == "640":
        return os.path.join(data_dir, "thumb640", file_name)
    return os.path.join(data_dir, file_name)


def download_one(session, url: str, path: str, retries: int, timeout: float):
    """Returns (status, bytes_written, size_on_disk, error)."""
    if os.path.isfile(path):
        try:
            return "skip", 0, os.path.getsize(path), ""
        except OSError:
            pass

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    delay = 1.0
    err = ""

    for attempt in range(1, retries + 1):
        try:
            with session.get(url, timeout=timeout, stream=True) as r:
                if r.status_code != 200:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                written = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
            if written == 0:
                raise IOError("empty body")
            os.replace(tmp, path)
            return "ok", written, written, ""
        except Exception as exc:  # noqa: BLE001 - retried below
            err = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 20.0)

    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    return "fail", 0, 0, err


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Parallel resumable TACO image downloader",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--annotations", default=ANNOTATIONS, help="path to annotations.json")
    ap.add_argument("--size", choices=("orig", "640"), default="orig", help="original JPEGs or 640px thumbnails")
    ap.add_argument(
        "--fallback-orig",
        action="store_true",
        help="with --size 640, download the original for images that have no thumbnail URL "
        "(off by default: those would waste bandwidth, resize them locally instead)",
    )
    ap.add_argument("--workers", type=int, default=48, help="concurrent connections (48 measured optimal)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--ascii", action="store_true", help="ASCII progress bar instead of block characters")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ann_path = ROOT / args.annotations
    with ann_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    images = meta["images"]
    if args.limit:
        images = images[: args.limit]

    data_dir = str(ann_path.parent)
    tasks = []
    missing_url = 0
    for im in images:
        url = pick_url(im, args.size, args.fallback_orig)
        if not url:
            missing_url += 1
            continue
        tasks.append((url, dest_path(data_dir, im["file_name"], args.size)))

    print(f"TACO 下载   size={args.size}   workers={args.workers}   图片 {len(tasks)} 张   目标 {data_dir}")
    if missing_url:
        if args.size == "640" and not args.fallback_orig:
            print(f"            {missing_url} 张无缩略图 URL，已跳过（原图下完后可在本地缩放补齐）")
        else:
            print(f"            {missing_url} 张无可用 URL，已跳过")
    if args.dry_run:
        for url, path in tasks[:10]:
            print(f"  {url}\n    -> {path}")
        return 0
    if not tasks:
        return 0

    local = threading.local()

    def worker(item):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        url, path = item
        return download_one(local.s, url, path, args.retries, args.timeout)

    progress = Progress(len(tasks), args.size, quiet=args.quiet, ascii_bar=args.ascii)
    failures: list[tuple[str, str]] = []
    pool = ThreadPoolExecutor(max_workers=args.workers)

    try:
        futures = {pool.submit(worker, t): t for t in tasks}
        for fut in as_completed(futures):
            url, _ = futures[fut]
            status, nbytes, on_disk, error = fut.result()
            progress.update(status, nbytes, on_disk, error)
            if status == "fail":
                failures.append((url, error))
    except KeyboardInterrupt:
        progress.finish()
        print("\n已中断。已完成的文件保留，重跑同一命令即可续传。")
        pool.shutdown(wait=False, cancel_futures=True)
        return 130

    pool.shutdown(wait=True)
    progress.finish()

    elapsed = time.time() - progress.started
    print(
        f"完成  新增 {progress.ok}  跳过 {progress.skipped}  失败 {progress.failed}  "
        f"本次下载 {progress.bytes_new/1e9:.2f} GB  用时 {fmt_dur(elapsed)}  "
        f"均速 {progress.bytes_new/elapsed/1e6:.2f} MB/s"
    )
    if failures:
        print("失败清单（重跑同一命令会只重试这些）：")
        for url, err in failures[:15]:
            print(f"  {err[:80]}  {url}")
        if len(failures) > 15:
            print(f"  ... 另 {len(failures)-15} 条")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
