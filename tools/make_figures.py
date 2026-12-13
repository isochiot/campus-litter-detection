#!/usr/bin/env python3
"""Generate the figures used in the midterm report."""

from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from project_paths import ANNOTATIONS, RESULTS, ROOT, RUNS

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def save_figure(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def fig_class_dist(meta, out):
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    cnt = Counter(cats[a["category_id"]] for a in meta["annotations"])
    items = cnt.most_common(22)
    names = [n for n, _ in items][::-1]
    vals = [v for _, v in items][::-1]

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    bars = ax.barh(names, vals, color="#4C7A9C", height=0.72)
    for b, v in zip(bars, vals):
        ax.text(v + 6, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=7.5)
    ax.set_xlabel("Number of annotated instances")
    ax.set_xlim(0, max(vals) * 1.14)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("TACO class distribution (top 22 of 60)", fontsize=10, pad=8)
    ax.text(0.98, 0.03, f"60 classes total, 13 with $\\leq$ 5 instances",
            transform=ax.transAxes, ha="right", fontsize=7.5, color="#666666")
    fig.tight_layout()
    save_figure(fig, out, "fig_class_dist")


def fig_size_dist(meta, out):
    imgs = {i["id"]: i for i in meta["images"]}
    long_side = []
    for a in meta["annotations"]:
        im = imgs[a["image_id"]]
        short = min(im["width"], im["height"])
        long_side.append(max(a["bbox"][2], a["bbox"][3]) / short * 640)

    bins = [0, 8, 16, 24, 32, 48, 64, 96, 128, 192, 1000]
    labels = ["<8", "8-16", "16-24", "24-32", "32-48", "48-64", "64-96", "96-128", "128-192", ">=192"]
    hist, _ = np.histogram(long_side, bins=bins)
    colors = ["#C4623A"] * 4 + ["#4C7A9C"] * 6

    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    ax.bar(range(len(hist)), hist, color=colors, width=0.78)
    for i, v in enumerate(hist):
        ax.text(i, v + 6, str(v), ha="center", fontsize=7)
    ax.set_xticks(range(len(hist)))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_xlabel("Bounding-box long side (px), shorter image side resized to 640", fontsize=8)
    ax.set_ylabel("Instances")
    ax.set_ylim(0, max(hist) * 1.15)
    small = sum(hist[:4])
    ax.set_title(f"Object scale distribution  ({small/len(long_side)*100:.1f}% below 32 px)",
                 fontsize=10, pad=8)
    fig.tight_layout()
    save_figure(fig, out, "fig_size_dist")


def fig_from_results(p, out):
    if not p.is_file():
        print(f"{p} 不存在，跳过对比图")
        return
    with open(p, encoding="utf-8") as f:
        res = json.load(f)["results"]
    ordered = [t for t in ("T0", "T1", "T2a", "T2b") if t in res]
    names = {"T0": "T0 COCO zero-shot", "T1": "T1 YOLO-World",
             "T2a": "T2a subset 30 ep", "T2b": "T2b full data 100 ep"}
    colors = {"T0": "#9A9A94", "T1": "#D9A441", "T2a": "#7FA8C0", "T2b": "#2E7D6B"}
    buckets = ["small", "medium", "large"]
    width = 0.2

    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    x = np.arange(len(buckets))
    off = (len(ordered) - 1) / 2
    for i, t in enumerate(ordered):
        vals = [res[t]["0.25"][b] for b in buckets]
        bars = ax.bar(x + (i - off) * width, vals, width, label=names.get(t, t),
                      color=colors.get(t, "#555555"))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["small (<32$^2$)", "medium (32$^2$-96$^2$)", "large (>96$^2$)"], fontsize=8)
    ax.set_ylabel("Recall @ IoU 0.5, conf $\\geq$ 0.25")
    ax.set_ylim(0, 0.95)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    ax.set_title("Recall by object-size bucket", fontsize=10, pad=8)
    fig.tight_layout()
    save_figure(fig, out, "fig_recall_bucket")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=RESULTS / "baselines.json")
    parser.add_argument("--out", default=RUNS / "figures")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    fig_class_dist(meta, out)
    fig_size_dist(meta, out)
    fig_from_results(ROOT / args.results, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
