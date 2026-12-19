"""Plot the duration comparison on the same trainer validation split and test matcher."""

import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from final_metrics import Review, load_case
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from project_paths import RESULTS, ROOT

FIGURES = ROOT / "docs/final/figures"
OUT = RESULTS / "extended"
OLD = RESULTS / "final"
COLORS = ["#953e18", "#147b77", "#1b3962", "#6955a0"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titlecolor": "#1b3962",
        "xtick.color": "#4b6072",
        "ytick.color": "#4b6072",
    }
)


def training(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.asarray([float(r[k]) for r in rows]) for k in rows[0]}


def duration():
    source = json.loads((OLD / "metrics.json").read_text())["source"]
    series = [("11n · 24", training(OLD / "training/source.csv"), source)]
    for key, label in [("e7_n100", "11n · 100"), ("e8_s100", "11s · 100")]:
        path = OUT / "scores" / f"{key}.json"
        if path.is_file():
            series.append((label, training(OUT / "training" / f"{key}.csv"), json.loads(path.read_text())))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 2.88), layout="constrained")
    for a, title in zip([ax, bx], ["A   Validation AP50–95", "B   Test recall for small objects"]):
        a.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
        a.tick_params(length=0)
        a.grid(True, color="#e4eaef", lw=0.6)
        a.set_axisbelow(True)
    bx.axhline(0.30, color="#465566", lw=0.8, ls="--")
    for (name, d, result), color in zip(series, COLORS):
        y = d["metrics/mAP50-95(B)"]
        x = d["epoch"]
        i = int(np.argmax(y))
        ax.plot(x, y, color=color, lw=1.1, label=name)
        ax.scatter(x[i], y[i], facecolor=color, edgecolor="white", lw=0.7, s=34, zorder=5)
        curve = result["curve"]
        bx.plot([p["fp_image"] for p in curve], [p["small"] for p in curve], color=color, lw=1.2)
        fixed = result["fixed"]
        bx.scatter(
            fixed["fp_image"], fixed["small"], facecolor=color, edgecolor="white", lw=0.7, s=35, zorder=6
        )
    ax.set(xlim=(0, 103), ylim=(0, None), xticks=[1, 20, 40, 60, 80, 100], xlabel="Training epoch")
    ax.legend(loc="lower right", frameon=False, fontsize=8, title="Model · epochs", title_fontsize=8)
    bx.set(xlim=(0, 3), ylim=(0, 0.55), xlabel="False positives per image")
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.text(
        0.97, 0.965, "Dots mark score 0.25", va="top", ha="right", color="#465566", transform=bx.transAxes
    )
    fig.savefig(FIGURES / "duration.pdf", dpi=200, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(OUT / "duration.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def examples():
    """Three TACO scenes selected for scale and background, prior to final model scoring."""
    gt, dets = load_case("e9_high", "test", dataset="e5_1", out=OUT)
    hits = {aid for _, _, _, aid in Review(gt, dets).match(.25, .25) if aid is not None}
    images = {im["id"]: im for im in gt["images"]}
    chosen = (227, 264, 625)
    widths = [images[i]["width"] / images[i]["height"] for i in chosen]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.98), gridspec_kw={"width_ratios": widths})
    fig.subplots_adjust(left=.002, right=.998, bottom=0, top=.91, wspace=.05)
    for i, ax in zip(chosen, axes, strict=True):
        im = images[i]
        photo = plt.imread(ROOT / "data/e5_1/images/test" / im["file_name"])
        ax.imshow(photo, extent=(0, im["width"], im["height"], 0))
        targets = [a for a in gt["annotations"] if a["image_id"] == i]
        count = 0
        for a in targets:
            x, y, w, h = a["bbox"]
            found = a["id"] in hits
            count += found
            for lw, col in [(1.7, "#132d38"), (.9, "#33ffde" if found else "#ffb12d")]:
                ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=lw, color=col))
        ax.set_title(f"ID {i}    {count}/{len(targets)} found", fontsize=7.5, loc="left", pad=3)
        ax.set_axis_off()
    fig.savefig(FIGURES / "extended_examples.pdf", dpi=250, bbox_inches="tight", pad_inches=.01,
                metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    duration()
    if (OUT / "scores/e9_high.json").exists() and (ROOT / "data/e5_1/images/test").exists():
        examples()
