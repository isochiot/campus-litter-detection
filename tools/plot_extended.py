"""Plot the duration comparison on the same trainer validation split and test matcher."""

import csv
import json
import shutil

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from project_paths import RESULTS, ROOT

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
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"duration.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def paper():
    from figures_final import domain, examples
    from tables_extended import NAMES
    figures = ROOT / "docs/final/figures"
    shutil.copyfile(OUT / "duration.pdf", figures / "duration.pdf")
    if (OUT / "scores/e14_campus.json").exists():
        summary = json.loads((OLD / "metrics.json").read_text())
        summary["e14_campus"] = json.loads((OUT / "scores/e14_campus.json").read_text())
        domain(summary, extra=["e14_campus"], names=NAMES, filename="extended_campus")
    if (OUT / "scores/e9_high.json").exists() and (ROOT / "data/e5_1/images/test").exists():
        examples("e9_high", filename="extended_examples.pdf", dataset="e5_1", out=OUT)


if __name__ == "__main__":
    duration()
    paper()
