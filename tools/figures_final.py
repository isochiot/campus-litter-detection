"""Regenerate the manuscript's vector plots and all numerical table bodies."""

import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from final_metrics import Review, ground_truth, load_case
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from project_paths import RESULTS, ROOT

OUT = RESULTS / "final"
PAPER = ROOT / "docs/final"
NAVY, TEAL, RUST, VIOLET, GREY = "#193854", "#00847d", "#ba4e1e", "#6752a0", "#5a6775"
NAMES = {
    "source": "Source",
    "control": "Control",
    "up": "Control at 1280",
    "down": "High at 640",
    "p2": "P2",
    "high": "High",
    "tta": "High + TTA",
    "retention": "Adapt on TACO",
    "ten": "Ten classes",
    "transfer": "Source",
    "transfer_tile": "Source + tiles",
    "adapt": "Adapt",
    "adapt_tile": "Adapt + tiles",
    "transfer_high": "High",
    "adapt_high": "Adapt high",
    "bottles": "Bottle filter",
}
MAIN = ["source", "control", "p2", "up", "down", "high", "tta"]
CAMPUS = ["transfer", "transfer_tile", "adapt", "adapt_tile", "transfer_high", "adapt_high", "bottles"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a3b0b9",
        "axes.linewidth": 0.6,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "axes.titleweight": "bold",
        "axes.titlesize": 8.5,
        "lines.linewidth": 1.5,
    }
)


def canvas(left, right, height=2.05):
    fig, panels = plt.subplots(1, 2, figsize=(5.5, height), layout="constrained")
    for ax, title in zip(panels, [left, right]):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e9", lw=0.5)
        ax.set_title(title, loc="left", pad=5)
    return fig, panels


def export(fig, stem):
    fig.savefig(
        PAPER / "figures" / f"{stem}.pdf", pad_inches=0.01, bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


def distribution():
    fig, (ax, bx) = canvas("A   Box size on the test sets", "B   Small boxes by split", 1.93)
    x = np.arange(3)
    for j, (ds, label, color) in enumerate([("e5_1", "TACO", NAVY), ("campus", "HAIDA", RUST)]):
        fractions = []
        for split in ("train", "val", "test"):
            gt, _ = ground_truth(ds, split)
            sides = np.sort(np.sqrt([a["area"] for a in gt["annotations"]]))
            fractions.append(np.mean(sides < 32))
        ax.step(sides, np.arange(1, len(sides) + 1) / len(sides), where="post", color=color, label=label)
        bars = bx.bar(x + (j - 0.5) * 0.37, fractions, 0.34, color=color)
        bx.bar_label(bars, labels=[f"{p:.0%}" for p in fractions], fontsize=7, padding=2)
    ax.axvline(32, color=GREY, linestyle=":", lw=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32, 128, 512], labels=[2, 8, 32, 128, 512])
    ax.set(xlabel="Square root of box area (px)", ylabel="Cumulative share", xlim=(1, 512))
    ax.legend(loc="upper left", handlelength=1.3, borderpad=0.15)
    bx.set_xticks(x, ["Train", "Validation", "Test"])
    for a in (ax, bx):
        a.set(ylim=(0, 1.04), yticks=np.arange(5) / 4)
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    export(fig, "scale")


def training():
    fig, (a, b) = canvas("A   TACO continuations", "B   Campus fine-tuning")
    for ax, keys, ticks in [
        (a, ["control", "p2", "high"], [1, 2, 4, 6, 8]),
        (b, ["adapt", "adapt_high"], [1, 5, 10, 15, 20]),
    ]:
        for i, key in enumerate(keys):
            with (OUT / "training" / f"{key}.csv").open() as f:
                rows = list(csv.DictReader(f))
            vals = [float(r["metrics/mAP50-95(B)"]) for r in rows]
            xx = np.arange(1, len(vals) + 1)
            color = [NAVY, TEAL, RUST][i if ax == a else i * 2]
            ax.plot(xx, vals, color=color, label=NAMES[key], ls=["-", "--", "-"][i])
            k = int(np.argmax(vals))
            ax.scatter(xx[k], vals[k], s=15, color=color, zorder=5, clip_on=False)
        ax.set(xlabel="Epoch in this stage", xticks=ticks)
        ax.margins(y=0.2)
        ax.legend(fontsize=6.8, handlelength=1.3, loc="best", borderpad=0.2, handletextpad=0.35)
    b.set_ylim(.13,.61)
    a.set_ylabel("Trainer validation AP")
    export(fig, "learning")


def tradeoff(summary, primary):
    fig, (a, b) = canvas("A   TACO review cost", "B   Score reliability on TACO", 2.13)
    for k, c, ls in [("control", NAVY, "-"), ("p2", TEAL, "--"), ("high", RUST, "-"), ("tta", VIOLET, ":")]:
        p = summary[k]["curve"]
        a.plot([r["fp_image"] for r in p], [r["small"] for r in p], color=c, ls=ls, label=NAMES[k])
        a.scatter(p[9]["fp_image"], p[9]["small"], s=13, color=c, zorder=5)
    a.axhline(0.30, ls=":", lw=0.8, color=GREY)
    a.set(
        xlim=(0, 3.5),
        ylim=(0, 0.58),
        xticks=[0, 1, 2, 3],
        xlabel="False positives per image",
        ylabel="Small-object recall",
    )
    a.legend(handlelength=1.3, fontsize=6.6, loc="lower right", borderpad=0.1)
    b.plot([0, 1], [0, 1], color=GREY, lw=0.9, ls="--")
    for k, lab, color, marker in [("raw", "Raw", NAVY, "o"), ("rescaled", "Rescaled", RUST, "s")]:
        bins = summary[primary]["calibration"][k]["bins"]
        b.plot(
            [r["conf"] for r in bins],
            [r["precision"] for r in bins],
            label=lab,
            color=color,
            marker=marker,
            ms=2.8,
            lw=1.25,
        )
    b.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean score", ylabel="Observed precision")
    b.legend(loc="upper left", borderpad=0.1)
    export(fig, "tradeoff")


def domain(summary, *, extra=(), names=NAMES, filename="campus"):
    fig, (a, b) = canvas("A   AP50 by test sequence", "B   Alerts on 34 empty frames", 2.08)
    keys = CAMPUS[:6] + list(extra)
    y = np.arange(len(keys))
    for group, label, marker, c in [("20191104.mp4", "Pavers", "o", TEAL), ("data7_DJI", "Coast", "s", RUST)]:
        a.scatter(
            [summary[k]["groups"][group]["metrics"]["AP50"] for k in keys],
            y,
            label=label,
            marker=marker,
            color=c,
            s=17,
            zorder=4,
        )
    a.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel="AP50")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, handlelength=1, columnspacing=0.8)
    totals = [summary[k]["fixed"]["empty_triggered"] for k in keys]
    bars = b.barh(y, totals, color=NAVY, height=0.52)
    b.bar_label(bars, padding=3, fontsize=7)
    b.set(xlim=(0, 37), xticks=[0, 10, 20, 30], xlabel="Frames with at least one alert")
    for ax in (a, b):
        ax.set_yticks(y, [names[k] for k in keys] if ax is a else [])
        ax.set_ylim(len(keys) - 0.45, -1.15 if not extra else -1.45)
        ax.tick_params(axis="y", labelsize=7.0)
    export(fig, filename)


def examples(case, *, filename="examples.pdf", **load_options):
    """Three TACO scenes selected for scale and background, prior to final model scoring."""
    gt, dets = load_case(case, "test", **load_options)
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
    fig.savefig(PAPER / "figures" / filename, dpi=250, bbox_inches="tight", pad_inches=.01,
                metadata={"CreationDate": None})
    plt.close(fig)


def fmt(num):
    if num is None:
        return "--"
    if isinstance(num, int):
        return str(num)
    return f"{num:.3f}".removeprefix("0")


def write_table(filename, rows):
    path = PAPER / "tables" / f"{filename}.tex"
    lines = [" & ".join(x if isinstance(x, str) else fmt(x) for x in row) + r" \\" for row in rows]
    path.write_text("\n".join(lines) + "\n")


def tables(m, app):
    rows = []
    for key in MAIN:
        metrics, point = m[key]["metrics"], m[key]["fixed"]
        rows.append(
            [
                NAMES[key],
                m[key]["validation"]["metrics"]["AP50"],
                metrics["AP50"],
                metrics["AP"],
                metrics["APs"],
                point["small"],
                point["precision"],
                point["recall"],
                f"{point['fp_image']:.2f}",
                f"{m[key]['latency']['p50_ms']:.1f}",
            ]
        )
    write_table("taco", rows)
    rows = []
    for k in CAMPUS:
        metrics, p, tm = m[k]["metrics"], m[k]["fixed"], m[k]["latency"]
        rows.append(
            [
                NAMES[k],
                metrics["AP50"],
                metrics["AP"],
                p["small"],
                p["precision"],
                p["recall"],
                f"{p['fp_image']:.2f}",
                p["empty_fp"],
                f"{tm['p50_ms']:.1f}",
                f"{tm['p95_ms']:.1f}",
            ]
        )
    write_table("campus", rows)
    rows = []
    for k in dict.fromkeys(["control", app["selection"], "adapt", "adapt_tile", "adapt_high"]):
        for policy in ("global", "size"):
            p = m[k]["policies"][policy]
            rows.append(
                [
                    NAMES[k] if policy == "global" else "",
                    policy.title(),
                    *p["threshold"],
                    p["small"],
                    p["precision"],
                    p["recall"],
                    p["f1"],
                    f"{p['fp_image']:.2f}",
                ]
            )
    write_table("thresholds", rows)
    cls = m["ten"]["metrics"]["classes"]
    write_table(
        "classes",
        [
            [
                name.replace("Plastic bag + wrapper", "Bag / wrapper"),
                d["train"],
                d["test"],
                d["small"],
                d["AP50"],
                d["AP"],
                d["named"],
                d["pooled"],
                d["single"],
            ]
            for name, d in sorted(cls.items(), key=lambda item: -item[1]["test"])
        ],
    )
    rows = []
    for k in dict.fromkeys(["control", app["selection"], "transfer", "adapt", "adapt_tile", "adapt_high"]):
        cal = m[k]["calibration"]
        rows.append(
            [
                NAMES[k],
                cal["raw"]["n"],
                cal["raw"]["ece"],
                cal["rescaled"]["ece"],
                cal["raw"]["brier"],
                cal["rescaled"]["brier"],
            ]
        )
    write_table("calibration", rows)


if __name__ == "__main__":
    for sub in ("figures", "tables"):
        (PAPER / sub).mkdir(parents=True, exist_ok=True)
    metrics = json.loads((OUT / "metrics.json").read_text())
    config = json.loads((OUT / "app.json").read_text())
    distribution()
    training()
    tradeoff(metrics, config["selection"])
    domain(metrics)
    examples(config["selection"])
    tables(metrics, config)
