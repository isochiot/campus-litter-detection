"""Rebuild the local adaptation tables, the paired plot and the error breakdown from saved detections."""

import csv
import json
from collections import Counter

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eval_campustaco_final import GT, OUT, PRED, SPEC, csv_bytes, protocol
from evaluation import iou_xywh
from project_paths import RESULTS, ROOT

PAPER = ROOT / "docs/final"
LABELS = {"e9": "E9", "repeat": "Repeat", "augmented": "Full", "mild": "Reduced"}
MODES = {"single": "Single", "tta": "TTA", "slice": "Sliced"}


def decimal(x):
    return f"{float(x):.3f}".removeprefix("0")


def table(name, rows):
    lines = [" & ".join(map(str, row)) + r" \\" if isinstance(row, list) else row for row in rows]
    (PAPER / f"tables/ext_{name}.tex").write_text("\n".join(lines) + "\n")


def tables(plan, stats):
    with (RESULTS / "campustaco_pilot/comparison.csv").open() as f:
        pilot = {(r["method"], float(r["cutoff"])): r for r in csv.DictReader(f) if r["held_out"] == "pooled"}
    dev, test = [], []
    index = {(r["method"], r["mode"], r["cutoff"]): r for r in stats if r["batch"] == "pooled"}
    for method in plan["methods"]:
        low, high = (pilot[method, t] for t in plan["evaluation"]["scores"])
        dev.append(
            [
                LABELS[method],
                decimal(low["AP50"]),
                low["tp"],
                low["small_tp"],
                low["fp"],
                decimal(low["f1"]),
                high["tp"],
                high["fp"],
            ]
        )
        if test:
            test.append(r"\addlinespace[3pt]")
        for mode in plan["modes"]:
            low, high = (index[method, mode, t] for t in plan["evaluation"]["scores"])
            name = LABELS[method]
            label = MODES[mode]
            if mode == "tta" and method in ("e9", "repeat"):
                label = r"\textbf{TTA}"
            test.append(
                [
                    name,
                    label,
                    decimal(low["AP50"]),
                    decimal(low["AP"]),
                    low["tp"],
                    low["small_tp"],
                    low["fp"],
                    decimal(low["f1"]),
                    high["tp"],
                    high["small_tp"],
                    high["fp"],
                    f"{low['median_ms']:.1f}",
                ]
            )
    table("local_dev", dev)
    table("local", test)


def error_types(stats):
    """Decompose unmatched boxes by their largest IoU to any default annotation in the photo."""
    gt = json.loads(GT.read_text())
    out = []
    for r in stats:
        if r["batch"] != "pooled":
            continue
        counts = Counter()
        with np.load(PRED / f"{r['method']}_{r['mode']}.npz") as f:
            rows = f["boxes"].tolist()
        for im in gt["images"]:
            annotations = [a for a in gt["annotations"] if a["image_id"] == im["id"]]
            taken = set()
            for iid, x, y, x2, y2, score, _ in sorted(rows, key=lambda row: -row[5]):
                if iid != im["id"] or score < r["cutoff"]:
                    continue
                overlaps = [(iou_xywh([x, y, x2 - x, y2 - y], a["bbox"]), a["id"]) for a in annotations]
                best, aid = max(((iou, a) for iou, a in overlaps if a not in taken), default=(0, None))
                if best >= 0.5:
                    taken.add(aid)
                else:
                    iou = max(overlaps)[0]
                    counts["distant" if iou < 0.1 else "partial" if iou < 0.5 else "duplicate"] += 1
        if sum(counts.values()) != r["fp"]:
            raise ValueError("Error totals do not match the official scoring file")
        out.append(
            {
                **{k: r[k] for k in ("method", "mode", "cutoff", "fp")},
                **{k: counts[k] for k in ("distant", "partial", "duplicate")},
            }
        )
    (OUT / "fp_overlap.csv").write_bytes(csv_bytes(out))


def figure():
    with (OUT / "per_image.csv").open() as stream:
        photos = {
            (int(r["image_id"]), r["method"]): r
            for r in csv.DictReader(stream)
            if r["mode"] == "tta" and float(r["cutoff"]) == 0.25
        }
    with (OUT / "fp_overlap.csv").open() as stream:
        errors = {
            r["method"]: r for r in csv.DictReader(stream) if r["mode"] == "tta" and float(r["cutoff"]) == 0.25
        }
    ids = json.loads(SPEC.read_text())["test_ids"]
    x = np.arange(1, len(ids) + 1)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlesize": 9,
            "text.color": "#172d44",
            "xtick.color": "#24384d",
            "ytick.color": "#24384d",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 1.68), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.subplots_adjust(left=0.045, bottom=0.20, right=0.98, top=0.77, wspace=0.19)
    for ax in (a, b):
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee5ec", lw=0.6)
    a.axvspan(0.5, 7.5, color="#f1f5f8", lw=0)
    a.set_title("Unmatched boxes per photograph", pad=10)
    b.set_title("Overlap with a label", pad=10)
    for key, label, shift, color in [("e9", "E9", -0.2, "#a04821"), ("repeat", "Repeat", 0.2, "#147b77")]:
        values = [int(photos[i, key]["fp"]) for i in ids]
        a.bar(x + shift, values, width=0.37, label=label, color=color)
        heights = [int(errors[key][k]) for k in ("distant", "partial", "duplicate")]
        bars = b.bar(np.arange(3) + shift, heights, width=0.37, color=color)
        b.bar_label(bars, padding=1.5, fontsize=8)
    a.set(xlim=(0.5, len(ids) + 0.5), ylim=(0, 18.5), yticks=[0, 5, 10, 15], xticks=x)
    a.set_xticklabels([f"{v:02d}" for v in x], fontsize=7.6)
    a.legend(
        loc="upper right",
        bbox_to_anchor=(1, 0.99),
        ncol=2,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.5,
        columnspacing=1.2,
        borderaxespad=0,
    )
    reductions = [int(photos[i, "e9"]["fp"]) - int(photos[i, "repeat"]["fp"]) for i in ids]
    idx = int(np.argmax(reductions))
    before, after = (int(photos[ids[idx], k]["fp"]) for k in ("e9", "repeat"))
    a.annotate(
        f"{before} to {after}",
        xy=(x[idx] + 0.22, (before + after) / 2),
        xytext=(x[idx] + 1.45, (before + after) / 2 + 2.2),
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "#54697e", "lw": 0.7},
    )
    b.set(
        xticks=[0, 1, 2],
        xticklabels=[r"$<.1$", r"$.1$–$.5$", r"$\geq .5$"],
        yticks=[],
        ylim=(0, 1.25 * max(p.get_height() for p in b.patches)),
    )
    fig.savefig(PAPER / "figures/extended_local.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "paired.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    spec, _ = protocol(False)
    metrics = json.loads((OUT / "metrics.json").read_text())
    tables(spec, metrics)
    error_types(metrics)
    figure()
