"""Create publication tables directly from the original and extended scoring archives."""

import json
from pathlib import Path

from project_paths import RESULTS, ROOT

TARGET = ROOT / "docs/final/tables"
EXT = RESULTS / "extended"
NAMES = {
    "source": "11n, 24 epochs",
    "high": "11n, 24 + 8 high",
    "e7_n100": "11n, 100 epochs",
    "e8_s100": "11s, 100 epochs",
    "e7_up": "11n, 100 epochs",
    "e8_up": "11s, 100 epochs",
    "e9_down": "11s, high",
    "e9_high": "11s, high",
    "e9_tta": "11s, high + TTA",
    "e10_tiles": "Mix with tiles",
    "e11_p2": "Add P2",
    "control20": "Whole frames",
    "e10_control_slice": "Whole + slicing",
    "e10_tiles_slice": "Tiles + slicing",
    "e12_paste": "Resample + paste",
    "e13_neg": "Hard negatives",
    "e14_joint": "Joint, TACO",
    "e14_campus": "Joint, HAIDA",
    "e15_broad": "Six classes",
    "e16_s_fp16": "11s, 100 epochs",
    "e16_n_fp16": "11n, 100 epochs",
    "e16_high_fp16": "11s, high",
    "adapt_high": "Aerial 1280",
    "adapt": "Aerial 640",
    "transfer": "Source",
    "adapt_tile": "Aerial + tiles",
    "transfer_tile": "Source + tiles",
    "transfer_high": "TACO 1280",
    "bottles": "Bottle filter",
}
LARGE = {"e9_tta", "high", "e7_up", "e8_up", "e9_high", "e16_high_fp16"}
BUDGET = ["source", "e7_n100", "e8_s100", "e7_up", "e8_up", "high", "e9_down", "e9_high", "e9_tta"]
ABLATION = [
    "control20",
    "e10_tiles",
    "e11_p2",
    "e12_paste",
    "e13_neg",
    "e14_joint",
    "e10_control_slice",
    "e10_tiles_slice",
]


def read(p):
    return json.loads(Path(p).read_text())


def num(x):
    if x is None:
        return "--"
    return f"{x:.3f}".removeprefix("0") if isinstance(x, float) else str(x)


def write(name, rows):
    data = [" & ".join(num(x) for x in row) + r" \\" for row in rows]
    (TARGET / f"ext_{name}.tex").write_text("\n".join(data) + "\n")


def main():
    metrics = read(RESULTS / "final/metrics.json")
    metrics.update({p.stem: read(p) for p in (EXT / "scores").glob("*.json")})
    reports = {p.stem: read(p) for p in (EXT / "training").glob("*.json")}
    if "e9_high" in reports and "e8_s100" not in reports["e9_high"]["initial"]:
        NAMES.update({k: "11n, high" for k in ("e9_high", "e9_down", "e16_high_fp16")})
    for group, configs in (("duration", BUDGET), ("ablation", ABLATION)):
        out = []
        for k in configs:
            if k not in metrics:
                continue
            s = metrics[k]
            a, f, v = s["metrics"], s["fixed"], s["validation"]
            mid = (
                (1280 if k in LARGE else 640) if group == "duration" else s["errors"]["size"]["0-32"]["tp"]
            )
            out.append(
                [
                    NAMES[k],
                    mid,
                    v["metrics"]["AP50"],
                    a["AP50"],
                    a["AP"],
                    a["APs"],
                    f["small"],
                    f["precision"],
                    f["recall"],
                    f"{f['fp_image']:.2f}",
                    f"{s['latency']['p50_ms']:.1f}",
                ]
            )
        write(group, out)
    campus = []
    for k in (
        "transfer",
        "transfer_tile",
        "adapt",
        "adapt_tile",
        "transfer_high",
        "adapt_high",
        "e14_campus",
        "bottles",
    ):
        if k not in metrics:
            continue
        s = metrics[k]
        a, f, g = s["metrics"], s["fixed"], s["groups"]
        campus.append(
            [
                NAMES[k],
                a["AP50"],
                a["AP"],
                f["small"],
                f["precision"],
                f["recall"],
                f"{f['fp_image']:.2f}",
                f["empty_triggered"],
                g["20191104.mp4"]["metrics"]["AP50"],
                g["data7_DJI"]["metrics"]["AP50"],
            ]
        )
    write("campus", campus)
    policies = []
    for k in ("high", "e7_n100", "e8_s100", "e9_high", "e9_tta", "e10_tiles", "e14_campus", "adapt_high"):
        if k not in metrics:
            continue
        s = metrics[k]
        g, b = s["policies"]["global"], s["policies"]["size"]
        c = s["calibration"]
        policies.append(
            [
                NAMES[k],
                g["threshold"][0],
                g["small"],
                g["f1"],
                f"{g['fp_image']:.2f}",
                *b["threshold"],
                b["small"],
                f"{b['fp_image']:.2f}",
                c["raw"]["ece"],
                c["rescaled"]["ece"],
            ]
        )
    write("policies", policies)
    speed = []
    for base, half in [("e7_n100", "e16_n_fp16"), ("e8_s100", "e16_s_fp16"), ("e9_high", "e16_high_fp16")]:
        if half not in metrics:
            continue
        a, b = metrics[base], metrics[half]
        x, y = a["latency"], b["latency"]
        speed.append(
            [
                NAMES[base],
                a["metrics"]["AP50"],
                b["metrics"]["AP50"],
                *[f"{l[s]:.1f}" for s in ("p50_ms", "p95_ms") for l in (x, y)],
                *[round(l["peak_MiB"]) for l in (x, y)],
            ]
        )
    write("speed", speed)
    if "e15_broad" in metrics:
        s = metrics["e15_broad"]
        old, new = s["ten_in_six"]["metrics"]["classes"], s["metrics"]["classes"]
        write("six", [[k, old[k]["AP50"], new[k]["AP50"], old[k]["AP"], new[k]["AP"]] for k in new])
    defaults = []
    for k in BUDGET + ABLATION:
        if k not in metrics:
            continue
        s = metrics[k]
        o = s["policies"]["global"]
        defaults.append(
            [
                k.replace("_", r"\_"),
                o["threshold"][0],
                o["precision"],
                o["recall"],
                o["small"],
                o["f1"],
                f"{o['fp_image']:.2f}",
            ]
        )
    write("defaults", defaults)


if __name__ == "__main__":
    main()
