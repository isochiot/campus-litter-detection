"""Pair TACO group bootstrap draws for explicit comparisons across training branches."""

import json
from functools import lru_cache

import numpy as np
from analyze_final import grouped, intervals, table
from eval_extended import DEST, EXPERIMENTS
from final_metrics import Review, coco, load_case
from project_paths import RESULTS

PAIRS = [
    ("e7_n100", "source"),
    ("e8_s100", "e7_n100"),
    ("e9_high", "e8_up"),
    ("e9_high", "high"),
    ("e9_high", "e8_s100"),
    ("e10_tiles", "control20"),
    ("e10_tiles_slice", "e10_control_slice"),
    ("e11_p2", "control20"),
    ("e12_paste", "control20"),
    ("e13_neg", "control20"),
    ("e14_joint", "control20"),
    ("e16_n_fp16", "e7_n100"),
    ("e16_s_fp16", "e8_s100"),
    ("e16_high_fp16", "e9_high"),
    ("e9_tta", "e9_high"),
]


@lru_cache(None)
def details(name):
    archive = DEST if name in EXPERIMENTS else RESULTS / "final"
    gt, ds = load_case(name, "test", out=archive, dataset="e5_1")
    events = Review(gt, ds)
    result = events.point()
    metrics, matches = coco(gt, ds, return_matches=True)
    n, draws = grouped(gt, events, matches, metrics["AP50"])
    assert n == 25
    ids = {aid for _, _, size, aid in events.match(0.25, 0.25) if size == "small"}
    return np.array([metrics["AP50"], result["small"], result["fp_image"]]), draws, ids


def main():
    rows = []
    for new, ref in PAIRS:
        if not all((DEST / "scores" / f"{n}.json").exists() for n in (new, ref) if n in EXPERIMENTS):
            continue
        y, b, hits = details(new)
        x, a, prev = details(ref)
        ci = intervals(b - a)
        row = {
            "model": new,
            "reference": ref,
            "gained_small": len(hits - prev),
            "lost_small": len(prev - hits),
        }
        for field, delta in zip(["AP50", "small", "fp_image"], y - x, strict=True):
            lo, hi = ci[field]
            row[field] = delta
            row[field + "_lo"] = lo
            row[field + "_hi"] = hi
        rows.append(row)
    table(rows, DEST / "paired.csv")
    seeds = {}
    for suffix in ("", "_tta"):
        replicas = [
            DEST / "scores" / f"{k}{suffix}.json"
            for k in ("e9" if suffix else "e9_high", "e9_seed43", "e9_seed44")
        ]
        if all(p.exists() for p in replicas):
            items = [json.loads(p.read_text()) for p in replicas]
            values = {
                k: [entry[k] for entry in (s[part] for s in items)]
                for k, part in [
                    ("AP50", "metrics"),
                    ("AP", "metrics"),
                    ("small", "fixed"),
                    ("fp_image", "fixed"),
                ]
            }
            seeds["tta" if suffix else "single"] = {
                k: {"scores": v, "mean": np.mean(v), "sample_sd": np.std(v, ddof=1)}
                for k, v in values.items()
            }
    if seeds:
        (DEST / "seeds.json").write_text(json.dumps(seeds, indent=2) + "\n")


if __name__ == "__main__":
    main()
