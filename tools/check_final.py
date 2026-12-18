"""Cross-check publication counts against the archives and the original matching implementation."""

import json
import math

import numpy as np
from evaluation import recall_by_bucket
from final_metrics import load_case
from predict_final import CASES, OUT


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    assert set(report) == set(CASES)
    selected = json.loads((OUT / "app.json").read_text())
    n = 0
    for k, item in report.items():
        gt, detections = load_case(k, "test")
        p, n_gt = item["fixed"], len(gt["annotations"])
        counts = item["counts"]
        assert sum(counts.values()) == n_gt == p["tp"] + p["fn"]
        assert sum(d["score"] >= 0.25 for d in detections) == p["tp"] + p["fp"]
        assert p["empty_triggered"] <= min(p["empty"], p["empty_fp"])
        assert math.isclose(p["fp_image"], p["fp"] / len(gt["images"]))
        for split in ["val", "test"]:
            with np.load(OUT / "predictions" / f"{k}_{split}.npz") as f:
                assert set(f["boxes"][:, 0]) <= set(f["ids"])
                assert len(f["ids"]) == len(f["ms"]) == len(set(f["ids"]))
                assert np.isfinite(f["boxes"]).all() and (f["ms"] > 0).all()
                assert (f["views"] == (7 if k.endswith("_tile") else 3 if k == "tta" else 1)).all()
                if split == "test":
                    assert len(f["ids"]) == item["images"] == len(gt["images"])
                    assert math.isclose(np.median(f["ms"]), item["latency"]["p50_ms"])
                    n += len(f["ids"])
        for rule, decision in item["validation"]["selected"].items():
            assert decision["fp_image"] <= 1
            assert item["policies"][rule]["threshold"] == decision["threshold"]
        if k == "ten":
            classes = item["metrics"]["classes"].values()
            assert sum(d["test"] for d in classes) == n_gt
            assert sum(d["named"] for d in classes) == p["tp"]
            assert sum(d["pooled"] for d in classes) == item["pooled"]["fixed"]["tp"]
            assert sum(d["single"] for d in classes) == report[selected["selection"]]["fixed"]["tp"]
        else:
            reference = recall_by_bucket(gt, detections, thresholds=(0.25,))["0.25"]
            for field in ["small", "medium", "large", "fp_per_image", "overall", "precision"]:
                out = {"fp_per_image": "fp_image", "overall": "recall"}.get(field, field)
                assert math.isclose(reference[field], p[out] or 0), (k, field, reference[field], p[out])
            if CASES[k][1] == "campus":
                for field in ["tp", "fp", "fn", "empty"]:
                    assert sum(v["fixed"][field] for v in item["groups"].values()) == p[field]
                assert (item["images"], n_gt, counts["small"], p["empty"]) == (132, 509, 418, 34)
            else:
                assert (item["images"], n_gt, counts["small"], item["groups"]) == (206, 644, 333, 25)
                assert item["validation"]["images"] == 197
    print(f"Verified {len(report)} cases and {n} test-image passes including all repeated evaluations.")


if __name__ == "__main__":
    main()
