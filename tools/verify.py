"""Recompute the report's tables on CPU without modifying the checkout."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from project_paths import ROOT


def verify(work):
    # Run against a checkout without runs/, weights/ or any source photographs.
    for name in ("tools", "configs", "results"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    tables = Path("docs/final/tables")
    (work / tables).mkdir(parents=True)
    (work / "docs/final/figures").mkdir()

    def run(script, *args):
        print(f"\n{script}", *args, flush=True)
        subprocess.run([sys.executable, f"tools/{script}.py", *args], cwd=work, check=True,
                       env={**os.environ, "MPLCONFIGDIR": str(work / "matplotlib")})

    run("analyze_final", "--from-archive")
    run("check_final")
    run("check_extended")
    run("paired_extended")
    run("pilot_campustaco", "--stage", "score")
    run("eval_campustaco_final", "--from-archive")
    run("background_campustaco", "check")
    run("tables_extended")
    run("tables_campustaco_final")

    outputs = [
        "results/final/comparison.csv",
        "results/extended/paired.csv",
        "results/extended/seeds.json",
        "results/campustaco_pilot/comparison.csv",
        "results/campustaco_final/fp_overlap.csv",
    ]
    expected = {p.name for p in (ROOT / tables).glob("*.tex")}
    if not expected or expected != {p.name for p in (work / tables).glob("*.tex")}:
        raise ValueError("Report table list differs from the generated tables")
    for path in [*outputs, *(tables / name for name in sorted(expected))]:
        if (ROOT / path).read_text() != (work / path).read_text():
            raise ValueError(f"Recomputed output differs: {path}")
    results = json.loads((work / "results/campustaco_final/metrics.json").read_text())
    for row in results:
        if row["batch"] == "pooled" and row["mode"] == "tta" and row["method"] in ("e9", "repeat"):
            print(f"{row['method']:6} TTA @ {row['cutoff']:.3f}   hits {row['tp']:2}   "
                  f"small hits {row['small_tp']}   false positives {row['fp']:2}")
    print(f"\nVerified {len(expected)} generated report tables and the paired comparisons.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O so all consistency checks run.")
    with tempfile.TemporaryDirectory(prefix="campus-verify-") as tmp:
        verify(Path(tmp))
