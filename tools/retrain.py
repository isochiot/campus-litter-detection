"""Run the final study in a new directory, optionally starting from a supplied E9."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from project_paths import ROOT

PROTOCOL = Path("configs/campustaco_final.json")
PILOT = "results/campustaco_pilot/comparison.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(work, e9):
    """Use fresh output paths. Only raw datasets and initialization weights are reusable."""
    if work.exists():
        raise FileExistsError(f"Choose a new --out directory to preserve {work}")
    if e9 and not e9.is_file():
        raise FileNotFoundError(e9)
    if not (ROOT / "CampusTACO/annotations.json").is_file():
        raise FileNotFoundError("Use the source checkout with the CampusTACO directory.")
    for name in ("tools", "configs", "CampusTACO"):
        if work.is_relative_to(ROOT / name):
            raise ValueError(f"Choose an output outside {name}/")
    if not e9:
        images = json.loads((ROOT / "data/annotations.json").read_text())["images"]
        if all((ROOT / "data" / im["file_name"]).is_file() for im in images):
            sources = list(ROOT.glob("data/batch_*"))
        else:
            sources = sorted(ROOT.glob("TACO_??_of_06.zip"))
            if len(sources) != 6:
                raise FileNotFoundError("Provide all six TACO ZIPs or run python tools/download_parallel.py first.")
    work.mkdir(parents=True)
    for name in ("tools", "configs", "CampusTACO"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("docs/final/tables", "docs/final/figures", "results/extended", "data", "weights"):
        (work / name).mkdir(parents=True)
    if e9:
        dest = work / json.loads((work / PROTOCOL).read_text())["source"]
        dest.parent.mkdir(parents=True)
        shutil.copyfile(e9, dest)
        shutil.copyfile(ROOT / "results/extended/app.json", work / "results/extended/app.json")
    else:
        shutil.copyfile(ROOT / "data/annotations.json", work / "data/annotations.json")
        for src in [*sources, *ROOT.glob("data/HAIDA.zip")]:
            (work / src.relative_to(ROOT)).symlink_to(src)
        for name in ("yolo11n.pt", "yolo11s.pt"):
            src = ROOT / "weights" / name
            if src.is_file():
                shutil.copyfile(src, work / "weights" / name)


def freeze(work):
    """Record run-specific inputs before final fitting, preserving the published split and settings."""
    spec = work / PROTOCOL
    if work == ROOT or spec.is_symlink() or (work / "results/campustaco_final").exists():
        raise ValueError("Only a fresh reproduction directory can be locked")
    template = (ROOT / "results/campustaco_final/protocol.sha256").read_text().split()[0]
    if sha(spec) != template:
        raise ValueError("The source protocol differs from the report")
    plan = json.loads(spec.read_text())
    for rel, expected in plan["frozen_inputs"].items():
        if rel != PILOT and sha(work / rel) != expected:
            raise ValueError(f"Development data differs from the published split: {rel}")
    plan["source_sha256"] = sha(work / plan["source"])
    plan["frozen_inputs"][PILOT] = sha(work / PILOT)
    plan["version"] = "CampusTACO v0.3 reproduction, frozen before final fitting and test inference"
    plan["primary"] = "Repeat TTA vs E9 TTA at 0.25 and 0.475, fixed by the original study."
    spec.write_text(json.dumps(plan, indent=2) + "\n")
    out = work / "results/campustaco_final"
    (out / "training").mkdir(parents=True)
    (out / "protocol.sha256").write_text(f"{sha(spec)}  {PROTOCOL}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/retrain", help="New working directory")
    parser.add_argument("--e9", type=Path, help="Skip public training and start from this E9 checkpoint")
    args = parser.parse_args()
    work = args.out.resolve()
    import torch

    if not torch.cuda.is_available():
        parser.error("Retraining requires CUDA. Use python tools/verify.py for offline scoring on CPU.")
    initialize(work, args.e9)

    def run(script, *args):
        print(f"\n{script}", *args, flush=True)
        command = "bash" if script.endswith(".sh") else sys.executable
        subprocess.run([command, f"tools/{script}", *args], cwd=work, check=True,
                       env={**os.environ, "PYTHON": sys.executable})

    if not args.e9:
        run("run_final.sh")
        run("run_extended.sh")
        run("run_confirmations.sh")
        run("check_extended.py")
        run("paired_extended.py")
        run("plot_extended.py")
        run("tables_extended.py")
    run("prepare_campustaco.py")
    run("augment_campustaco.py")
    run("check_campustaco_aug.py")
    run("pilot_campustaco.py", "--stage", "all", "--device", "0", "--check-local")
    freeze(work)
    run("train_campustaco_final.py")
    run("eval_campustaco_final.py", "--infer")
    run("tables_campustaco_final.py")
    print(f"Results: {work / 'results'}")


if __name__ == "__main__":
    main()
