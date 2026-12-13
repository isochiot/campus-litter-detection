"""Shared locations for the command-line tools, independent of the caller's cwd."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data" / "annotations.json"
MAPS = ROOT / "configs" / "maps"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"


def model_path(name: str) -> str:
    """Use weights/ for bare checkpoint names, and respect explicit paths."""
    path = Path(name)
    if path.name == name and path.suffix == ".pt" and not (ROOT / path).is_file():
        path = ROOT / "weights" / path
        path.parent.mkdir(exist_ok=True)
    return str(ROOT / path)
