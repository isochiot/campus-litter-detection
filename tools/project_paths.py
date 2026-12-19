"""Shared locations for the command-line tools, independent of the caller's cwd."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data" / "annotations.json"
MAPS = ROOT / "configs" / "maps"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
