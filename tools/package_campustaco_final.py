"""Build and verify the paper and reproducibility ZIPs. Use --check to inspect inputs only."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/final"
DEST = ROOT / "runs/campustaco_final"
RESULTS = ROOT / "results"
# A whitelist excludes archives, checkpoints outside the named jobs, caches and raw photos.
SUFFIXES = {
    ".cpp",
    ".csv",
    ".html",
    ".json",
    ".md",
    ".npz",
    ".pdf",
    ".png",
    ".py",
    ".sh",
    ".sha256",
    ".sty",
    ".tex",
    ".txt",
    ".yaml",
    ".yml",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return digest(stream)


def source_files():
    files = [PAPER / "neurips_2025.sty", *PAPER.glob("extended*.tex")]
    figures = ("duration.pdf", "extended_examples.pdf", "extended_local.pdf", "extended_local_app.png")
    files.extend(PAPER / "figures" / name for name in figures)
    files.extend(PAPER.glob("tables/ext_*.tex"))
    return {"main.tex" if f.name == "extended.tex" else f.relative_to(PAPER).as_posix(): f for f in files}


def bundle_files():
    files = [ROOT / "README.md", ROOT / "data/annotations.json", *ROOT.glob("requirements*.txt")]
    files.append(PAPER / "neurips-source.zip")
    files.extend(ROOT / "weights" / f"yolo11{s}.pt" for s in ("n", "s"))
    for folder in ("docs", "tools", "tests", "configs", "results", "licenses"):
        for f in (ROOT / folder).rglob("*"):
            parts = f.relative_to(ROOT).parts
            if any(
                p.startswith(".") or p in {"build", "__pycache__", "masks", "images", "tmp"} for p in parts
            ):
                continue
            if (
                f.suffix == ".png"
                and f.parent != PAPER / "figures"
                and f not in {RESULTS / "extended/duration.png", RESULTS / "campustaco_final/paired.png"}
            ):
                continue
            if f.suffix in SUFFIXES and f.is_file():
                files.append(f)
    entries = {p.relative_to(ROOT).as_posix(): p for p in files}
    # Use the archived, project-relative YAML copies instead of absolute training paths.
    for group, count in (("final", 5), ("extended", 12), ("campustaco_final", 3), ("campustaco_pilot", 6)):
        campus = group.startswith("campustaco_")
        filename = "last.pt" if campus else "best.pt"
        weights = sorted((ROOT / "runs" / group).glob(f"*/weights/{filename}"))
        if group == "final":
            jobs = read(RESULTS / "final/training/summary.json")
            weights = [p for p in weights if p.parent.parent.name in jobs]
        if group == "campustaco_pilot" and not weights:
            continue
        require(len(weights) == count, f"Expected {count} {group} checkpoints, found {len(weights)}")
        for weight in weights:
            run = weight.parent.parent
            prefix = run.relative_to(ROOT).as_posix()
            archive = RESULTS / group / "training"
            entries[weight.relative_to(ROOT).as_posix()] = weight
            entries[f"{prefix}/args.yaml"] = archive / f"{run.name}.yaml"
            entries[f"{prefix}/results.csv"] = run / "results.csv"
            entries[f"{prefix}/training.json"] = (
                archive / f"{run.name}.json" if campus else run / "training.json"
            )
    return entries


def fingerprints(entries):
    hashes = {}
    for name, path in sorted(entries.items()):
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT), path)
        hashes[name] = sha(path)
    return hashes


def verify_records(hashes):
    """Validate recorded hashes without deserializing checkpoints or opening the image datasets."""
    verified = set()

    def check(name, expected):
        require(name in hashes and hashes[name] == expected, f"Missing file or SHA-256 mismatch for {name}")
        verified.add(name)

    protocol = "configs/campustaco_final.json"
    checksum, name = (RESULTS / "campustaco_final/protocol.sha256").read_text().split()
    require(name == protocol, name)
    check(name, checksum)
    plan = read(ROOT / protocol)
    check(plan["source"], plan["source_sha256"])
    for name, checksum in plan["frozen_inputs"].items():
        if name.startswith(("configs/", "results/")):
            check(name, checksum)

    for name in hashes:
        if not name.startswith("runs/") or not name.endswith(".pt"):
            continue
        run = Path(name).parents[1]
        group = run.parts[1]
        if group == "final":
            continue  # Verified from the prediction records below.
        info = read(RESULTS / group / "training" / f"{run.name}.json")
        require(info.get("weights", name) == name, name)
        check(name, info["sha256"])
        check(info["initial"], info["initial_sha256"])
        if "manifest" in info:
            check(info["manifest"], info["manifest_sha256"])

    crop = "results/campustaco_background"
    locked, filename = (ROOT / crop / "regions.sha256").read_text().split()
    require(filename == f"{crop}/regions.json", filename)
    check(filename, locked)
    require(f"{crop}/comparison.csv" in hashes and f"{crop}/per_crop.csv" in hashes, crop)
    for method in plan["methods"]:
        stem = f"{crop}/predictions/{method}"
        meta = read(ROOT / f"{stem}.json")
        require(meta["method"] == method and meta["regions_sha256"] == locked, method)
        check(f"{stem}.npz", meta["predictions_sha256"])
        check(meta["weights"], meta["sha256"])

    with_pilot = any(p.startswith("runs/campustaco_pilot/") for p in hashes)
    for group in ("final", "extended", "campustaco_pilot", "campustaco_final"):
        folder = RESULTS / group
        predictions = folder / "predictions"
        if group.startswith("campustaco_"):
            cases = set(plan["methods"])
            if group == "campustaco_final":
                cases = {f"{method}_{mode}" for method in cases for mode in plan["modes"]}
                require("results/campustaco_final/per_image.csv" in hashes, "Missing per-image results")
            for suffix in (".npz", ".json"):
                found = {p.stem for p in predictions.glob(f"*{suffix}")}
                require(cases == found, f"Unexpected {group} {suffix} predictions: {sorted(cases ^ found)}")
            for item in ("ground_truth.json", "comparison.csv", "metrics.json"):
                require(f"results/{group}/{item}" in hashes, f"Missing {group} {item}")
        for meta in sorted(predictions.glob("*.json")):
            info = read(meta)
            for model in info.get("models", [info]):
                name = model["weights"]
                if name.startswith("runs/campustaco_pilot/") and not with_pilot:
                    continue
                check(name, model["sha256"])
            if group == "campustaco_pilot":
                check(f"results/{group}/ground_truth.json", info["ground_truth_sha256"])
                check(meta.with_suffix(".npz").relative_to(ROOT).as_posix(), info["predictions_sha256"])
            elif group == "campustaco_final":
                method = meta.stem.rsplit("_", 1)[0]
                target = plan["source"] if method == "e9" else f"runs/{group}/{method}/weights/last.pt"
                require(info["case"] == meta.stem and info["weights"] == target, meta)
                check(protocol, info["protocol"])
                check(f"results/{group}/ground_truth.json", info["gt"])
                check(meta.with_suffix(".npz").relative_to(ROOT).as_posix(), info["predictions"])
    missing = {p for p in hashes if p.endswith(".pt")} - verified
    require(not missing, f"No recorded digest for {sorted(missing)}")


def write_zip(path, entries, hashes):
    """Write a checksum manifest and re-read every member, checking SHA-256 and ZIP CRC."""
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items()).encode()
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for name in hashes:
            archive.write(entries[name], name)
        archive.writestr("SHA256SUMS", manifest)
    with ZipFile(path) as archive:
        require(archive.namelist() == [*hashes, "SHA256SUMS"], f"Wrong member list in {path}")
        require(archive.read("SHA256SUMS") == manifest, path)
        for name, value in hashes.items():
            with archive.open(name) as stream:
                require(digest(stream) == value, f"Bad archived checksum for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check inputs only, without creating ZIPs")
    parser.add_argument("--output", type=Path, default=DEST, help="Destination directory for both ZIPs")
    args = parser.parse_args()
    bundle = bundle_files()
    hashes = fingerprints(bundle)
    verify_records(hashes)
    source = source_files()
    packages = [
        ("neurips-source.zip", source, fingerprints(source)),
        ("CampusLitter-final.zip", bundle, hashes),
    ]
    print(
        f"Validated {len(source)} paper files and {len(bundle)} project files, including "
        f"{sum(name.endswith('.pt') for name in bundle)} checkpoints."
    )
    if args.check:
        return
    # Only replace previous final outputs once both new ZIPs have passed the read-back checks.
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        for name, entries, checksums in packages:
            write_zip(Path(temporary) / name, entries, checksums)
        for name, _, _ in packages:
            dest = args.output / name
            (Path(temporary) / name).replace(dest)
            print(f"{sha(dest)}  {dest}  ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
