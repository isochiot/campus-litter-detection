"""Download only the pLitterStreet annotations for a label-compatibility audit."""

import hashlib
import json
import zipfile
from collections import Counter

import requests
from project_paths import RESULTS, ROOT

URL = "https://zenodo.org/records/8288500/files/annotations.zip?download=1"
SHA256 = "d57e8306a76458e1e20c0dfd3517831ae242b9936cb8b9ee1ebe8542b5daca82"


def main():
    path = ROOT / "data/plitterstreet/annotations.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        response = requests.get(URL, headers={"Range": "bytes=0-8764661"}, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA256:
            raise ValueError("Wrong pLitterStreet release")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected archive checksum")
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("annotations/10_class_splits/annotations_all.json"))
    categories = {c["id"]: c["name"] for c in data["categories"]}
    names = Counter(categories[a["category_id"]] for a in data["annotations"])
    mixed = {
        a["image_id"] for a in data["annotations"] if categories[a["category_id"]] in {"pile", "trash bin"}
    }
    audit = {
        "url": URL,
        "sha256": SHA256,
        "images": len(data["images"]),
        "boxes": len(data["annotations"]),
        "labels": names,
        "images_with_pile_or_bin": len(mixed),
        "usage": "Taxonomy audit only. No images or labels entered training.",
    }
    out = RESULTS / "final/streets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
