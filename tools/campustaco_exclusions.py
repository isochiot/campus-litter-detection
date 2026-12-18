"""Read the default and unchecked CampusTACO boxes in original-image COCO coordinates."""

import json
import math
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "CampusTACO"


def _index(rows, key="id"):
    records = {r[key]: r for r in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate {key} in CampusTACO")
    return records


def exclusions() -> dict[int, list[dict]]:
    """Return all images with boxes sorted by annotation ID. Candidate means unchecked by default."""
    page = (SOURCE / "review.html").read_text(encoding="utf-8")
    start = re.search(r"\bconst\s+db\s*=\s*(?=\{)", page)
    if not start:
        raise ValueError("Missing embedded review database")
    # Decode the JSON literal alone, without evaluating any JavaScript.
    db, _ = json.JSONDecoder().raw_decode(page, start.end())
    default = json.loads((SOURCE / "annotations.json").read_text(encoding="utf-8"))
    images = _index(db["images"])
    annotations = _index(db["annotations"])
    review = _index(db["review"], "annotation_id")
    if images != _index(default["images"]) or annotations.keys() != review.keys():
        raise ValueError("Image or annotation IDs differ between sources")
    if any(type(r["include"]) is not bool for r in review.values()):
        raise ValueError("Each review must have a boolean include flag")
    included = {i: a for i, a in annotations.items() if review[i]["include"]}
    if included != _index(default["annotations"]):
        raise ValueError("The default review selection differs from annotations.json")

    result = {iid: [] for iid in sorted(images)}
    for aid, ann in sorted(annotations.items()):
        iid = ann["image_id"]
        im = images[iid]
        x, y, w, h = ann["bbox"]
        if not (0 <= x < x + w <= im["width"] and 0 <= y < y + h <= im["height"]):
            raise ValueError(f"Out-of-bounds box for annotation {aid}")
        polygons = ann["segmentation"]
        xs = [v for p in polygons for v in p[::2]]
        ys = [v for p in polygons for v in p[1::2]]
        extent = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        if any(not math.isclose(a, b, abs_tol=1e-6) for a, b in zip(ann["bbox"], extent, strict=True)):
            raise ValueError(f"Box and polygon bounds differ for annotation {aid}")
        result[iid].append({"id": aid, "bbox": [x, y, w, h], "candidate": not review[aid]["include"]})
    return result


if __name__ == "__main__":
    for image_id, objects in exclusions().items():
        for obj in objects:
            if obj["candidate"]:
                print(image_id, obj["id"], obj["bbox"])
