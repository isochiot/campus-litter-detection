"""Check TACO orientation and cross-partition duplicates after prepare_final.py."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from PIL import Image
from prepare_campus import fingerprint
from project_paths import ANNOTATIONS, RESULTS, ROOT

DATA = ROOT / "data"
SPLITS = ("train", "val", "test")
LIMIT = 6  # Same Hamming-distance screen as the HAIDA cross-dataset audit.


def inspect(im):
    rel = im["file_name"]
    with Image.open(DATA / rel) as src:
        orientation = src.getexif().get(274, 1)
        size = src.size[::-1] if orientation in (5, 6, 7, 8) else src.size
        if size != (im["width"], im["height"]):
            raise ValueError(f"Upright dimensions disagree with annotation for {rel}")
    sha, bits, (h, w) = fingerprint(DATA / "upright1280" / rel)
    if max(w, h) != min(max(size), 1280) or abs(w * size[1] - h * size[0]) > max(size):
        raise ValueError(f"Unexpected cached dimensions for {rel}")
    return {"id": im["id"], "file_name": rel}, orientation, sha, bits


def compare(left, right, parts):
    exact, distances, candidates = 0, Counter(), []
    for a, _, sha_a, bits_a in parts[left]:
        for b, _, sha_b, bits_b in parts[right]:
            exact += sha_a == sha_b
            d = (bits_a ^ bits_b).bit_count()
            distances[d] += 1
            if d <= LIMIT:
                candidates.append({"distance": d, left: a, right: b})
    return {
        "pairs": sum(distances.values()),
        "exact_pairs": exact,
        "min_phash_distance": min(distances),
        "near_pairs": sorted(candidates, key=lambda p: (p["distance"], p[left]["id"], p[right]["id"])),
    }


def main():
    meta = json.loads(ANNOTATIONS.read_text())
    frozen = json.loads((ROOT / "configs/splits/full.json").read_text())["split_of"]
    if frozen != json.loads((DATA / "e5_1/split.json").read_text())["split_of"]:
        raise ValueError("Unexpected TACO partition")
    parts = {p: [] for p in SPLITS}
    with ThreadPoolExecutor(4) as pool:
        for record in pool.map(inspect, meta["images"]):
            parts[frozen[str(record[0]["id"])]].append(record)

    counts = {}
    for part, items in parts.items():
        orientation = Counter(code for _, code, _, _ in items)
        counts[part] = {
            "images": len(items),
            "orientation_codes": dict(sorted(orientation.items())),
            "exif_corrected": sum(orientation[code] for code in range(2, 9)),
        }
    pairs = {f"{a}_{b}": compare(a, b, parts) for a, b in combinations(SPLITS, 2)}
    excluded = sorted({p["val"]["id"] for p in pairs["train_val"]["near_pairs"]})
    val_ids = {im["id"] for im, *_ in parts["val"]} - set(excluded)
    audit = {
        "orientation": "Original JPEG tag 274, default 1. PIL transposes codes 2 through 8. Code 0 is unchanged.",
        "counts": counts,
        "exif_corrected": sum(x["exif_corrected"] for x in counts.values()),
        "fingerprint": "SHA-256 and 63-bit DCT perceptual hash on upright1280 JPEGs, as in prepare_campus.py.",
        "max_hamming_distance": LIMIT,
        "pairs": pairs,
        "validation_exclude_ids": excluded,
        "validation_retained": {
            "images": len(val_ids),
            "instances": sum(a["image_id"] in val_ids for a in meta["annotations"]),
        },
        "scope": "Filter train-val candidates for post-training selection only. Test membership stays fixed.",
        "limitation": "A perceptual hash can miss repeated views, particularly after viewpoint changes.",
    }
    out = RESULTS / "final/taco_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
