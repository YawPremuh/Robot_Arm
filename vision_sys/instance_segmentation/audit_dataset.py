"""Inspect a COCO instance-segmentation export before training.

Uses the Python standard library only. It does not modify the dataset.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": ("train",), "valid": ("valid", "val", "validation"), "test": ("test",)}


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_segmentation(seg, width, height):
    if isinstance(seg, list):
        if not seg:
            return "empty polygon"
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2:
                return "polygon needs at least three x/y points"
            if not all(is_number(x) for x in poly):
                return "non-numeric polygon coordinate"
            xs, ys = poly[::2], poly[1::2]
            area = abs(sum(xs[i] * ys[(i + 1) % len(xs)] - ys[i] * xs[(i + 1) % len(xs)] for i in range(len(xs)))) / 2
            if area == 0:
                return "zero-area polygon"
            if min(xs) < -1 or max(xs) > width + 1 or min(ys) < -1 or max(ys) > height + 1:
                return "polygon outside image"
        return None
    if isinstance(seg, dict):
        counts = seg.get("counts")
        if seg.get("size") != [height, width]:
            return "RLE size does not match image size"
        if isinstance(counts, list):
            if not counts or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != width * height:
                return "invalid uncompressed RLE counts"
            if sum(counts[1::2]) == 0:
                return "empty RLE mask"
        elif not isinstance(counts, str) or not counts:
            return "missing RLE counts"
        return None
    return "missing segmentation"


def find_annotation_file(split_path):
    known = split_path / "_annotations.coco.json"
    if known.is_file():
        return known
    candidates = sorted(split_path.glob("*.json"))
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Expected one COCO annotation JSON in {split_path}")


def image_path(split_path, name):
    candidates = (split_path / name, split_path / "images" / name)
    return next((p for p in candidates if p.is_file()), None)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(root, check_duplicates=True):
    report = {"splits": {}, "warnings": [], "errors": [], "cross_split_duplicates": []}
    hashes = defaultdict(list)
    class_sets = {}
    for split, aliases in SPLIT_ALIASES.items():
        path = next((root / x for x in aliases if (root / x).is_dir()), None)
        if path is None:
            report["errors" if split in ("train", "valid") else "warnings"].append(f"{split}: split directory not found")
            continue
        try:
            data = json.loads(find_annotation_file(path).read_text())
        except (OSError, ValueError) as e:
            report["errors"].append(f"{split}: {e}")
            continue
        if not all(isinstance(data.get(key), list) for key in ("images", "annotations", "categories")):
            report["errors"].append(f"{split}: missing required COCO lists")
            continue
        images, cats = {}, {}
        for cat in data["categories"]:
            cid, name = cat.get("id"), cat.get("name")
            if type(cid) is not int or not isinstance(name, str) or not name.strip() or cid in cats:
                report["errors"].append(f"{split}: invalid or duplicate category ID {cid!r}")
            else:
                cats[cid] = name
        if len(set(cats.values())) != len(cats):
            report["errors"].append(f"{split}: duplicate category names")
        class_sets[split] = set(cats.values())
        for entry in data["images"]:
            iid, name = entry.get("id"), entry.get("file_name")
            width, height = entry.get("width"), entry.get("height")
            if type(iid) is not int or iid in images or not isinstance(name, str) or not name:
                report["errors"].append(f"{split}: invalid image entry {iid!r}")
                continue
            if type(width) is not int or type(height) is not int or min(width, height) <= 0:
                report["errors"].append(f"{split}: invalid dimensions for {name}")
                continue
            images[iid] = entry
            p = image_path(path, name)
            if p is None:
                report["errors"].append(f"{split}: missing image {name}")
            elif check_duplicates:
                hashes[sha256(p)].append((split, name))
        counts, mask_types, per_image = Counter(), Counter(), Counter()
        annotation_ids = set()
        for ann in data["annotations"]:
            aid, iid, cid = ann.get("id"), ann.get("image_id"), ann.get("category_id")
            if type(aid) is not int or aid in annotation_ids:
                report["errors"].append(f"{split}: invalid or duplicate annotation ID {aid!r}")
                continue
            annotation_ids.add(aid)
            if iid not in images or cid not in cats:
                report["errors"].append(f"{split}: annotation {aid} references unknown image or category")
                continue
            im = images[iid]
            counts[cats[cid]] += 1
            per_image[iid] += 1
            seg = ann.get("segmentation")
            issue = check_segmentation(seg, im["width"], im["height"])
            if issue:
                report["errors"].append(f"{split}: annotation {aid}: {issue}")
            else:
                mask_types["polygons" if isinstance(seg, list) else "RLE"] += 1
            box = ann.get("bbox")
            if not isinstance(box, list) or len(box) != 4 or not all(is_number(x) for x in box) or min(box[2:]) <= 0:
                report["errors"].append(f"{split}: annotation {aid}: invalid bbox")
            elif box[0] < -1 or box[1] < -1 or box[0]+box[2] > im["width"]+1 or box[1]+box[3] > im["height"]+1:
                report["warnings"].append(f"{split}: annotation {aid}: box extends outside image")
        if not images:
            report["errors"].append(f"{split}: no valid image records")
        if not counts:
            report["errors"].append(f"{split}: no linked instance annotations")
        report["splits"][split] = {
            "images": len(images), "annotations": len(data["annotations"]),
            "images_without_annotations": sum(iid not in per_image for iid in images),
            "class_instances": {k: counts[k] for k in sorted(cats.values())},
            "mask_types": dict(mask_types),
            "category_ids": {str(k): v for k, v in cats.items()},
        }
    if "train" in report["splits"]:
        train_counts = report["splits"]["train"]["class_instances"]
        for split, values in report["splits"].items():
            if split == "train":
                continue
            if class_sets[split] != class_sets["train"]:
                report["warnings"].append(f"{split}: category list differs from train; map labels by name")
            for c, count in values["class_instances"].items():
                if count and not train_counts.get(c, 0):
                    report["errors"].append(f"{split}: class {c!r} has no training instances")
            for c, count in train_counts.items():
                if count and not values["class_instances"].get(c, 0):
                    report["warnings"].append(f"{split}: no examples of training class {c!r}")
    for matches in hashes.values():
        if len({s for s, n in matches}) > 1:
            report["cross_split_duplicates"].append([{"split": s, "file": n} for s, n in matches])
    if report["cross_split_duplicates"]:
        report["errors"].append("Identical image bytes occur across dataset splits; review leakage before training")
    report["duplicate_check"] = "exact file hashes" if check_duplicates else "skipped"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Extracted COCO dataset root")
    p.add_argument("--json", type=Path, default=Path("dataset_report.json"))
    p.add_argument("--skip-duplicates", action="store_true")
    args = p.parse_args()
    if not args.dataset.is_dir():
        p.error("Dataset directory not found")
    report = inspect(args.dataset, not args.skip_duplicates)
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    for split, stats in report["splits"].items():
        print(f"\n{split}: {stats['images']} images, {stats['annotations']} instances")
        for name, count in stats["class_instances"].items():
            print(f"  {name}: {count}")
        print(f"  Empty images: {stats['images_without_annotations']}")
    print(f"\n{len(report['errors'])} errors; {len(report['warnings'])} warnings.")
    for message in (report["errors"] + report["warnings"])[:15]:
        print(f"  {message}")
    print(f"Report: {args.json.resolve()}")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
