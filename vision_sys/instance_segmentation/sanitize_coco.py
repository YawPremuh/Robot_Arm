"""Validate every annotation with pycocotools and derive clean COCO JSON files.

Original images and annotation JSON files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path

from dataset import CLEANED_ANNOTATIONS, _original_annotation_path, _split_dir, decode_mask


def sanitize_split(path):
    original = _original_annotation_path(path)
    source = original.read_bytes()
    data = json.loads(source)
    images = {item["id"]: item for item in data["images"]}
    categories = {item["id"]: item["name"] for item in data["categories"]}
    kept = []
    removed = []
    for ann in data["annotations"]:
        im = images[ann["image_id"]]
        if ann["category_id"] not in categories:
            raise ValueError(f"Invalid category for annotation {ann['id']}")
        try:
            decoded = decode_mask(ann["segmentation"], im["height"], im["width"], "coco")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError(f"Undecodable annotation {ann['id']} in {im['file_name']}. Review manually.") from exc

        if decoded.any():
            kept.append(ann)
        else:
            removed.append({
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": im["file_name"],
                "class": categories[ann["category_id"]],
                "bbox_xywh": ann.get("bbox"),
                "original_area": ann.get("area"),
                "reason": "zero decoded pixels",
            })
    data["annotations"] = kept
    data["_mask_sanitizer"] = {
        "backend": "pycocotools",
        "source_name": original.name,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "removed_annotations": removed,
    }
    return data, removed


def sanitize_dataset(root, apply=False):
    staged = []
    for split in ("train", "valid", "test"):
        path = _split_dir(root, split)
        data, removed = sanitize_split(path)
        staged.append((split, path, data, removed))
    for split, path, data, removed in staged:
        print(f"{split}: {len(data['images'])} images; {len(data['annotations'])} valid masks; {len(removed)} empty masks")
        for ann in removed:
            print(f"  remove annotation {ann['annotation_id']}: {ann['class']} — {ann['file_name']}; bbox={ann['bbox_xywh']}")
    if apply:
        for _, path, data, _ in staged:
            destination = path / CLEANED_ANNOTATIONS
            temp = destination.with_suffix(".tmp")
            temp.write_text(json.dumps(data, indent=2) + "\n")
            temp.replace(destination)
            print(f"Saved {destination}")
    else:
        print("Dry run only. Run with --apply to save derived annotation JSON files.")
    return {split: len(removed) for split, _, _, removed in staged}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--apply", action="store_true", help="Write derived files, never overwrite originals")
    args = p.parse_args()
    sanitize_dataset(args.dataset, args.apply)


if __name__ == "__main__":
    main()
