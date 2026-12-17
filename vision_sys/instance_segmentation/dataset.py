"""A PyTorch Dataset for COCO-format instance segmentation."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

SPLITS = {"train": ("train",), "valid": ("valid", "val", "validation"), "test": ("test",)}


def _split_dir(root, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    for alias in SPLITS[split]:
        path = Path(root) / alias
        if path.is_dir():
            return path
    raise FileNotFoundError(f"{split} directory not found under {root}")


CLEANED_ANNOTATIONS = "_annotations.cleaned.coco.json"


def _original_annotation_path(path):
    path = Path(path)
    preferred = path / "_annotations.coco.json"
    if preferred.is_file():
        return preferred
    choices = sorted(p for p in path.glob("*.json") if p.name != CLEANED_ANNOTATIONS)
    if len(choices) != 1:
        raise FileNotFoundError(f"Expected one original COCO JSON in {path}")
    return choices[0]


def _annotations(path):
    """Prefer derived annotations, but refuse stale data after source edits."""
    path = Path(path)
    original = _original_annotation_path(path)
    cleaned = path / CLEANED_ANNOTATIONS
    if not cleaned.is_file():
        return json.loads(original.read_text())
    data = json.loads(cleaned.read_text())
    meta = data.get("_mask_sanitizer", {})
    actual_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    if meta.get("source_name") != original.name or meta.get("source_sha256") != actual_hash:
        raise ValueError(f"Stale cleaned annotations in {path}. Rerun sanitize_coco.py --apply.")
    return data


def build_class_mapping(root):
    """Use classes actually annotated in training. Label 0 is background."""
    data = _annotations(_split_dir(root, "train"))
    used = {ann["category_id"] for ann in data["annotations"]}
    categories = sorted(data["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in categories if c["id"] in used]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected unique, annotated training class names")
    if used != {c["id"] for c in categories if c["id"] in used}:
        raise ValueError("Training annotations reference unknown categories")
    return {name: i + 1 for i, name in enumerate(names)}


def decode_mask(segmentation, height, width, backend="pillow"):
    """Rasterize one instance into an HxW uint8 binary mask.

    Pillow is a polygon-only preview/training adapter. Use backend='coco'
    (requires pycocotools) for standard COCO polygon and RLE decoding.
    """
    if backend == "pillow":
        if not isinstance(segmentation, list):
            raise ValueError("RLE masks require --mask-backend coco")
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for polygon in segmentation:
            if len(polygon) < 6 or len(polygon) % 2:
                raise ValueError("Invalid segmentation polygon")
            draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=1)
        result = np.array(canvas, dtype=np.uint8)
    elif backend == "coco":
        try:
            from pycocotools import mask as mask_utils
        except ImportError as exc:
            raise ImportError("Install pycocotools to use the COCO backend") from exc
        if isinstance(segmentation, list):
            encoded = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
        elif isinstance(segmentation, dict):
            if isinstance(segmentation["counts"], list):
                encoded = mask_utils.frPyObjects(segmentation, height, width)
            else:
                encoded = dict(segmentation)
                if isinstance(encoded["counts"], str):
                    encoded["counts"] = encoded["counts"].encode("ascii")
        else:
            raise ValueError("Invalid COCO segmentation")
        result = np.asarray(mask_utils.decode(encoded), dtype=np.uint8)
    else:
        raise ValueError(f"Unknown mask backend: {backend}")
    if result.ndim != 2 or result.shape != (height, width):
        raise ValueError(f"Mask dimensions {result.shape} do not match image")
    return (result > 0).astype(np.uint8)


class LabSegmentationDataset(Dataset):
    """Return (image, target) pairs compatible with torchvision Mask R-CNN."""

    def __init__(self, root, split="train", class_mapping=None, mask_backend="pillow"):
        self.directory = _split_dir(root, split)
        self.mask_backend = mask_backend
        self.class_mapping = dict(class_mapping if class_mapping is not None else build_class_mapping(root))
        if sorted(self.class_mapping.values()) != list(range(1, len(self.class_mapping) + 1)):
            raise ValueError("Foreground labels must be consecutive starting at 1")
        self.id_to_name = {0: "__background__", **{i: name for name, i in self.class_mapping.items()}}
        data = _annotations(self.directory)
        self.images = list(data["images"])
        categories = {c["id"]: c["name"] for c in data["categories"]}
        self.label_to_coco_id = {self.class_mapping[name]: cid for cid, name in categories.items() if name in self.class_mapping}
        self.annotations_by_image = defaultdict(list)
        image_ids = {image["id"] for image in self.images}
        for ann in data["annotations"]:
            name = categories[ann["category_id"]]
            if name not in self.class_mapping:
                raise ValueError(f"{split} contains class {name!r} absent from training")
            if ann["image_id"] not in image_ids:
                raise ValueError(f"Annotation {ann['id']} has unknown image ID")
            self.annotations_by_image[ann["image_id"]].append((ann, self.class_mapping[name]))

    @property
    def num_classes(self):
        """Mask R-CNN class count, including background."""
        return len(self.class_mapping) + 1

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        name = info["file_name"]
        path = self.directory / name
        if not path.is_file():
            path = self.directory / "images" / name
        with Image.open(path) as source:
            rgb = source.convert("RGB")
            width, height = rgb.size
            if (width, height) != (info["width"], info["height"]):
                raise ValueError(f"{name}: decoded image size differs from COCO metadata")
            image_array = np.array(rgb, dtype=np.uint8)

        # HWC pixels -> CHW float tensor in [0, 1].
        image = torch.from_numpy(image_array).permute(2, 0, 1).contiguous().float().div_(255)

        masks, labels, boxes, areas, crowds = [], [], [], [], []
        for ann, label in self.annotations_by_image[info["id"]]:
            mask = decode_mask(ann["segmentation"], height, width, self.mask_backend)
            ys, xs = np.where(mask)
            if not len(xs):
                raise ValueError(f"{name}: annotation {ann['id']} decodes to an empty mask")
            # xyxy format; upper bound is exclusive.
            box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            masks.append(mask)
            labels.append(label)
            boxes.append(box)
            areas.append(float(mask.sum()))
            crowds.append(int(ann.get("iscrowd", 0)))

        mask_array = np.stack(masks) if masks else np.zeros((0, height, width), dtype=np.uint8)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": torch.from_numpy(mask_array),
            "image_id": torch.tensor(info["id"], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(crowds, dtype=torch.int64),
        }
        return image, target


def collate_fn(batch):
    """Images can share dimensions, but instance counts vary."""
    images, targets = zip(*batch)
    return list(images), list(targets)
