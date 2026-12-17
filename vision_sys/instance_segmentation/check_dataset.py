"""Decode a sample or all images and save labeled mask previews."""
import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from dataset import LabSegmentationDataset, build_class_mapping, collate_fn

COLORS = [(242, 114, 69), (95, 189, 230), (243, 205, 65),
          (105, 208, 120), (177, 126, 235), (248, 112, 158)]


def validate(image, target):
    n = len(target["labels"])
    assert image.dtype == torch.float32 and image.ndim == 3 and image.shape[0] == 3
    assert 0 <= float(image.min()) <= float(image.max()) <= 1
    assert target["boxes"].shape == (n, 4)
    assert target["labels"].dtype == torch.int64
    assert target["masks"].dtype == torch.uint8
    assert target["masks"].shape == (n, *image.shape[-2:])
    assert target["area"].shape == target["iscrowd"].shape == (n,)
    assert (target["labels"] > 0).all()
    if n:
        assert (target["boxes"][:, 2:] > target["boxes"][:, :2]).all()
        assert (target["area"] > 0).all()


def draw_preview(image, target, classes):
    base = image.mul(255).round().byte().permute(1, 2, 0).numpy().copy()
    for label, mask in zip(target["labels"].tolist(), target["masks"].numpy()):
        color = np.array(COLORS[(label - 1) % len(COLORS)])
        selected = mask > 0
        base[selected] = (0.55 * base[selected] + 0.45 * color).astype(np.uint8)
    canvas = Image.fromarray(base)
    draw = ImageDraw.Draw(canvas)
    for label, box in zip(target["labels"].tolist(), target["boxes"].tolist()):
        color = COLORS[(label - 1) % len(COLORS)]
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=2)
        text = classes[label]
        l, t, r, b = draw.textbbox((0, 0), text)
        y = max(0, y1 - 16)
        draw.rectangle((x1, y, min(canvas.width - 1, x1 + r - l + 6), y + 15), fill=color)
        draw.text((x1 + 3, y + 1), text, fill="black")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="train")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--check-all", action="store_true", help="Decode and validate every image")
    parser.add_argument("--output", type=Path, default=Path("previews"))
    parser.add_argument("--mask-backend", choices=("pillow", "coco"), default="pillow")
    args = parser.parse_args()
    labels = build_class_mapping(args.dataset)
    print("Class labels:", {0: "__background__", **{v: k for k, v in labels.items()}})
    print("Mask backend:", args.mask_backend)
    splits = ("train", "valid", "test") if args.split == "all" else (args.split,)
    rng = random.Random(42)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in splits:
        data = LabSegmentationDataset(args.dataset, split, labels, args.mask_backend)
        if len(data) == 0:
            raise ValueError(f"{split} is empty")
        preview_indices = rng.sample(range(len(data)), min(args.samples, len(data)))
        indices = range(len(data)) if args.check_all else preview_indices
        classes = Counter()
        for ix in indices:
            image, target = data[ix]
            validate(image, target)
            classes.update(target["labels"].tolist())
        loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        images, targets = next(iter(loader))
        print(f"\n{split}: {len(data)} images; validated {len(indices)}")
        print(f"  Batch: {len(images)} images")
        print(f"  First image: {tuple(images[0].shape)}, {images[0].dtype}")
        print(f"  First target masks: {tuple(targets[0]['masks'].shape)}")
        print(f"  First target boxes: {tuple(targets[0]['boxes'].shape)}")
        print(f"  Decoded instances: {sum(classes.values())}")
        for ix in preview_indices:
            image, target = data[ix]
            preview = draw_preview(image, target, data.id_to_name)
            preview.save(args.output / f"{split}_{ix:04d}.png")
    print(f"\nSaved mask previews in {args.output.resolve()}")


if __name__ == "__main__":
    main()
