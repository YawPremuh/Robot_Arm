"""COCO box and mask AP evaluation. Test data is used only for final reporting."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LabSegmentationDataset, _annotations, collate_fn
from model import build_model


def select_device(requested):
    if requested == "auto":
        # CUDA is selected automatically; MPS is opt-in after a smoke test.
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but not available in this PyTorch environment")
    return torch.device(requested)


def require_coco():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        from pycocotools import mask as mask_utils
    except ImportError as exc:
        raise RuntimeError("COCO evaluation requires pycocotools. Install with: python -m pip install pycocotools") from exc
    return COCO, COCOeval, mask_utils


def coco_records(prediction, image_id, label_to_coco_id, mask_utils):
    """Convert model outputs to separate COCO bbox and segmentation records."""
    labels = prediction["labels"].detach().cpu().tolist()
    scores = prediction["scores"].detach().cpu().tolist()
    boxes = prediction["boxes"].detach().cpu().tolist()
    masks = prediction["masks"].detach().cpu().numpy()
    bbox_records, mask_records = [], []
    for label, score, box, mask in zip(labels, scores, boxes, masks):
        if label not in label_to_coco_id:
            raise ValueError(f"Unknown prediction label: {label}")
        if not np.isfinite(score) or not all(np.isfinite(box)):
            raise ValueError("Non-finite model prediction")
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        common = {"image_id": int(image_id), "category_id": label_to_coco_id[label], "score": float(score)}
        bbox_records.append({**common, "bbox": [x1, y1, x2 - x1, y2 - y1]})
        binary = np.asfortranarray((mask[0] >= 0.5).astype(np.uint8))
        rle = mask_utils.encode(binary)
        if isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("ascii")
        # No bbox field here: COCO should use the mask area for segmentation.
        mask_records.append({**common, "segmentation": rle})
    return bbox_records, mask_records


def _metric(value):
    value = float(value)
    return value if np.isfinite(value) and value >= 0 else None


def evaluate_records(dataset, image_ids, bbox_records, mask_records):
    COCO, COCOeval, _ = require_coco()
    gt = COCO()
    gt.dataset = deepcopy(_annotations(dataset.directory))
    gt.dataset.setdefault("info", {})
    gt.createIndex()
    cats = sorted(dataset.label_to_coco_id.values())
    id_to_name = {cid: dataset.id_to_name[label] for label, cid in dataset.label_to_coco_id.items()}
    output = {}
    for kind, records in (("bbox", bbox_records), ("segm", mask_records)):
        if records:
            predicted = gt.loadRes(deepcopy(records))
        else:
            # loadRes([]) is unsupported in some pycocotools versions.
            predicted = COCO()
            predicted.dataset = {k: deepcopy(gt.dataset[k]) for k in ("images", "categories", "info")}
            predicted.dataset["annotations"] = []
            predicted.createIndex()
        evaluator = COCOeval(gt, predicted, iouType=kind)
        evaluator.params.imgIds = sorted(set(image_ids))
        evaluator.params.catIds = cats
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        stats = evaluator.stats
        # precision axes: IoU, recall, category, area range, max detections.
        precision = evaluator.eval["precision"]
        per_class = {}
        for index, cat_id in enumerate(evaluator.params.catIds):
            values = precision[:, :, index, 0, -1]
            valid = values[values >= 0]
            per_class[id_to_name[cat_id]] = float(valid.mean()) if valid.size else None
        output[kind] = {
            "mAP": _metric(stats[0]), "AP50": _metric(stats[1]),
            "AP75": _metric(stats[2]), "AR100": _metric(stats[8]),
            "per_class_AP": per_class
        }
    return output


@torch.inference_mode()
def evaluate_model(model, loader, dataset, device):
    _, _, masks = require_coco()
    model.eval()
    bbox_records, mask_records, ids = [], [], []
    start = time.perf_counter()
    for images, targets in loader:
        predictions = model([image.to(device) for image in images])
        for pred, target in zip(predictions, targets):
            image_id = int(target["image_id"])
            b, m = coco_records(pred, image_id, dataset.label_to_coco_id, masks)
            bbox_records.extend(b)
            mask_records.extend(m)
            ids.append(image_id)
    elapsed = time.perf_counter() - start
    report = evaluate_records(dataset, ids, bbox_records, mask_records)
    report["images"] = len(ids)
    report["evaluation_inference_seconds"] = elapsed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require_coco()
    try:
        device = select_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    dataset = LabSegmentationDataset(args.dataset, args.split, checkpoint["class_mapping"], config["mask_backend"])
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn)
    model = build_model(dataset.num_classes, config["variant"],
                        pretrained=config["pretrained"], image_size=config["image_size"],
                        trainable_backbone_layers=config["backbone_layers"], load_weights=False)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate_model(model.to(device), loader, dataset, device)
    print(json.dumps(metrics, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
