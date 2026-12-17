import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import LabSegmentationDataset, collate_fn
from evaluate import coco_records, evaluate_records, require_coco, select_device
from model import build_model
from train import train_epoch, _save_atomic


class FakeMaskUtils:
    @staticmethod
    def encode(mask):
        assert mask.flags.f_contiguous and mask.dtype == np.uint8
        return {"size": list(mask.shape), "counts": b"fake-rle"}


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, images, targets):
        return {"loss": (self.weight - 1.0).square()}


class TrainingTest(unittest.TestCase):
    def test_step_and_checkpoint(self):
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        data = [(torch.zeros(3, 8, 8), {"labels": torch.tensor([1])})] * 2
        loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
        stats = train_epoch(model, loader, optimizer, select_device("cpu"), scaler)
        self.assertEqual(stats["images"], 2)
        self.assertLess(model.weight.item(), 2.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            _save_atomic({"model": model.state_dict(), "epoch": 1}, path)
            loaded = torch.load(path, weights_only=True)
            self.assertEqual(loaded["epoch"], 1)
            self.assertEqual(loaded["model"]["weight"].item(), model.weight.item())

    def test_exploding_loss_stops_before_update(self):
        model = TinyModel()
        with torch.no_grad():
            model.weight.fill_(1000.)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        data = [(torch.zeros(3, 8, 8), {"labels": torch.tensor([1])})]
        loader = DataLoader(data, batch_size=1, collate_fn=collate_fn)
        with self.assertRaisesRegex(FloatingPointError, "Exploding loss"):
            train_epoch(model, loader, optimizer, select_device("cpu"), scaler)
        self.assertEqual(model.weight.item(), 1000.)

    def test_record_conversion(self):
        pred = {"boxes": torch.tensor([[2., 3., 7., 9.]]),
                "labels": torch.tensor([2]), "scores": torch.tensor([0.9]),
                "masks": torch.ones(1, 1, 12, 12)}
        box, mask = coco_records(pred, 11, {2: 99}, FakeMaskUtils)
        self.assertEqual(box[0]["bbox"], [2., 3., 5., 6.])
        self.assertEqual(mask[0]["category_id"], 99)
        self.assertEqual(mask[0]["segmentation"]["counts"], "fake-rle")
        self.assertNotIn("bbox", mask[0])

    def test_pretrained_topology_reconstructed_without_download(self):
        model = build_model(7, "custom", pretrained=True, load_weights=False, image_size=128)
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, 7)
        norms = [m for m in model.modules() if type(m).__name__ == "FrozenBatchNorm2d"]
        self.assertTrue(norms and all(m.eps == 0 for m in norms))
        self.assertFalse(model.backbone.body.conv1.weight.requires_grad)
        self.assertTrue(model.backbone.body.layer4[0].conv1.weight.requires_grad)

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "pycocotools not installed")
    def test_perfect_coco_eval_and_empty_result(self):
        _, _, mask_utils = require_coco()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train"
            path.mkdir()
            Image.new("RGB", (32, 32), "white").save(path / "sample.png")
            original = np.zeros((32, 32), np.uint8)
            original[5:15, 5:15] = 1
            rle = mask_utils.encode(np.asfortranarray(original))
            rle["counts"] = rle["counts"].decode("ascii")
            coco = {"info": {}, "images": [{"id": 1, "file_name": "sample.png", "width": 32, "height": 32}],
                    "categories": [{"id": 5, "name": "Scoop"}, {"id": 7, "name": "Scale"}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 5, "iscrowd": 0,
                                     "area": 100, "bbox": [5, 5, 10, 10], "segmentation": rle}]}
            (path / "_annotations.coco.json").write_text(json.dumps(coco))
            dataset = LabSegmentationDataset(root, "train", mask_backend="coco")
            _, target = dataset[0]
            prediction = {"boxes": target["boxes"], "labels": target["labels"],
                          "scores": torch.tensor([0.99]), "masks": target["masks"].unsqueeze(1).float()}
            boxes, masks = coco_records(prediction, 1, dataset.label_to_coco_id, mask_utils)
            perfect = evaluate_records(dataset, [1], boxes, masks)
            self.assertAlmostEqual(perfect["segm"]["mAP"], 1.0)
            self.assertAlmostEqual(perfect["bbox"]["mAP"], 1.0)
            empty = evaluate_records(dataset, [1], [], [])
            self.assertEqual(empty["segm"]["mAP"], 0.0)
