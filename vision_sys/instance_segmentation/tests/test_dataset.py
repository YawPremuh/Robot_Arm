import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from torch.utils.data import DataLoader

from dataset import LabSegmentationDataset, build_class_mapping, collate_fn


def make_split(root, split, category_id):
    path = root / split
    path.mkdir()
    Image.new("RGB", (20, 20), "white").save(path / "sample.png")
    Image.new("RGB", (20, 20), "black").save(path / "empty.png")
    data = {
        "images": [{"id": 1, "file_name": "sample.png", "width": 20, "height": 20},
                   {"id": 2, "file_name": "empty.png", "width": 20, "height": 20}],
        "categories": [{"id": 0, "name": "unused"}, {"id": category_id, "name": "Scoop"}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": category_id,
                         "segmentation": [[2, 3, 7, 3, 7, 8, 2, 8]], "iscrowd": 0,
                         "bbox": [2, 3, 5, 5]}],
    }
    (path / "_annotations.coco.json").write_text(json.dumps(data))


class DatasetTest(unittest.TestCase):
    def test_split_labels_and_empty_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_split(root, "train", 9)
            make_split(root, "valid", 31)
            self.assertEqual(build_class_mapping(root), {"Scoop": 1})
            dataset = LabSegmentationDataset(root, "valid")
            self.assertEqual(dataset.num_classes, 2)
            self.assertEqual(dataset.label_to_coco_id, {1: 31})
            image, target = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 20, 20))
            self.assertEqual(target["labels"].tolist(), [1])
            self.assertEqual(target["boxes"].tolist(), [[2.0, 3.0, 8.0, 9.0]])
            self.assertEqual(tuple(target["masks"].shape), (1, 20, 20))
            _, empty = dataset[1]
            self.assertEqual(tuple(empty["boxes"].shape), (0, 4))
            self.assertEqual(tuple(empty["masks"].shape), (0, 20, 20))
            images, targets = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_fn)))
            self.assertEqual(len(images), 2)
            self.assertEqual([len(t["labels"]) for t in targets], [1, 0])
