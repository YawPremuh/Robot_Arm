import json
from pathlib import Path
import tempfile
import unittest
from audit_dataset import inspect, check_segmentation


def make_split(root, split, image_bytes):
    p = root / split
    p.mkdir()
    (p / "image.jpg").write_bytes(image_bytes)
    data = {
        "images": [{"id": 1, "file_name": "image.jpg", "width": 20, "height": 20}],
        "categories": [{"id": 5, "name": "weighboat"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 5,
                         "bbox": [1, 1, 5, 5],
                         "segmentation": [[1, 1, 6, 1, 6, 6, 1, 6]]}],
    }
    (p / "_annotations.coco.json").write_text(json.dumps(data))


class AuditTest(unittest.TestCase):
    def test_good_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_split(root, "train", b"first")
            make_split(root, "valid", b"second")
            make_split(root, "test", b"third")
            report = inspect(root)
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["splits"]["train"]["class_instances"]["weighboat"], 1)

    def test_cross_split_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_split(root, "train", b"same")
            make_split(root, "valid", b"same")
            report = inspect(root)
            self.assertEqual(len(report["cross_split_duplicates"]), 1)
            self.assertTrue(report["errors"])

    def test_degenerate_polygon(self):
        self.assertIsNotNone(check_segmentation([[1, 1, 2, 2, 3, 3]], 20, 20))

    def test_valid_uncompressed_rle(self):
        self.assertIsNone(check_segmentation({"size": [2, 2], "counts": [1, 2, 1]}, 2, 2))

    def test_invalid_rle(self):
        self.assertIsNotNone(check_segmentation({"size": [2, 2], "counts": [4]}, 2, 2))
