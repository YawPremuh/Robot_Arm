import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from dataset import CLEANED_ANNOTATIONS, _annotations
from sanitize_coco import sanitize_dataset

@unittest.skipUnless(importlib.util.find_spec("pycocotools"), "pycocotools not installed")
class SanitizerTest(unittest.TestCase):
    def test_removes_zero_pixel_masks_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "valid", "test"):
                directory = root / split
                directory.mkdir()
                data = {
                    "images": [{"id": 1, "file_name": "example.jpg", "width": 20, "height": 20}],
                    "categories": [{"id": 1, "name": "Scoop"}],
                    "annotations": [
                        {"id": 10, "image_id": 1, "category_id": 1, "segmentation": [[2, 2, 8, 2, 8, 8, 2, 8]], "bbox": [2, 2, 6, 6]},
                        {"id": 11, "image_id": 1, "category_id": 1, "segmentation": [[2.51, 3.51, 2.52, 3.51, 2.52, 3.52, 2.51, 3.52]], "bbox": [2.51, 3.51, 0.01, 0.01]},
                    ],
                }
                source = directory / "_annotations.coco.json"
                source.write_text(json.dumps(data))
            original = (root / "train" / "_annotations.coco.json").read_bytes()
            self.assertEqual(sanitize_dataset(root, apply=False), {"train": 1, "valid": 1, "test": 1})
            self.assertFalse((root / "train" / CLEANED_ANNOTATIONS).exists())
            self.assertEqual(sanitize_dataset(root, apply=True), {"train": 1, "valid": 1, "test": 1})
            self.assertEqual((root / "train" / "_annotations.coco.json").read_bytes(), original)
            self.assertEqual([a["id"] for a in _annotations(root / "train")["annotations"]], [10])
            self.assertEqual(len(_annotations(root / "train")["images"]), 1)
            (root / "train" / "_annotations.coco.json").write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Stale cleaned annotations"):
                _annotations(root / "train")
