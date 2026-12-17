import unittest
import torch
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from model import LightweightMaskPredictor, count_parameters


class MaskPredictorTest(unittest.TestCase):
    def test_shape_and_parameters(self):
        torch.manual_seed(42)
        head = LightweightMaskPredictor(256, 128, 7)
        baseline = MaskRCNNPredictor(256, 256, 7)
        x = torch.randn(2, 256, 14, 14)
        logits = head(x)
        self.assertEqual(tuple(logits.shape), (2, 7, 28, 28))
        self.assertLess(count_parameters(head), count_parameters(baseline))
        self.assertTrue(torch.isfinite(logits).all())

    def test_gradients(self):
        head = LightweightMaskPredictor(256, 128, 7)
        logits = head(torch.randn(1, 256, 14, 14))
        loss = logits.square().mean()
        loss.backward()
        for parameter in head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertTrue(any(torch.count_nonzero(p.grad).item() > 0 for p in head.parameters()))
