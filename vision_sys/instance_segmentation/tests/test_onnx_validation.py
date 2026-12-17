import copy
import unittest

from validate_onnx import accuracy_gates


class AccuracyGateTest(unittest.TestCase):
    def setUp(self):
        group = {"mAP": 0.6, "AP50": 0.9, "AP75": 0.65,
                 "per_class_AP": {"Test Tube": 0.4, "Reactor Funnel": None}}
        self.reference = {"bbox": copy.deepcopy(group), "segm": copy.deepcopy(group)}
        self.report = copy.deepcopy(self.reference)

    def test_improvement_fails_parity_but_passes_retention(self):
        self.report["segm"]["AP75"] += 0.03
        self.assertFalse(accuracy_gates(self.report, self.reference, 1, "parity")["accuracy_gate_passed"])
        result = accuracy_gates(self.report, self.reference, 1, "retention", 2)
        self.assertTrue(result["accuracy_gate_passed"])
        self.assertFalse(result["parity_passed"])
        self.assertIsNone(result["per_class_delta_vs_pytorch_pp"]["segm"]["Reactor Funnel"])

    def test_global_decrease_fails_retention(self):
        self.report["segm"]["mAP"] -= .02
        self.assertFalse(accuracy_gates(self.report, self.reference, 1, "retention")["accuracy_gate_passed"])

    def test_per_class_decrease_fails_class_gate(self):
        self.report["segm"]["per_class_AP"]["Test Tube"] -= .03
        result = accuracy_gates(self.report, self.reference, 1, "retention", 2)
        self.assertTrue(result["retention_passed"])
        self.assertFalse(result["accuracy_gate_passed"])


if __name__ == "__main__":
    unittest.main()
