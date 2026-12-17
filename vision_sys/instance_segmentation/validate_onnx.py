"""Evaluate ONNX Runtime predictions on the validation split only.

Measures COCO accuracy, then warmed single-image CPU latency. Compares with
the reference PyTorch validation history; never uses the held-out test set.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmark import stats
from dataset import LabSegmentationDataset
from evaluate import coco_records, evaluate_records, require_coco
from export_onnx import OUTPUT_NAMES


def create_session(path, threads, level):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install onnxruntime: python -m pip install onnxruntime") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[level]
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def predict(session, image):
    results = session.run(list(OUTPUT_NAMES), {"image": image})
    pred = dict(zip(OUTPUT_NAMES, results))
    n = len(pred["labels"])
    if pred["boxes"].shape != (n, 4) or pred["scores"].shape != (n,) or pred["masks"].shape != (n, 1, *image.shape[-2:]):
        raise ValueError(f"Unexpected ONNX output shapes: {[x.shape for x in results]}")
    if not all(np.isfinite(v).all() for v in results):
        raise ValueError("Non-finite ONNX prediction")
    return {name: torch.from_numpy(array) for name, array in pred.items()}



def accuracy_gates(report, reference, tolerance_pp, gate_mode="parity",
                   class_tolerance_pp=None):
    """Keep strict equivalence separate from one-sided accuracy retention."""
    deltas = {}
    class_deltas = {}
    for kind in ("bbox", "segm"):
        for key in ("mAP", "AP50", "AP75"):
            a, b = report[kind][key], reference[kind][key]
            if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"Missing or non-finite metric {kind}.{key}")
            deltas[f"{kind}.{key}_pp"] = (a - b) * 100
        classes = reference[kind]["per_class_AP"]
        observed = report[kind]["per_class_AP"]
        if classes.keys() != observed.keys():
            raise ValueError(f"Class mismatch in {kind} evaluation")
        class_deltas[kind] = {}
        for name, b in classes.items():
            a = observed[name]
            if a is None and b is None:
                class_deltas[kind][name] = None
            elif a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"Missing or non-finite per-class AP for {kind}.{name}")
            else:
                class_deltas[kind][name] = (a - b) * 100
    parity_passed = all(abs(d) <= tolerance_pp for d in deltas.values())
    retention_passed = all(d >= -tolerance_pp for d in deltas.values())
    class_passed = None if class_tolerance_pp is None else all(
        d >= -class_tolerance_pp for group in class_deltas.values()
        for d in group.values() if d is not None)
    selected = parity_passed if gate_mode == "parity" else retention_passed
    return {
        "delta_vs_pytorch_validation_pp": deltas,
        "per_class_delta_vs_pytorch_pp": class_deltas,
        "parity_tolerance_pp": tolerance_pp,
        "parity_passed": parity_passed,
        "retention_passed": retention_passed,
        "class_tolerance_pp": class_tolerance_pp,
        "class_gate_passed": class_passed,
        "gate_mode": gate_mode,
        "accuracy_gate_passed": selected and class_passed is not False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("onnx_model", type=Path)
    p.add_argument("--reference-history", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--graph-opt", choices=("disabled", "basic", "extended", "all"), default="all")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--tolerance-pp", type=float, default=0.5,
                   help="Maximum change for parity, or maximum decrease for retention (pp)")
    p.add_argument("--gate-mode", choices=("parity", "retention"), default="parity",
                   help="Strict two-sided parity for FP32; one-sided retention for INT8")
    p.add_argument("--class-tolerance-pp", type=float, default=None,
                   help="Optional maximum per-class AP decrease (pp) for classes present in validation")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (args.threads < 1 or args.repeats < 1 or args.warmup < 0
        or not math.isfinite(args.tolerance_pp) or args.tolerance_pp < 0
        or (args.class_tolerance_pp is not None and
            (not math.isfinite(args.class_tolerance_pp) or args.class_tolerance_pp < 0))):
        p.error("invalid thread, repeat, warmup or tolerance value")
    _, _, mask_utils = require_coco()
    metadata = json.loads(args.onnx_model.with_suffix(".metadata.json").read_text())
    reference_config_path = args.reference_history.parent / "config.json"
    if reference_config_path.is_file():
        reference_config = json.loads(reference_config_path.read_text())["config"]
        if reference_config["variant"] != metadata["variant"]:
            raise ValueError("Reference history belongs to a different variant")
    history = json.loads(args.reference_history.read_text())
    reference = next(item["validation"] for item in history if item["epoch"] == metadata["epoch"])
    data = LabSegmentationDataset(args.dataset, "valid", metadata["class_mapping"], "coco")
    torch.set_num_threads(args.threads)
    session = create_session(args.onnx_model, args.threads, args.graph_opt)
    bboxes, masks, ids, images = [], [], [], []
    for image, target in data:
        image_np = np.ascontiguousarray(image.unsqueeze(0).numpy(), dtype=np.float32)
        if list(image_np.shape) != metadata["input_shape"]:
            raise ValueError(f"Validation image is not at fixed input size: {image_np.shape}")
        pred = predict(session, image_np)
        image_id = int(target["image_id"])
        b, m = coco_records(pred, image_id, data.label_to_coco_id, mask_utils)
        bboxes.extend(b)
        masks.extend(m)
        ids.append(image_id)
        images.append(image_np)
    report = evaluate_records(data, ids, bboxes, masks)
    gates = accuracy_gates(report, reference, args.tolerance_pp, args.gate_mode,
                           args.class_tolerance_pp)

    # Repeat the benchmark's warmed, preloaded, batch-one CPU protocol.
    for index in range(args.warmup):
        session.run(list(OUTPUT_NAMES), {"image": images[index % len(images)]})
    durations = []
    for repeat in range(args.repeats):
        for image in images:
            start = time.perf_counter()
            session.run(list(OUTPUT_NAMES), {"image": image})
            durations.append(time.perf_counter() - start)
        print(f"  completed latency pass {repeat+1}/{args.repeats}", flush=True)
    result = {
        "variant": metadata["variant"], "epoch": metadata["epoch"], "split": "valid",
        "precision": metadata.get("precision", "fp32"),
        "runtime": "onnxruntime", "device": "cpu", "threads": args.threads,
        "graph_optimization": args.graph_opt, "model_bytes": args.onnx_model.stat().st_size,
        "images": len(images), "metrics": report, **gates,
        "latency": stats(durations),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not gates["accuracy_gate_passed"]:
        raise SystemExit(f"Validation {args.gate_mode} gate FAILED: investigate before deployment.")
    print(f"PASS — validation {args.gate_mode} gate satisfied (not a deployment safety certification).")


if __name__ == "__main__":
    main()
