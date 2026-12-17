"""Selective static INT8 QDQ quantization, using training images only.

The FP32 ONNX model and its metadata are never overwritten. The default
scope is ResNet-50/FPN convolution weights and activations, with FP32
detection and mask heads. Evaluate the resulting mixed-precision graph
on validation data before deployment.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from dataset import _annotations, _split_dir
from validate_onnx import create_session, predict


def choose_training_images(root, count, seed):
    directory = _split_dir(root, "train")
    data = _annotations(directory)
    groups = defaultdict(list)
    for entry in sorted(data["images"], key=lambda e: e["file_name"]):
        # Roboflow export names share the source prefix before .rf.
        groups[entry["file_name"].split(".rf.")[0]].append(entry)
    rng = random.Random(seed)
    source_names = sorted(groups)
    if not 1 <= count <= len(source_names):
        raise ValueError(f"Choose 1 to {len(source_names)} distinct training sources")
    return directory, [rng.choice(groups[key]) for key in rng.sample(source_names, count)]


def image_tensor(directory, name, shape):
    file = directory / name
    if not file.is_file():
        file = directory / "images" / name
    with Image.open(file) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.float32)
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None] / np.float32(255))
    if list(x.shape) != shape:
        raise ValueError(f"{name}: input shape {x.shape} differs from export {shape}")
    return x


class TrainingReader(CalibrationDataReader):
    def __init__(self, directory, entries, shape, input_name):
        self.directory = directory
        self.entries = entries
        self.shape = shape
        self.input_name = input_name
        self.rewind()

    def __len__(self):
        return len(self.entries)

    def set_range(self, start_index, end_index):
        if not 0 <= start_index <= end_index <= len(self.entries):
            raise ValueError("Invalid calibration range")
        self.index, self.end_index = start_index, end_index

    def rewind(self):
        self.set_range(0, len(self.entries))

    def get_next(self):
        if self.index == self.end_index:
            return None
        entry = self.entries[self.index]
        self.index += 1
        print(f"  calibrating {self.index}/{len(self.entries)}", flush=True)
        return {self.input_name: image_tensor(self.directory, entry["file_name"], self.shape)}



def child_graphs(node):
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            yield attr.g
        elif attr.type == onnx.AttributeProto.GRAPHS:
            yield from attr.graphs


def declared_values(graph):
    return ({v.name for v in graph.input} | {t.name for t in graph.initializer}
            | {t.values.name for t in graph.sparse_initializer})


def captured_values(graph):
    """Values used inside a subgraph but defined by an enclosing graph."""
    local = declared_values(graph) | {o for n in graph.node for o in n.output if o}
    used = {v.name for v in graph.output}
    for node in graph.node:
        used.update(x for x in node.input if x)
        for child in child_graphs(node):
            used.update(captured_values(child))
    return used - local


def sort_with_captures(graph):
    """Stable topological sort, accounting for Loop/If implicit captures.

    Some ORT QDQ graph rewrites order nodes by explicit inputs only,
    putting a Loop before a value read by its body. Reorder dependencies,
    without changing nodes/weights or the mask algorithm.
    """
    available = declared_values(graph) | captured_values(graph)
    remaining = []
    for node in graph.node:
        deps = {x for x in node.input if x}
        for child in child_graphs(node):
            sort_with_captures(child)
            deps.update(captured_values(child))
        remaining.append((node, deps))
    ordered = []
    while remaining:
        pending = []
        for node, deps in remaining:
            if deps <= available:
                ordered.append(node)
                available.update(x for x in node.output if x)
            else:
                pending.append((node, deps))
        if len(pending) == len(remaining):
            raise ValueError(f"Unresolved graph dependency: {pending[0][0].name}: "
                             f"{pending[0][1] - available}")
        remaining = pending
    del graph.node[:]
    graph.node.extend(ordered)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("fp32_model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--calibration-images", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scope", choices=("backbone", "backbone-body", "backbone-box-fc"), default="backbone")
    args = p.parse_args()
    out_meta = args.output.with_suffix(".metadata.json")
    if args.output.suffix != ".onnx" or args.output.exists() or out_meta.exists():
        p.error("Output must be a new .onnx path with no existing metadata")
    meta = json.loads(args.fp32_model.with_suffix(".metadata.json").read_text())
    if meta.get("precision") != "fp32":
        p.error("Input must be the original FP32 ONNX export")
    if args.fp32_model.resolve() == args.output.resolve():
        p.error("Cannot overwrite FP32 input")
    root, entries = choose_training_images(args.dataset, args.calibration_images, args.seed)
    reader = TrainingReader(root, entries, meta["input_shape"], meta["input_name"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve names by skipping graph fusion during preprocessing; the
    # inference runtime will optimize the resulting QDQ graph separately.
    ort.set_default_logger_severity(3)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="quantize_", dir=args.output.parent) as tmp:
        tmp = Path(tmp)
        prepared = tmp / "prepared.onnx"
        quantized = tmp / "quantized.onnx"
        print("Preparing ONNX shapes (no graph fusion)...", flush=True)
        quant_pre_process(args.fp32_model, prepared, skip_optimization=True,
                          skip_symbolic_shape=True)
        graph = onnx.load(prepared)
        prefix = "/model/backbone/body/" if args.scope == "backbone-body" else "/model/backbone/"
        nodes = [n.name for n in graph.graph.node
                 if n.op_type == "Conv" and n.name.startswith(prefix)]
        op_types = ["Conv"]
        if args.scope == "backbone-box-fc":
            nodes += [n.name for n in graph.graph.node
                      if n.op_type == "Gemm" and n.name.startswith("/model/roi_heads/box_head/")]
            op_types.append("Gemm")
        if not nodes:
            raise RuntimeError("No matching backbone convolutions; inspect export graph names")
        del graph
        print(f"Quantizing {len(nodes)} selected nodes; {len(entries)} distinct training sources.", flush=True)
        quantize_static(prepared, quantized, reader,
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=True, op_types_to_quantize=op_types,
                        nodes_to_quantize=nodes,
                        calibrate_method=CalibrationMethod.MinMax,
                        calibration_providers=["CPUExecutionProvider"],
                        extra_options={"CalibStridedMinMax": math.gcd(len(entries), 4)})
        checked = onnx.load(quantized)
        sort_with_captures(checked.graph)
        onnx.save(checked, quantized)
        onnx.checker.check_model(str(quantized))
        int8_weights = sum(t.data_type == onnx.TensorProto.INT8 for t in checked.graph.initializer)
        qdq_nodes = sum(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in checked.graph.node)
        del checked
        if not int8_weights or not qdq_nodes:
            raise RuntimeError("Graph contains no INT8 initializers or QDQ operators")
        print("Checking inference tensor interface with one training image...", flush=True)
        session = create_session(quantized, 4, "all")
        x = image_tensor(root, entries[0]["file_name"], meta["input_shape"])
        pred = predict(session, x)
        print(f"Inference interface PASS: {len(pred['labels'])} detections", flush=True)
        del session
        quantized.replace(args.output)
    with args.fp32_model.open("rb") as f:
        source_hash = hashlib.file_digest(f, "sha256").hexdigest()
    meta.update({
        "precision": "mixed-int8-fp32",
        "quantization": {
            "scope": args.scope, "format": "QDQ", "activation": "int8",
            "weight": "int8", "per_channel": True, "method": "MinMax",
            "calibration_split": "train", "calibration_images": len(entries),
            "seed": args.seed, "calibration_image_ids": [e["id"] for e in entries],
            "target_nodes": nodes, "int8_initializers": int8_weights,
            "qdq_nodes": qdq_nodes, "source_onnx_sha256": source_hash,
            "onnxruntime_version": ort.__version__,
        },
        "onnx_bytes": args.output.stat().st_size,
    })
    out_meta.write_text(json.dumps(meta, indent=2) + "\n")
    before, after = args.fp32_model.stat().st_size, args.output.stat().st_size
    print(f"FP32: {before/1e6:.2f} MB; mixed INT8: {after/1e6:.2f} MB; "
          f"reduction {(1-after/before)*100:.2f}%")
    print(f"Completed in {time.perf_counter()-t0:.1f}s: {args.output}")
    print("PASS — conversion and one-image smoke test only; run validation before deployment.")


if __name__ == "__main__":
    main()
