"""Export a trained Mask R-CNN checkpoint to fixed-size, batch-one FP32 ONNX.

The number of detections is dynamic. A real validation image is used only for
tracing, not for training. No test images or labels are used for export.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from benchmark import load_validation_images
from model import build_model

OUTPUT_NAMES = ("boxes", "labels", "scores", "masks")


class ONNXDetector(nn.Module):
    """Wrap torchvision's list-of-images / dict interface in tensor I/O."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model([image[0]])[0]
        return tuple(out[name] for name in OUTPUT_NAMES)


def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    class_mapping = checkpoint["class_mapping"]
    model = build_model(len(class_mapping) + 1, config["variant"],
                        pretrained=config["pretrained"], image_size=config["image_size"],
                        trainable_backbone_layers=config["backbone_layers"], load_weights=False)
    model.load_state_dict(checkpoint["model"])
    wrapper = ONNXDetector(model.eval()).eval()
    with checkpoint_path.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    info = {
        "variant": config["variant"], "epoch": checkpoint["epoch"],
        "class_mapping": class_mapping, "input_size": config["image_size"],
        "checkpoint_sha256": checkpoint_sha256,
        "input_name": "image", "input_shape": [1, 3, config["image_size"], config["image_size"]],
        "input_dtype": "float32", "input_color": "RGB", "input_range": [0.0, 1.0],
        "output_names": list(OUTPUT_NAMES), "precision": "fp32",
        "torch_version": str(torch.__version__),
    }
    return wrapper, info


def verify_pytorch_output(out, image_size):
    boxes, labels, scores, masks = out
    n = labels.shape[0]
    assert boxes.shape == (n, 4) and scores.shape == (n,)
    assert masks.shape == (n, 1, image_size, image_size)
    assert labels.dtype == torch.int64
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("model.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check-pytorch", action="store_true", help="Only check tensor I/O; do not export")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.check_pytorch:
        try:
            import onnx
        except ImportError as exc:
            raise SystemExit("Install ONNX first: python -m pip install onnx onnxruntime") from exc
        if args.output.exists():
            parser.error(f"{args.output} already exists; choose a new file")
    model, info = load_checkpoint(args.checkpoint)
    images = load_validation_images(args.dataset)
    if not images:
        raise ValueError("Validation images are required")
    example = images[0].unsqueeze(0)
    if list(example.shape) != info["input_shape"]:
        raise ValueError("Export expects a validation image at the trained fixed input size")
    with torch.no_grad():
        prediction = model(example)
    n = verify_pytorch_output(prediction, info["input_size"])
    print(f"PyTorch tensor interface OK: {n} detections, masks {tuple(prediction[3].shape)}", flush=True)
    if args.check_pytorch:
        print("PASS — PyTorch tensor interface only, no ONNX export attempted.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.stem}.tmp.onnx")
    info["opset"] = args.opset
    print(f"Exporting fixed batch-one model to {args.output}...", flush=True)
    try:
        with torch.no_grad():
            torch.onnx.export(
                model, (example,), str(temporary),
                input_names=["image"], output_names=list(OUTPUT_NAMES),
                dynamic_axes={key: {0: "num_detections"} for key in OUTPUT_NAMES},
                opset_version=args.opset, dynamo=False, do_constant_folding=True,
                external_data=False,
            )
        onnx.checker.check_model(str(temporary))
        temporary.replace(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    info["onnx_bytes"] = args.output.stat().st_size
    metadata = args.output.with_suffix(".metadata.json")
    metadata.write_text(json.dumps(info, indent=2) + "\n")
    print(f"ONNX checker PASS: {args.output}; {info['onnx_bytes']/1e6:.2f} MB")
    print(f"Metadata: {metadata}")
    print("Next: run validate_onnx.py. Export alone does not establish numerical parity.")


if __name__ == "__main__":
    main()
