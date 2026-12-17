"""Check native C++ inference against Python ONNX Runtime on identical inputs.

Preprocessing and disk I/O are outside timed inference. No held-out test
images, camera connections or robot motion. Binary tensors use little-endian
float32/int64 on the target Apple Silicon or x86-64 host.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from benchmark import load_validation_images, stats
from validate_onnx import create_session
from export_onnx import OUTPUT_NAMES


def compare(pred, directory, atol, rtol):
    n = int((directory / "count.txt").read_text())
    expected_shapes = [(n, 4), (n,), (n,), (n, 1, 432, 432)]
    dtypes = ["<f4", "<i8", "<f4", "<f4"]
    suffixes = ["f32", "i64", "f32", "f32"]
    checks = {}
    for name, expected, shape, dtype, suffix in zip(
            OUTPUT_NAMES, pred, expected_shapes, dtypes, suffixes):
        got = np.fromfile(directory / f"{name}.{suffix}", dtype=dtype).reshape(shape)
        shapes_match = expected.shape == got.shape
        finite = bool(np.isfinite(got).all())
        if not shapes_match or not finite:
            checks[name] = {"passed": False, "python_shape": list(expected.shape),
                            "cpp_shape": list(got.shape), "finite": finite}
        elif name == "labels":
            checks[name] = {"passed": bool(np.array_equal(expected, got))}
        else:
            delta = np.abs(expected - got)
            checks[name] = {"passed": bool(np.allclose(expected, got, atol=atol, rtol=rtol)),
                            "max_abs_error": float(delta.max()) if delta.size else 0.0}
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("executable", type=Path)
    p.add_argument("--images", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.images < 1 or args.threads < 1 or args.repeats < 1 or args.atol < 0 or args.rtol < 0:
        p.error("Invalid count, thread count, or tolerance")
    all_images = load_validation_images(args.dataset)
    if args.images > len(all_images):
        p.error(f"Only {len(all_images)} validation images")
    indexes = np.linspace(0, len(all_images)-1, args.images, dtype=int)
    images = [np.ascontiguousarray(all_images[i].unsqueeze(0).numpy(), dtype="<f4") for i in indexes]
    if any(image.shape != (1, 3, 432, 432) for image in images):
        raise ValueError("Expected fixed RGB NCHW input at 432x432")
    with tempfile.TemporaryDirectory(prefix="lab_cpp_") as temp:
        root = Path(temp)
        inputs, outputs = root / "inputs", root / "outputs"
        inputs.mkdir()
        for i, image in enumerate(images):
            image.tofile(inputs / f"{i:04d}.f32")
        subprocess.run([str(args.executable.resolve()), str(args.model.resolve()),
                        str(inputs), str(outputs), str(args.threads), str(args.repeats)],
                       check=True)
        native = json.loads((outputs / "benchmark.json").read_text())
        session = create_session(args.model, args.threads, "all")
        checks = []
        for i, image in enumerate(images):
            pred = session.run(list(OUTPUT_NAMES), {"image": image})
            checks.append({"validation_index": int(indexes[i]),
                           "outputs": compare(pred, outputs / f"{i:04d}", args.atol, args.rtol)})
        for i in range(5):
            session.run(list(OUTPUT_NAMES), {"image": images[i % len(images)]})
        elapsed = []
        for _ in range(args.repeats):
            for image in images:
                start = time.perf_counter()
                session.run(list(OUTPUT_NAMES), {"image": image})
                elapsed.append(time.perf_counter() - start)
        passed = all(c["passed"] for row in checks for c in row["outputs"].values())
        result = {"images": len(images), "threads": args.threads, "repeats": args.repeats,
                  "atol": args.atol, "rtol": args.rtol,
                  "cpp_output_parity_passed": passed, "image_checks": checks,
                  "cpp_latency": native, "python_latency": stats(elapsed)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        if not passed:
            raise SystemExit("C++ tensor parity FAILED. Compare runtime builds and outputs before proceeding.")
        print("PASS — C++/Python tensor parity on the selected validation examples.")


if __name__ == "__main__":
    main()
