"""Benchmark checkpoint inference on validation images without using test labels.

Run each checkpoint in a separate process for an independent peak-RSS reading.
Latency includes the model's own preprocessing, detection, masks and postprocessing;
disk I/O, checkpoint loading, external image decoding and mask visualization are excluded.
"""
import argparse
import json
from pathlib import Path
import resource
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch

from dataset import _annotations, _split_dir
from evaluate import select_device
from model import build_model, count_parameters


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def stats(times):
    return {"count": len(times), "mean_ms": float(statistics.mean(times)*1000),
            "p50_ms": float(np.percentile(times, 50)*1000),
            "p95_ms": float(np.percentile(times, 95)*1000),
            "throughput_images_per_second": float(1/statistics.mean(times))}


def peak_rss_mb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes, Linux reports KiB.
    return value / (1024**2 if sys.platform == "darwin" else 1024)


def load_validation_images(root):
    directory = _split_dir(root, "valid")
    data = _annotations(directory)
    images = []
    for item in sorted(data["images"], key=lambda x: x["id"]):
        path = directory / item["file_name"]
        if not path.is_file():
            path = directory / "images" / item["file_name"]
        with Image.open(path) as im:
            array = np.array(im.convert("RGB"), dtype=np.uint8)
        image = torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(255)
        images.append(image)
    return images


@torch.inference_mode()
def benchmark_model(model, images, device, warmup, repeats):
    model.eval()
    for index in range(warmup):
        result = model([images[index % len(images)]])
        synchronize(device)
        del result
    elapsed = []
    detections = []
    for repeat in range(repeats):
        for image in images:
            synchronize(device)
            start = time.perf_counter()
            result = model([image])
            synchronize(device)
            elapsed.append(time.perf_counter() - start)
            detections.append(len(result[0]["labels"]))
            del result
        print(f"  completed inference pass {repeat+1}/{repeats}", flush=True)
    return {**stats(elapsed), "mean_detections_per_image": statistics.mean(detections)}


@torch.inference_mode()
def benchmark_predictor(model, device, proposals=16, warmup=10, repeats=50):
    predictor = model.roi_heads.mask_predictor
    torch.manual_seed(2026)
    features = torch.randn(proposals, 256, 14, 14, device=device)
    for _ in range(warmup):
        output = predictor(features)
        synchronize(device)
        del output
    elapsed = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        output = predictor(features)
        synchronize(device)
        elapsed.append(time.perf_counter() - start)
        del output
    return {**stats(elapsed), "roi_proposals": proposals,
            "throughput_images_per_second": None,
            "throughput_calls_per_second": float(1/statistics.mean(elapsed))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1:
        p.error("threads/repeats must be positive; warmup nonnegative")
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    labels = checkpoint["class_mapping"]
    model = build_model(len(labels)+1, config["variant"], pretrained=config["pretrained"],
                        image_size=config["image_size"], trainable_backbone_layers=config["backbone_layers"],
                        load_weights=False)
    model.load_state_dict(checkpoint["model"])
    # Release the checkpoint tensor dictionary after loading.
    epoch = checkpoint["epoch"]
    del checkpoint
    model.to(device)
    images = [image.to(device) for image in load_validation_images(args.dataset)]
    if not images:
        raise ValueError("Validation split contains no images")
    print(f"Benchmarking {config['variant']} epoch {epoch} on {len(images)} validation images", flush=True)
    full = benchmark_model(model, images, device, args.warmup, args.repeats)
    full["process_peak_rss_mib"] = peak_rss_mb()
    head = benchmark_predictor(model, device)
    report = {"variant": config["variant"], "epoch": epoch, "split": "valid",
              "device": str(device), "threads": args.threads, "images": len(images),
              "repeats": args.repeats, "warmup": args.warmup, "image_size": config["image_size"],
              "total_parameters": count_parameters(model),
              "mask_predictor_parameters": count_parameters(model.roi_heads.mask_predictor),
              "checkpoint_bytes": args.checkpoint.stat().st_size,
              "full_model": full, "predictor_only": head,
              "torch_version": str(torch.__version__)}
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
