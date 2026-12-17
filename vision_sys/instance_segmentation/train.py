"""Reproducible PyTorch training loop for the baseline and custom Mask R-CNN."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from dataset import LabSegmentationDataset, build_class_mapping, collate_fn, _annotations, _split_dir
from evaluate import evaluate_model, require_coco, select_device
from model import build_model, count_parameters

# Conservative diagnostic guardrails, kept identical across both variants.
MAX_SAFE_LOSS = 1000.0
GRAD_CLIP_NORM = 10.0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(dataset, batch_size, shuffle, seed, workers, device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=collate_fn,
                      generator=generator, worker_init_fn=seed_worker,
                      pin_memory=device.type == "cuda")


def dataset_signature(root):
    digest = hashlib.sha256()
    for split in ("train", "valid"):
        content = _annotations(_split_dir(root, split))
        digest.update(json.dumps(content, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def train_epoch(model, loader, optimizer, device, scaler, amp=False, log_every=25,
                max_batches=None, max_safe_loss=MAX_SAFE_LOSS, grad_clip_norm=GRAD_CLIP_NORM):
    model.train()
    sums = {}
    images_seen = 0
    max_grad_norm = 0.0
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    start = time.perf_counter()
    for step, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device, non_blocking=True) for image in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)

        # Native PyTorch model call calculates all five Mask R-CNN losses.
        with (torch.autocast(device_type="cuda") if amp else nullcontext()):
            losses = model(images, targets)
            total = sum(losses.values())
        scalars = {k: float(v.detach().item()) for k, v in losses.items()}
        scalars["total"] = float(total.detach().item())
        if not all(math.isfinite(v) for v in scalars.values()):
            raise FloatingPointError(f"Non-finite loss at batch {step}: {scalars}")
        if any(abs(v) > max_safe_loss for v in scalars.values()):
            raise FloatingPointError(
                f"Exploding loss at batch {step}, before optimizer step: {scalars}; "
                f"diagnostic limit={max_safe_loss:g}. Check device, learning rate and annotations."
            )

        # Unscale before clipping so the limit applies to the actual gradients.
        # Detect non-finite gradients and stop instead of saving corrupted weights.
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, grad_clip_norm, error_if_nonfinite=True
        )
        grad_norm = float(grad_norm.detach().item())
        max_grad_norm = max(max_grad_norm, grad_norm)
        scaler.step(optimizer)
        scaler.update()

        n = len(images)
        images_seen += n
        for key, value in scalars.items():
            sums[key] = sums.get(key, 0.0) + value * n
        if step == 1 or step % log_every == 0:
            print(f"  batch {step}/{len(loader)}: loss={scalars['total']:.4f}; grad_norm={grad_norm:.3f}", flush=True)
        if max_batches is not None and step >= max_batches:
            break
    if not images_seen:
        raise ValueError("Training loader produced zero images")
    return {"losses": {k: v / images_seen for k, v in sums.items()},
            "images": images_seen, "max_preclip_grad_norm": max_grad_norm, "seconds": time.perf_counter() - start}


def _save_atomic(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _json_atomic(payload, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--variant", choices=("baseline", "custom"), default="custom")
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.00125)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image-size", type=int, default=432)
    p.add_argument("--backbone-layers", type=int, choices=range(6), default=2)
    p.add_argument("--mask-backend", choices=("coco", "pillow"), default="coco")
    p.add_argument("--amp", action="store_true", help="CUDA mixed precision")
    p.add_argument("--random-init", action="store_true", help="Disable COCO initialization")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke-test", action="store_true", help="Two optimizer steps, no download/evaluation/checkpoint")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0:
        p.error("epochs, batch size and learning rate must be positive; workers nonnegative")
    try:
        device = select_device(args.device)
    except ValueError as exc:
        p.error(str(exc))
    if args.amp and device.type != "cuda":
        p.error("--amp requires CUDA")
    torch.set_num_threads(2)
    if args.smoke_test:
        if args.resume:
            p.error("A smoke test cannot resume a full training checkpoint")
        args.epochs, args.batch_size = 1, 1
    else:
        require_coco()
    if args.random_init and not args.smoke_test:
        print("WARNING: Random-init training is not the recommended experiment.", flush=True)
    seed_everything(args.seed)

    labels = build_class_mapping(args.dataset)
    config = {
        "variant": args.variant, "pretrained": not args.random_init,
        "image_size": args.image_size, "backbone_layers": args.backbone_layers,
        "mask_backend": args.mask_backend, "batch_size": args.batch_size,
        "lr": args.lr, "seed": args.seed, "amp": args.amp,
        "dataset_signature": dataset_signature(args.dataset),
        "optimizer": "SGD", "momentum": 0.9, "weight_decay": 0.0005,
        "lr_step_epochs": 10, "lr_gamma": 0.1,
        "max_safe_loss": MAX_SAFE_LOSS, "grad_clip_norm": GRAD_CLIP_NORM,
    }
    train = LabSegmentationDataset(args.dataset, "train", labels, args.mask_backend)
    valid = LabSegmentationDataset(args.dataset, "valid", labels, args.mask_backend)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if checkpoint and "optimizer" not in checkpoint:
        raise ValueError("Resume from last.pt, not the inference-only best.pt")
    if checkpoint and (checkpoint["config"] != config or checkpoint["class_mapping"] != labels):
        raise ValueError("Resume configuration or dataset annotations differ from checkpoint")

    model = build_model(train.num_classes, args.variant, pretrained=config["pretrained"],
                        trainable_backbone_layers=args.backbone_layers, image_size=args.image_size,
                        smoke_test=False, load_weights=not (args.smoke_test or checkpoint))
    model.to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch, best, history = 1, -1.0, []
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best, history = checkpoint["epoch"] + 1, checkpoint["best_mask_mAP"], checkpoint["history"]
    if start_epoch > args.epochs:
        p.error("Checkpoint already reached the requested epoch count; increase --epochs")

    output = args.output or (args.resume.parent if args.resume else Path("runs") / args.variant)
    if not args.smoke_test:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "last.pt").exists() and not args.resume:
            p.error("Output already contains a checkpoint; use --resume or choose --output")
        _json_atomic({"config": config, "class_mapping": labels,
                      "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
                      "device": str(device)}, output / "config.json")

    print(f"Variant: {args.variant}; device: {device}; trainable parameters: {count_parameters(model, True):,}")
    print(f"Training: {len(train)} images; validation: {len(valid)} images; classes: {train.num_classes}")
    if args.smoke_test:
        print(f"SMOKE TEST ONLY — random weights, {args.image_size}-pixel resize, {args.mask_backend} masks, two batches, no checkpoint.")
    valid_loader = make_loader(valid, args.batch_size, False, args.seed, args.workers, device)
    for epoch in range(start_epoch, args.epochs + 1):
        # Reseed each epoch so the shuffle is reproducible when resuming.
        seed_everything(args.seed + epoch)
        loader = make_loader(train, args.batch_size, True, args.seed + epoch, args.workers, device)
        lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}/{args.epochs}; lr={lr:g}", flush=True)
        stats = train_epoch(model, loader, optimizer, device, scaler, args.amp,
                            log_every=1 if args.smoke_test else 25,
                            max_batches=2 if args.smoke_test else None)
        print(f"  epoch loss={stats['losses']['total']:.4f}; {stats['seconds']:.1f} s", flush=True)
        if args.smoke_test:
            print("PASS — two guarded optimizer updates completed; this is not a trained model.")
            return

        metrics = evaluate_model(model, valid_loader, valid, device)
        mask_map = metrics["segm"]["mAP"]
        improved = mask_map is not None and mask_map > best
        if improved:
            best = mask_map
        print(f"  validation mask mAP: {mask_map}; AP50: {metrics['segm']['AP50']}", flush=True)
        history.append({"epoch": epoch, "lr": lr, "train": stats, "validation": metrics})
        scheduler.step()

        payload = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                   "config": config, "class_mapping": labels, "best_mask_mAP": best, "history": history}
        _save_atomic(payload, output / "last.pt")
        if improved:
            inference_only = {key: payload[key] for key in ("epoch", "model", "config", "class_mapping", "best_mask_mAP")}
            _save_atomic(inference_only, output / "best.pt")
        _json_atomic(history, output / "history.json")
        print(f"  Checkpoint saved: {output / 'last.pt'}{' (+ best.pt)' if improved else ''}", flush=True)


if __name__ == "__main__":
    main()
