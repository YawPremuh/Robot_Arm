"""Check the model interface on an actual labeled laboratory image.

No pretrained model is downloaded, and no training checkpoint is created.
"""
import argparse
import gc
from pathlib import Path
import torch

from dataset import LabSegmentationDataset
from model import build_model, count_parameters

EXPECTED_LOSSES = {"loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"}


def smoke_test(root, variant, image_size, device, backward):
    dataset = LabSegmentationDataset(root, split="train")
    # Pick an annotated example, so that the mask loss is exercised.
    idx = next(i for i, info in enumerate(dataset.images) if dataset.annotations_by_image[info["id"]])
    image, target = dataset[idx]
    image = image.to(device)
    target = {k: v.to(device) for k, v in target.items()}
    torch.manual_seed(42)
    model = build_model(dataset.num_classes, variant, pretrained=False,
                        image_size=image_size, smoke_test=True).to(device)
    print(f"\n{variant.upper()}")
    print(f"  Total parameters: {count_parameters(model):,}")
    print(f"  Mask predictor parameters: {count_parameters(model.roi_heads.mask_predictor):,}")
    model.train()
    if backward:
        losses = model([image], [target])
        total = sum(losses.values())
        assert torch.isfinite(total), "Non-finite total loss"
        total.backward()
        gradients = [p.grad for p in model.roi_heads.mask_predictor.parameters() if p.requires_grad]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g).item() > 0 for g in gradients), "Mask head has no nonzero gradients"
        print("  Backward pass: OK (finite, nonzero mask gradients)")
        model.zero_grad(set_to_none=True)
    else:
        with torch.no_grad():
            losses = model([image], [target])
    assert set(losses) == EXPECTED_LOSSES, f"Unexpected loss keys: {losses.keys()}"
    for name, loss in losses.items():
        assert torch.isfinite(loss), f"Non-finite {name}"
        print(f"  {name}: {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        out = model([image])[0]
    n = len(out["labels"])
    assert out["boxes"].shape == (n, 4)
    assert out["scores"].shape == (n,)
    assert out["masks"].shape == (n, 1, *image.shape[-2:])
    print(f"  Inference output: {n} detections; masks {tuple(out['masks'].shape)}")
    print("  PASS — architecture smoke test (random weights, not accuracy)")
    del model
    gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--variant", choices=("baseline", "custom", "both"), default="both")
    p.add_argument("--image-size", type=int, default=128, help="Internal smoke-test resize; not training resolution")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--backward", action="store_true")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but not available")
    torch.set_num_threads(2)
    for variant in (("baseline", "custom") if args.variant == "both" else (args.variant,)):
        smoke_test(args.dataset, variant, args.image_size, torch.device(args.device), args.backward)


if __name__ == "__main__":
    main()
