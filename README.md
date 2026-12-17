# McDonald Lab | xArm 6 Robotics & Vision

Research code for automated laboratory powder handling and RGB-D vision. The existing robot-control workflows and new instance-segmentation research are maintained separately.

## Robot demonstration

[Short robot demo](https://github.com/user-attachments/assets/4959e007-e2c4-41dc-9a6c-8b4f6ab84ff5)

## Repository layout

| Path | Purpose |
|---|---|
| `pick_and_weigh.py` | Existing powder-handling workflow |
| `fixed_coord/positions.py` | Fixed robot coordinates |
| `pos_tests.py`, `tubes_tests.py`, `recovery.py` | Existing robot positioning/testing/recovery |
| `vision_sys/` | Existing RealSense, calibration, localization and Roboflow utilities |
| [`vision_sys/instance_segmentation/`](vision_sys/instance_segmentation/) | Custom PyTorch training, COCO evaluation, ONNX quantization and native C++ inference |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Collaboration and review conventions |

## Existing robot workflow

1. Localize target objects.
2. Pick up a weigh boat and place it on the scale.
3. Enter the target mass.
4. Pick up the scoop and collect powder.
5. Verify the measured mass.
6. Transfer material to the reactor when the target mass is reached.

## Getting started

- **Vision research:** follow the [instance-segmentation guide](vision_sys/instance_segmentation/README.md). It has its own requirements and does not send robot commands.
- **Existing robot code:** review the root `requirements.txt`, hardware configuration, coordinates and lab operating procedures with a trained lab member. Do not run motion scripts on unfamiliar hardware.
- **Roboflow workflow:** set `ROBOFLOW_API_KEY` in your local environment; use `python vision_sys/roboflow_model.py --help`. No key belongs in Git.

## Sharing

The source is version-controlled; datasets, model weights, calibration data, private footage and API keys must be distributed only through lab-approved storage with appropriate access. Request the matching COCO dataset version and model/metadata pair from the lab maintainer. Do not upload private assets to this repository.

The native vision executable is a perception research prototype, not robot motion authorization. The new model does not replace the existing robot localization/control workflow without separate testing and review.
