# Custom laboratory instance segmentation

PyTorch Mask R-CNN with a ResNet-50/FPN backbone and a lightweight custom mask predictor. The baseline uses the standard Mask R-CNN mask head. Both models predict boxes, labels, confidence scores and per-instance segmentation masks for Powder Jar, Reactor Funnel, Scale, Scoop, Test Tube and Weigh Boat. Label 0 is background.

## Environment

From this directory, use Python 3.11 and an isolated environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-deploy.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, use `py -3.11 -m venv .venv` then `.venv\Scripts\Activate.ps1`. The tested package versions are in `requirements-tested.txt`; use them when compatible with your system. CPU was validated on Apple Silicon. CUDA is an available training option, but has not been validated in this experiment. MPS smoke testing was unstable; use CPU on the tested Mac rather than assume MPS is faster.

## Dataset and validation

Obtain the **lab-approved Roboflow COCO instance-segmentation export** separately. Do not commit it. Expected layout:

```text
dataset/
  train/_annotations.coco.json
  valid/_annotations.coco.json
  test/_annotations.coco.json
  # each split also contains its images
```

Set the dataset path to your local extracted directory:

```sh
DATASET="/path/to/coco-export"
python audit_dataset.py "$DATASET"
python sanitize_coco.py "$DATASET"
python sanitize_coco.py "$DATASET" --apply
python check_dataset.py "$DATASET" --split all --check-all --mask-backend coco
python check_model.py "$DATASET" --backward
python train.py "$DATASET" --variant custom --device cpu --smoke-test
```

The sanitizer writes derived annotation JSON without modifying originals; review removals before training. The December 2026 dataset contained 425 images (372 train / 35 validation / 18 test). Reactor Funnel had no validation examples; gather more independently captured examples before relying on that class.

## Train and evaluate

Both variants use the same split, seed and training settings. Use separate run directories for new experiments.

```sh
python train.py "$DATASET" --variant baseline --device cpu --epochs 5
python train.py "$DATASET" --variant custom --device cpu --epochs 5
python evaluate.py "$DATASET" runs/custom/best.pt --split valid --device cpu
python benchmark.py "$DATASET" runs/custom/best.pt --device cpu --threads 4 --repeats 2
```

Checkpoints and history are saved under `runs/<variant>/`. After selecting a model on validation, assess it on the test split using `evaluate.py ... --split test`. Do not select the model or quantization configuration based on test performance; the previously evaluated test set has been consumed for this research milestone. Use a fresh held-out capture for further generalization claims.

## Export and optimize

```sh
python export_onnx.py "$DATASET" runs/custom/best.pt --output runs/custom/model_fp32.onnx
python validate_onnx.py "$DATASET" runs/custom/model_fp32.onnx --reference-history runs/custom/history.json --threads 4 --output runs/custom/fp32_validation.json
python quantize_onnx.py "$DATASET" runs/custom/model_fp32.onnx --scope backbone-box-fc --calibration-images 32 --output runs/custom/model_int8_backbone_fc.onnx
python validate_onnx.py "$DATASET" runs/custom/model_int8_backbone_fc.onnx --reference-history runs/custom/history.json --threads 4 --gate-mode retention --tolerance-pp 1 --class-tolerance-pp 2 --output runs/custom/int8_validation.json
```

The exported model and metadata JSON must stay paired. FP32 uses a two-sided parity gate; mixed INT8/FP32 uses an explicit one-sided accuracy retention gate and a per-class gate. Conversion success is not accuracy parity. Use training images only for calibration.

## Native C++17 inference

Install CMake, a C++17 compiler, ONNX Runtime **C++ SDK** (the Python wheel does not supply the headers), and OpenCV. On macOS with Homebrew:

```sh
brew install cmake onnxruntime opencv
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$(brew --prefix onnxruntime)" -DCMAKE_PREFIX_PATH="$(brew --prefix opencv)" -DBUILD_OPENCV_VIEWER=ON -DBUILD_OPENCV_LIVE=ON
cmake --build cpp/build --parallel 4
```

On Windows, install the appropriate ONNX Runtime native SDK and OpenCV, set their SDK paths using `-DONNXRUNTIME_ROOT=...` and `-DCMAKE_PREFIX_PATH=...` when configuring CMake, then build with `cmake --build cpp/build --config Release`. Windows build and runtime have not been tested. Executables may be under `cpp/build/Release/`.

```sh
MODEL=runs/custom/model_int8_backbone_fc.onnx
python check_cpp.py "$DATASET" "$MODEL" cpp/build/lab_infer --images 35 --threads 4 --repeats 2 --output runs/custom/cpp_parity.json
cpp/build/lab_view "$MODEL" /path/to/image.jpg runs/custom/preview.jpg 0.70 4
cpp/build/lab_live "$MODEL" --video /path/to/recorded_video.mov --score 0.70 --threads 4
cpp/build/lab_live "$MODEL" --camera 0 --score 0.70 --threads 4
```

Press Q or Esc to exit. Camera access may require OS permission. For recorded video only, a new annotated file may be written with `--output-video runs/custom/annotated.avi`; use `--no-display` with a bounded `--max-frames` or an explicit output-video path. Do not record or share lab footage without permission.

The native runtime expects a fixed 432×432 batch-one input, RGB float32 in [0,1], and the fixed six-class label order above. Re-run parity checks if model taxonomy or export shape changes. Identical raw tensor inputs were tested for numerical parity; native OpenCV image resizing is not claimed to be pixel-identical to Python/Pillow image resizing.

## Experiment snapshot (December 2026)

| Metric | Result |
|---|---:|
| Standard mask predictor parameters | 264,199 |
| Custom mask predictor parameters | 149,895 (-43.3%, head only) |
| Custom PyTorch validation mask AP50 / AP50:95 | 93.20% / 64.89% |
| Custom PyTorch test mask AP50 | 82.6% (18 images) |
| ONNX FP32 size / mean CPU runtime | 175.95 MB / 391.51 ms |
| Selective mixed INT8/FP32 size / mean CPU runtime | 54.36 MB / 218.42 ms |
| Mixed precision validation mask AP50:95 | 64.65% (-0.25 percentage points) |
| Native C++ / Python ORT raw tensor output parity | Exact on 35 validation images |

Timing: Apple M3 MacBook Pro, 8 GB RAM, CPU, four intra-op threads, 35 validation images × two passes (70 timed runs). These measurements are runtime-specific, not a claim of a 44% end-to-end robot speedup. Quantization reduced model size 69.1% and mean ONNX CPU runtime 44.2% relative to FP32 in these runs. The mixed-precision model satisfied the retention and per-class gates, not strict two-sided parity. Low small-object AP, limited test coverage and missing validation Funnel instances remain important limitations. No autonomous manipulation safety certification; do not directly connect perception output to unsupervised robot movement.
