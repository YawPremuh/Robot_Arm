# Contributing

1. Obtain repository and lab data access from the maintainer. Clone the repository and create a branch from the current main branch.
2. Use a scoped branch name such as `feature/mask-evaluation`, `fix/camera-timeout` or `docs/setup`.
3. Keep robot-control and vision changes separate where practical. Document the purpose, assumptions, dependencies and test procedure.
4. For vision changes, run the dataset-free unit tests:
   ```sh
   cd vision_sys/instance_segmentation
   python -m unittest discover -s tests -v
   ```
   For model changes, also report dataset version, seed, split counts, model configuration, COCO mask AP, per-class AP, hardware and thread count. Compare performance with a like-for-like baseline. Do not use the test set to select hyperparameters.
5. Stage explicit paths, review `git status --short` and `git diff --cached --stat`, then open a pull request to main. Describe changed behavior, test evidence, and remaining limitations.
6. Ask a lab colleague to review before merging. Any hardware/robot motion change requires the lab's supervised validation process.

## Data and credentials

Never commit passwords, tokens, API keys, .env files, training datasets, model checkpoints, ONNX model binaries, or unpublished lab footage. Store these in the lab's approved restricted storage. A model release should include its corresponding metadata JSON, training configuration, dataset version, metrics, and checksum. Do not change the public/private repository setting or add external collaborators without the lab's permission.

Use issues for reproducible problems: include OS, Python/runtime versions, command, expected/observed behavior, and non-sensitive logs. Do not attach private imagery or credentials.
