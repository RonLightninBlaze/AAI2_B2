# AAI B2 - Task 2 completed handoff

Pair B / Block 1 -> Pair C / Task 5. This package implements the exact v1 CNN
and training prototype in the supplied Task 2 guide and shared specification.
It contains executable modules, tests, a trained synthetic sample checkpoint,
prediction CSV, logs, learning curves, and the detailed handoff under
`report/model_handoff_v1.md`.

**Only synthetic systems results are included.** No ABIDE participant data,
production training, real-data accuracy, calibration results, or OOD claims.

## Quick start

1. **Install.** From the repository root, preferably inside a virtual environment,
   install the appropriate PyTorch build and this task's dependencies. CPU example:

   ```bash
   python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -r requirements-task2.txt
   ```

   For GPU use, retain/install the appropriate CUDA-enabled PyTorch build instead
   of the CPU command. On an existing Colab/Kaggle environment, first check its
   supplied PyTorch with `python -c "import torch; print(torch.cuda.is_available())"`.
   The exact environment used here is recorded in `report/tested_environment_v1.txt`.
2. **Verify.** Run the acceptance suite in a clean process.

   ```bash
   python -m pytest tests/task2 -q
   ```

   The original package recorded **42 passed, 1 skipped**. The skipped test requires CUDA.
   The suite includes the full 12-epoch learnable-fixture test and independent
   train/resume/export processes. It creates outputs in temporary directories.
3. **Run or hand off.** Reproduce the smoke test under a new run ID and export
   its selected checkpoint.

   ```bash
   python -m model.train train --config experiments/synthetic_smoke_v1.yaml --device cpu --run-id synthetic_smoke_local_v1
   python -m model.train export --checkpoint results/task2_synthetic_v1/checkpoints/synthetic_smoke_local_v1/seed42/best.pt --splits train validation
   ```

   Pair C's production data adapter, GPU command, resume command, direct Python
   inference example, and production export command are in
   `report/model_handoff_v1.md`. Real-data work follows the project's Block 1
   integration acceptance and Task 4 data release.

## Included synthetic evidence

| Item | Location |
| --- | --- |
| Best + resumable last checkpoints | `results/task2_synthetic_v1/checkpoints/synthetic_smoke_v1/seed42/` |
| Fully resolved config, epoch CSV, run manifest | Same checkpoint directory |
| 96 participant rows, raw TD/ASD logits | `results/task2_synthetic_v1/predictions/synthetic_smoke_v1/predictions_seed42.csv` |
| Aggregate summary CSV + JSON | `results/task2_synthetic_v1/synthetic_training_summary_v1.*` |
| Learning-curve PNG + SVG | `results/task2_synthetic_v1/synthetic_learning_curve_v1.*` |
| Automated test record | `results/task2_synthetic_v1/acceptance_tests_v1.xml` |
| Requirement-to-test mapping and measured evidence | `report/task2_verification_v1.md` |
| File integrity list | `MANIFEST_SHA256.txt` |

The sample checkpoint is for systems tests. Production models must be trained
on the frozen real release. The repository ignores local data under `data/` and
new generated outputs under `results/`. Verify the imported Task 2 files from
the repository root with `sha256sum -c MANIFEST_SHA256.txt`.
