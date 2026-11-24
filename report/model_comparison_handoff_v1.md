# Model comparison handoff v1

Last updated: 24 November 2026. This is the entry point for continuing the alternative-model work in a future session. It is linked from the [project README](../README.md) and [decision log](decision_log_v1.md).

## Implementation status

| Model | What exists | What remains |
| --- | --- | --- |
| `ConnectivityCNN_v1` | Existing four-convolution CNN, training/resume/export pipeline, and two completed synthetic comparison runs | Train and evaluate on the accepted real connectivity release |
| L2 logistic regression | Newly implemented fitting, validation selection, comparison runner, saved synthetic parameters/predictions, and nine tests | Fit afresh and compare with the CNN on the same real release |
| BrainNetCNN | `BrainNetCNN_small_v1` implemented with versioned checkpoint dispatch, tests and Task 5 orchestration; see [Task 5 handoff](task5_handoff_v1.md) | Real-release training and Task 6 evaluation remain dependent on Task 4 acceptance |
| MLP / general graph neural network | Alternatives discussed only | Not implemented or included in the completed comparison |

The earlier comparison added the logistic baseline and reran the existing CNN. The subsequent user request authorized the optional BrainNetCNN experiment for Task 5 on `experiment/brainnetcnn-task5`; the project's main setup remains `ConnectivityCNN_v1`. Synthetic weights check the workflow; real-data experiments must fit new models on the real training split.

## Implemented models and entry points

The existing CNN takes `float32 [B,1,116,116]` and returns raw `[B,2]` logits ordered `[TD, ASD]`. Its two convolutional blocks use channel counts `1→16→16` and `16→32→32`, with `3×3` kernels, ReLU, and `2×2` max pooling after each block. Global average pooling, dropout `0.30`, and a `32→2` linear layer finish the model. It has 16,434 trainable parameters. AdamW uses learning rate `0.001` and weight decay `0.0001`; batch size is 32. Training has a 100-epoch limit and validation-loss early stopping with patience 10 and `min_delta=0.0001`. [Architecture](../model/cnn.py) · [Configuration](../configs/cnn_v1.yaml) · [Original training handoff](model_handoff_v1.md)

The logistic baseline is implemented in [experiments/compare_logistic_baseline.py](../experiments/compare_logistic_baseline.py):

- Extract the strict upper triangle in NumPy index order: `116×115/2 = 6,670` features. Omit the diagonal and duplicated lower triangle.
- Fit `StandardScaler` on training rows only, then L2 logistic regression with `solver="liblinear"`, `max_iter=5000`, and `random_state=42`. There are 6,671 learned coefficients/intercept values, plus the fitted scaling statistics.
- Select `C` from `10^-6, 10^-5, …, 10^3` using validation cross-entropy; exact ties select smaller `C`. Smaller `C` means stronger regularization. Convergence warnings fail the run.
- Keep the selected model fitted on training rows; do not refit on validation or calibration. Class weighting is off. No test-based threshold selection is performed.
- Export raw logits `[0, decision_function]`, whose softmax equals the logistic probabilities. The class rule matches the project: `P(ASD)>0.5`; exact ties select TD.
- Validate participant alignment, diagnoses, split assignments, and the CNN's selected checkpoint and completed stopping status before comparison. All CNN comparators must report the same data fingerprint. Use exports generated from the exact frozen release through the model exporter; a CSV alone cannot prove its producing model used the correct training matrices.

The script accepts a release directory containing `connectivity.npz` and `split_manifest_v1.csv`. It currently requires all five splits and both diagnoses in each split. It does not train the CNN itself. Its default inputs refer to local synthetic review artifacts, which may be absent in a fresh checkout.

Its outputs are `comparison_metrics.csv`, `logistic_tuning.csv`, `logistic_predictions.csv`, `logistic_parameters.npz`, and `summary.json`. The NPZ preserves coefficients, intercept, means, scales, class order, and edge indices. The summary records selection, CNN checkpoints, environment, and file hashes. Each output directory is created once; choose a new path for a repeat.

## Completed local comparison

The local comparison was completed on 24 November 2026 using the Block 1 interface fixture: 100 invented participants, with 48 train, 12 validation, 8 calibration, 12 ID-test, and 20 shifted-test rows. The [fixture generator](../tests/make_synthetic_abide.py) generates Gaussian ROI signals independently of diagnosis. There is no designed diagnosis signal or demonstrated age-related connectivity shift. This fixture is different from the deliberately learnable Task 2 smoke fixture.

Both CNN runs completed the normal stopping policy, extending the earlier two-epoch checks. Seed 42 stopped at epoch 12 and selected epoch 2; seed 43 stopped at epoch 20 and selected epoch 10. Logistic regression selected `C=10^-6`, the strongest regularization in the declared grid, so the selection is boundary-limited.

| Model | ID balanced accuracy | ID ROC-AUC | Shift balanced accuracy | Shift ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| L2 logistic regression | 0.50 | 0.6389 | 0.40 | 0.38 |
| CNN, seed 42 | 0.50 | 0.6111 | 0.50 | 0.49 |
| CNN, seed 43 | 0.50 | 0.6389 | 0.50 | 0.50 |

Both CNNs classified every held-out participant as ASD. All three models had test cross-entropy close to `log(2)≈0.6931`. The small, label-independent fixture establishes that the comparison runs; these numbers do not establish an architecture ranking or estimate ASD performance. No temperature fitting was used in this comparison.

Local evidence lives under `results/logistic_baseline_comparison_v1/`:

- [Completed metrics](../results/logistic_baseline_comparison_v1/completed/comparison_metrics.csv) and [run summary](../results/logistic_baseline_comparison_v1/completed/summary.json).
- `completed/logistic_tuning.csv`, `completed/logistic_parameters.npz`, and `completed/logistic_predictions.csv`.
- `predictions_seed42.csv` and `predictions_seed43.csv` contain all five splits from the selected CNN checkpoints.
- `checkpoints/logistic_comparison_cnn_v1/seed42/` and `seed43/` contain best/last checkpoints, training logs, resolved configurations, and run manifests. `cnn_config.yaml` records the comparison configuration.
- The input release is `results/block1_review_v1/interface_outputs_verified/synthetic_release/`.

These generated artifacts are git-ignored and are not guaranteed to accompany a fresh checkout. The aggregate record above and the experiment code document the work independently of their continued availability. The earlier metrics in the top-level comparison directory used two-epoch CNNs; use `completed/` for the final comparison.

Nine tests in [tests/test_logistic_baseline.py](../tests/test_logistic_baseline.py) passed on 24 November 2026. They cover held-out mutation invariance of fitting/selection, NPZ-to-manifest alignment, duplicate IDs, incompatible CNN comparisons, and metric agreement including exact ties. An additional artifact check matched all three prediction files against the project's classification evaluator and reproduced every logistic logit from the saved parameters and scaler.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_logistic_baseline.py -q
```

On this checkout, with the saved CNN exports still present, rerun scoring/fitting into a new directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m experiments.compare_logistic_baseline \
  --output results/logistic_baseline_comparison_v1/recheck_01
```

This reruns logistic fitting and comparison; it does not regenerate the review fixture or train CNNs. The original CPU runs were affected by host resource pressure. Run training jobs sequentially on a memory-constrained machine.

## Comparing on the real release

Use the accepted [dataset contract](dataset_contract_v1.md), [split manifest](split_manifest_spec_v1.md), and [metric specification](metric_spec_v1.md). Freeze preprocessing, model selection rules, seed list, and release IDs before final test analysis. Fit all learned preprocessing and model parameters on training rows, select hyperparameters/checkpoints on validation, fit any temperature on calibration, and use the two test sets only for final evaluation. Do not carry over the synthetic choice of `C` as an empirically justified real-data setting.

The following commands are a future run recipe, not evidence that real data are present. They assume the release builder's standard `data/processed/connectivity_release_v1/keep/` paths and generated `train.yaml`, with its default experiment/output names. Adapt every path together if the release ID changes. The existing production target is five CNN seeds; a reduction to three needs a documented compute constraint.

```bash
for seed in 42 43 44 45 46; do
  python -m model.train train \
    --config data/processed/connectivity_release_v1/keep/train.yaml \
    --seed "$seed"
  python -m model.train export \
    --checkpoint "results/checkpoints/connectivity_release_v1_keep/seed${seed}/best.pt" \
    --splits train validation calibration id_test shift_test \
    --output "results/predictions/connectivity_release_v1_keep/predictions_seed${seed}.csv"
done

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m experiments.compare_logistic_baseline \
  --release data/processed/connectivity_release_v1/keep \
  --predictions \
    results/predictions/connectivity_release_v1_keep/predictions_seed42.csv \
    results/predictions/connectivity_release_v1_keep/predictions_seed43.csv \
    results/predictions/connectivity_release_v1_keep/predictions_seed44.csv \
    results/predictions/connectivity_release_v1_keep/predictions_seed45.csv \
    results/predictions/connectivity_release_v1_keep/predictions_seed46.csv \
  --cnn-manifests \
    results/checkpoints/connectivity_release_v1_keep/seed42/run_manifest.json \
    results/checkpoints/connectivity_release_v1_keep/seed43/run_manifest.json \
    results/checkpoints/connectivity_release_v1_keep/seed44/run_manifest.json \
    results/checkpoints/connectivity_release_v1_keep/seed45/run_manifest.json \
    results/checkpoints/connectivity_release_v1_keep/seed46/run_manifest.json \
  --output results/model_comparison_connectivity_release_v1_keep \
  --scope "Real ABIDE connectivity_release_v1 keep variant; frozen participant splits"
```

Training and export protect existing runs/files; inspect or resume an existing run instead of overwriting it. For the exclusion variant, repeat using its own `exclude/` release and corresponding experiment, checkpoint, prediction, and output paths. Never mix CNNs from different releases in one comparison invocation. For a keep-versus-exclude analysis, compare common held-out IDs if exclusion changed those cohorts; if exclusion applies to training only, the held-out cohorts already match.

Report classification, calibration, error/shift detection, and risk-coverage through the existing [evaluation pipeline](evaluation_handoff_v1.md). The comparison runner itself reports uncalibrated classification and cross-entropy only. Fit a separate temperature for each model/checkpoint. Compute participant uncertainty per run, then summarize independently trained neural-network seeds; the single logistic fit is not five independent runs. Its current `checkpoint_id` encodes `C` but not a data/weights hash, so keep each release's outputs isolated and use `summary.json`/artifact hashes for provenance before combining reports across releases.

## Proposed BrainNetCNN experiment

Status: implemented as an optional Task 5 experiment on `experiment/brainnetcnn-task5`, recorded in [decisions 18 and 21](decision_log_v1.md). Versioned name: `BrainNetCNN_small_v1`. The original proposal below is now implemented exactly; it is a small adaptation, not a reproduction of the published network. The main project setup remains the frozen v1 CNN. [Execution, tests and completion limits](task5_handoff_v1.md)

Hypothesis: connections sharing a brain region may be a more useful neighbourhood than adjacent matrix indices. BrainNetCNN's edge-to-edge filter combines connections incident to either endpoint; edge-to-node summarizes each region's connections, and node-to-graph combines regional features into a participant representation. The original work describes these operations and their relation to connectome topology. [Kawahara et al., BrainNetCNN](https://www2.cs.sfu.ca/~hamarneh/ecopy/neuroimage2017.pdf)

Proposed first architecture, using the same signed Fisher-transformed matrices and fixed AAL order:

| Stage | Concrete operation | Output shape |
| --- | --- | --- |
| Input | Existing finite, symmetric, zero-diagonal connectivity | `[B,1,116,116]` |
| Edge-to-edge (E2E) | Two `Conv2d(1,8)` branches with kernels `(1,116)` and `(116,1)`; broadcast-add their outputs, then `LeakyReLU(0.1)` | `[B,8,116,116]` |
| Edge-to-node (E2N) | `Conv2d(8,8,kernel_size=(1,116))`, then `LeakyReLU(0.1)` | `[B,8,116,1]` |
| Node-to-graph (N2G) | `Conv2d(8,16,kernel_size=(116,1))`, then `LeakyReLU(0.1)` | `[B,16,1,1]` |
| Classifier | Flatten, `Dropout(0.30)`, `Linear(16,2)` | `[B,2]` raw logits in `[TD, ASD]` order |

Use stride 1, no padding, and `bias=True` for every convolution and linear layer. In E2E, the row branch produces `[B,8,116,1]` and the column branch `[B,8,1,116]`; their sum broadcasts across the two region axes. Do not insert image max pooling or global average pooling into this proposed version. Under these exact choices the expected parameter count is 24,202, to be verified when implemented. This is larger than the existing 16,434-parameter CNN, so any comparison must report the capacity difference.

Start with the existing CNN's AdamW, learning rate, weight decay, batch size, cross-entropy, dropout probability, and stopping policy. Use the same frozen release, seed list, validation criterion, and evaluation populations. The filter counts and activation above are experiment-design choices, not settings established as optimal by the synthetic comparison. Keep negative input connections; do not take absolute values or remove anticorrelations as an undocumented preprocessing change.

This design retains atlas-specific row/column weights. Consistent ROI ordering is still required; arbitrary permutation invariance should not be claimed. A later study applied an extension with connectome-specific regularization to 1,013 ABIDE functional connectomes, providing relevant motivation but using different preprocessing and evaluation from this project. [Brown et al., Connectome priors in deep neural networks to predict autism](https://www.cs.sfu.ca/~hamarneh/ecopy/isbi2018c.pdf)

Implementation and remaining real-data work:

1. Implemented: [model module](../model/brainnetcnn.py), [versioned config](../configs/brainnetcnn_small_v1.yaml) and [explicit registry](../model/registry.py). Training and checkpoint loading dispatch by model name and verify each architecture's parameter count; old CNN checkpoint identities remain compatible.
2. Implemented: E2E broadcast operation with explicit weighted-sum, shape, finite-logit, gradient, parameter-count and evaluation-mode tests in [tests/test_brainnetcnn.py](../tests/test_brainnetcnn.py).
3. Implemented: save/load, exact epoch-boundary resume, class-order/export guards, held-out mutation isolation and learnable-fixture checks. [Task 5 runner](../experiments/task5_production.py) adds release checksums, validation-only tuning/freeze, multi-seed coverage and package verification.
4. Pending real data: train on the accepted release. The logistic comparison runner now records actual neural model names, architectures and capacities, including BrainNetCNN, while retaining old CNN manifest compatibility. Final comparison remains a separate analysis after production freeze.
5. Pending Task 6: evaluate benefit with the declared final-test, uncertainty and calibration analysis. Task 5 records parameter count, training time and process/CUDA peak memory. Synthetic scores do not select the real-data architecture or settings.

A general GNN remains a separate possible experiment. Each participant would be one graph with ROIs as nodes, followed by a graph-level readout. Node features, positive/negative edge handling, and dense-versus-sparse connectivity need explicit design choices before implementation; ordinary GCN degree normalization cannot simply be assumed suitable for signed correlations. [Kipf and Welling, graph convolutional networks](https://arxiv.org/abs/1609.02907)
