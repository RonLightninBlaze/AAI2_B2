# Model handoff v1 - Pair B to Pair C

Status: Task 2 prototype implemented and CPU-validated. Active task is Task 2,
Block 1. The authoritative inputs are the supplied shared **B2 Project Integration
& Task Handoff Specification v1.0 (28 October 2026)** and **Task 2 Detailed
Execution Guide v1.0 (31 October 2026)**. No conflict was found between their
Task 2 requirements. No architecture, class-order, split, or scientific-protocol
change is proposed by this package.

The prototype uses a deterministic synthetic fixture, as required. File-storage
conventions below are an explicit adapter choice, not a replacement for Pair A's
authoritative data release. Pair A may adapt its output to this adapter or call
the documented Python interface without changing `cnn.py`.

## Inputs, outputs, and ownership

| Boundary | Exact contract |
| --- | --- |
| Input | `float32 [N,1,116,116]`; symmetric, finite, zero diagonal |
| Target | Integer labels `0=TD`, `1=ASD`; engine receives `torch.long [B]` |
| Model output | Raw `[B,2]` logits in `[TD,ASD]` order |
| Splits | `train`, `validation`, `calibration`, `id_test`, `shift_test` |
| Model fit | Train rows only |
| Model selection | Validation unweighted cross-entropy only |
| Output CSV | One row per subject per seed; seven required fields listed below |
| Real-data dependency | Accepted Task 4 frozen release; no split generation here |
| Downstream consumer | Pair C trains in Task 5; Pair B consumes exported logits in Task 6 |

The modules never fit normalization, PCA, thresholds, temperature, or a new split.
They do not augment the matrices with rotations, crops, flips, or image transforms.
The synthetic generator uses train/validation only. Guard tests create held-out
metadata solely to verify that altering held-out rows cannot alter training; they
do not inspect held-out performance or tune the model.

## Repository map

| File | Responsibility |
| --- | --- |
| `model/cnn.py` | Frozen architecture and parameter count |
| `model/engine.py` | `train_one_epoch`, `validate`, `predict_logits` |
| `model/train.py` | CLI, orchestration, early stopping, run log/manifest |
| `model/checkpoint.py` | Atomic checkpoint save, validated load, inference reconstruction |
| `model/reproducibility.py` | Python/NumPy/PyTorch seeding and RNG restoration |
| `model/data.py` | Contract validation, ID-joined NPZ adapter, synthetic fixture |
| `model/config.py` | YAML inheritance, config validation, resume compatibility |
| `model/export.py` | Canonical CSV export; required columns are authoritative logits |
| `configs/cnn_v1.yaml` | Complete production starting template |
| `experiments/synthetic_smoke_v1.yaml` | Independent synthetic run definition |
| `experiments/summarize_task2_smoke.py` | Synthetic aggregate results/learning curves |
| `tests/task2/test_*.py` | Contract, training, data, checkpoint, export, and CLI acceptance tests |

## Frozen architecture

| Layer | Output per sample | Trainable parameters |
| --- | --- | ---: |
| Conv 1 -> 16, 3x3, padding 1; ReLU | `16 x 116 x 116` | 160 |
| Conv 16 -> 16, 3x3, padding 1; ReLU; max-pool 2 | `16 x 58 x 58` | 2,320 |
| Conv 16 -> 32, 3x3, padding 1; ReLU | `32 x 58 x 58` | 4,640 |
| Conv 32 -> 32, 3x3, padding 1; ReLU; max-pool 2 | `32 x 29 x 29` | 9,248 |
| Adaptive average pool; flatten; dropout 0.30 | `32` | 0 |
| Linear 32 -> 2 | `2` | 66 |
| **Total** | **Two raw logits** | **16,434** |

No BatchNorm, sigmoid, or softmax is present in `forward`. Rank/channel/type
guards are explicit. The model accepts other spatial sizes of at least 4 due to
adaptive pooling; the dataset and engine enforce the project-specific 116x116
boundary. Do not treat that architectural flexibility as permission to change the
atlas. AAL index adjacency is not guaranteed to be anatomical spatial adjacency:
convolutions here are an engineering hypothesis, not a neuroanatomical claim.

## Configuration and path rules

Run commands from the repository root. `extends` resolves relative to its YAML
file. All data and output paths resolve relative to the current working directory
(repository root), not the YAML directory. An inherited config is a recursive
dictionary merge. Unused NPZ keys in a synthetic override are ignored because
`data.source` explicitly selects the adapter; no fallback guessing occurs.

| Key | Default / accepted meaning |
| --- | --- |
| `experiment_id` | Filename-safe run ID, e.g. `cnn_v1`; output namespace |
| `model.name` | `ConnectivityCNN_v1` |
| `model.dropout` | 0.30; allowed 0.20-0.50 |
| `training.optimizer` | `AdamW` |
| `training.learning_rate` | 0.001; allowed 0.0003-0.003 |
| `training.weight_decay` | 0.0001; allowed 0.00001-0.001 |
| `training.batch_size` | 32; allowed 16, 32, 64 |
| `training.max_epochs` | 100; may be reduced for smoke/pilot, never above 100 in v1 |
| `training.early_stopping_patience` | 10, frozen in v1 |
| `training.early_stopping_min_delta` | 0.0001, frozen in v1 |
| `training.monitor` | `val_loss`, frozen |
| `training.class_weights` | `null` or `balanced`; see below |
| `reproducibility.seed` | 42; integer in `[0,2**32)` |
| `output.checkpoint_dir` | `results/checkpoints` |
| `output.prediction_dir` | `results/predictions` |
| `data.source` | `npz` or `synthetic` |
| `data.release` | Explicit immutable release ID |
| `data.npz_path` | Required for NPZ input |
| `data.manifest_path` | Required for NPZ input |
| `data.missing_metadata` | Optional field -> written explanation; no imputation |
| `data.synthetic.seed` | 2026, independent of model seed |
| `data.synthetic.train_samples` / `validation_samples` | 64 / 32; even positive counts |
| `data.synthetic.signal` / `noise_std` | 1.5 / 0.15 |
| `runtime.device` | `auto`, `cpu`, or `cuda` |
| `runtime.num_workers` | 0 by default; allowed 0-32 |
| `runtime.num_threads` | 2 by default; allowed 1-64 |

Unknown config keys fail loudly. New hyperparameters, changed early-stopping
policy, scheduler support, or a different architecture require a versioned
implementation/config decision. Pair C may version the permitted tuning values
using validation only. This package did not tune them on synthetic quality.

`class_weights: balanced` calculates `w_c = N_train / (2 * n_train,c)` from train
labels only. Both classes must appear in train and validation. Optimization uses
PyTorch-style weighted mean cross-entropy (sum of weighted per-sample loss divided
by the sum of target weights). Logged epoch train loss uses the same denominator
over the entire epoch. Validation loss remains **unweighted** sample-mean CE so
checkpoint selection has a clear, fixed meaning. Resolved weights are stored in
the checkpoint and manifest. Pair C must document enabling weighting, because it
can affect probability calibration. No externally fitted class-weight array is
accepted silently.

## Data adapter v1

The shared documents specify tensors and metadata, not an on-disk format. This
adapter is deliberately small and independent of the upstream implementation.

`connectivity.npz` must have these arrays (loadable with `allow_pickle=False`):

| NPZ key | Type/shape | Meaning |
| --- | --- | --- |
| `X` | NumPy `float32 [N,1,116,116]` | Final preprocessed matrices |
| `y` | Integer NumPy `[N]` | 0=TD, 1=ASD |
| `subject_id` | Unicode or byte-string NumPy `[N]` | Participant IDs aligned to X/y |

`split_manifest_v1.csv` must include:

| Column | Adapter representation |
| --- | --- |
| `subject_id` | Nonempty string; leading zeros preserved |
| `site_id` | Site string; missing value needs a documented explanation |
| `age` | Finite nonnegative numeric text; missing needs an explanation |
| `diagnosis` | Exact `TD` or `ASD`, checked against y |
| `split` | Exact canonical name |

Extra manifest columns are allowed and left in Pair A's authoritative file; this
adapter consumes only the five named fields. If Pair A stores diagnosis as raw
ABIDE codes or uses a different file format, convert explicitly in its adapter
using the accepted class mapping; do not guess the code meaning here.

NPZ and manifest IDs must be unique and their sets must match exactly. The adapter
joins matrices to the manifest **by ID**, so different row orders cannot silently
attach the wrong participant to a matrix. The output order follows the manifest.
All shape, finite-value, symmetry (absolute tolerance 1e-6), diagonal, label, and
ID checks occur before training. These are structural QC checks, not fitting.

Missing site/age fields require an explicit note, for example:

```yaml
data:
  missing_metadata:
    age: "Unavailable for the listed participants in the accepted release; retained empty."
```

Subject ID, diagnosis, split, and y cannot be missing. No metadata value is
imputed. Pair A remains responsible for Fisher-z computation, numerical clipping,
train-only fitted transforms, QC, exclusions, and the frozen split. This code
cannot prove those upstream processing decisions from final matrices alone.

A custom Task 4 adapter can use the Python API:

```python
from model.config import load_config
from model.data import ConnectivityBundle
from model.train import run_training

cfg = load_config("configs/cnn_v1.yaml")
# X, y and metadata come from Pair A's accepted, ID-aligned release.
bundle = ConnectivityBundle(X=X, y=y, metadata=metadata,
                            release=cfg["data"]["release"])
result = run_training(cfg, bundle=bundle)
```

The reusable engine also accepts a PyTorch loader whose batches contain `x`, `y`,
`subject_id`, `split`, and optionally `site_id`/`age`. The top-level bundle API
enforces uniqueness before training; callers bypassing it must preserve the same
contract. No model source change is needed.

An optional synthetic NPZ demonstration is available (the target must not exist):

```bash
python -m model.train fixture --config experiments/synthetic_smoke_v1.yaml --output results/local_adapter_fixture_v1
```

## Training, early stopping, and outputs

The exact command used to create the supplied sample was:

```bash
python -m model.train train --config experiments/synthetic_smoke_v1.yaml --device cpu
```

It used default optimizer/dropout settings and a 12-epoch budget. Its fixed
synthetic signal was chosen to make the systems test deliberately separable:
symmetrized Gaussian noise, an off-diagonal `[8:40,64:96]` block with +1.5 for ASD
and -1.5 for TD, its transpose, and a zero diagonal. The fixed fixture seed is
2026. IDs, site, and age are invented. This does not simulate realistic biology
and is not guaranteed to be a valid Fisher-transformed correlation matrix.

The sample run directory is already populated. To run again, use a new `--run-id`
as shown in the [Task 2 quick start](../README_TASK2.md). New runs and CSV exports refuse to overwrite
existing outputs. Checkpoints within an active run update atomically; after
freezing a release, use a new experiment ID/output directory for new work.

`train_one_epoch` uses `model.train()`, raw-logit cross-entropy, `zero_grad`,
backward, and AdamW step. Validation/inference use `model.eval()` and
`torch.no_grad()`. Each validation loss is summed over participants and divided
by total participant count, including an unequal final batch.

An improvement is accepted iff `val_loss < best_accepted_val_loss - 1e-4`.
Otherwise the bad-epoch counter increases. Ten consecutive unaccepted epochs
stop training. `best.pt` stores the accepted best epoch; `last.pt` stores the
latest completed epoch and its historical best snapshot. Export the **best**
checkpoint for scientific predictions. A tiny sub-delta improvement does not
replace the accepted best checkpoint. Resume preserves the stopping counter;
it does not restart a stopped run.

For each seed the run directory is:
`<checkpoint_dir>/<experiment_id>/seedXX/` (`XX` is zero-padded to at least two
digits). It contains `best.pt`, `last.pt`, `config_resolved.yaml`,
`training_log.csv`, and `run_manifest.json`.

Epoch CSV columns are `epoch`, `train_loss`, `train_accuracy`, `val_loss`,
`val_balanced_accuracy`, `val_accuracy`, `learning_rate`, `seed`, `checkpoint_id`,
`accepted_as_best`, `best_epoch`, and `bad_epochs`. Training accuracy/loss use
dropout-active training batches and changing weights during the epoch; they need
not equal an eval-mode pass on the final checkpoint. The manifest records
parameter count, data release/fingerprint, best/last IDs, resolved weights,
environment, source hash, execution time, and memory observations. In this
standalone package `git_commit` is null; in a git checkout it is discovered and
the dirty flag is also recorded.

## Resume in a clean process

This example makes a new run, stops after two completed epochs, then resumes:

```bash
python -m model.train train --config experiments/synthetic_smoke_v1.yaml --device cpu --run-id synthetic_resume_local_v1 --stop-after-epochs 2
python -m model.train train --config experiments/synthetic_smoke_v1.yaml --device cpu --run-id synthetic_resume_local_v1 --resume results/task2_synthetic_v1/checkpoints/synthetic_resume_local_v1/seed42/last.pt
```

`--stop-after-epochs` limits the number of epochs in this invocation, leaving the
configured total budget and selection rule unchanged. Resume begins at saved
epoch + 1. In-place continuation must use that run's own `last.pt`; resuming an
earlier/best checkpoint requires a new empty checkpoint output directory, to
avoid silently rewinding a recorded run. A standalone `last.pt` includes its
accepted historical best snapshot, so moving it to a new directory does not
discard the best model.

The experiment/model/optimizer/data settings and seed must match. Output paths,
runtime placement, and an increased total epoch budget (at most 100) may differ.
Data content/metadata fingerprint and implementation hash must match. A resumed
run with changed device, PyTorch version, or CPU thread count warns that exact
continuation is not guaranteed. CPU tests verified identical histories, model
weights, optimizer tensors, and RNG states for uninterrupted versus interrupted
and resumed training in the documented environment.

## Checkpoint schema v1

Only load trusted project checkpoints. Files contain state dictionaries and
primitive values, and use `torch.load(..., map_location="cpu", weights_only=True)`.
This avoids serializing a model class and supports CPU inference from GPU saves;
it does not make arbitrary untrusted files safe.

| Key | Stored value |
| --- | --- |
| `schema_version` | Integer `1` |
| `model_name` | `ConnectivityCNN_v1` |
| `model_config` | `{"dropout": 0.30}` (actual configured value) |
| `model_state_dict` | Exact saved weights |
| `optimizer_state_dict` | AdamW state, parameter groups, moments, step counters |
| `scheduler_state_dict` | `None`; no scheduler in v1 |
| `epoch` | Completed 1-based epoch |
| `best_val_loss` | Lowest accepted validation CE |
| `seed` | Model/training seed |
| `class_order` | `["TD", "ASD"]` |
| `data_release` | Synthetic placeholder or accepted production release ID |
| `git_commit` | Git SHA or null if unavailable |
| `config` | Fully resolved configuration |
| `checkpoint_id` | Model name + seed + epoch + first 12 characters of weight SHA-256 |
| `weights_sha256` | Full content hash, checked on load |
| `rng_state` | Python, NumPy, CPU/CUDA PyTorch and train-loader generator states |
| `early_stopping` | `best_epoch`, `bad_epochs` |
| `data_fingerprint` | Hash of matrices, integer labels, consumed metadata, release and missingness notes |
| `history` | Epoch CSV records through the saved epoch |
| `environment` | Python/PyTorch/NumPy, OS/device, threads, deterministic flags, git status |
| `implementation_sha256` | Content hash of all `model/*.py` files |
| `resolved_class_weights` | Null or train-computed `[TD, ASD]` weights |
| `best_snapshot` | In `last.pt`: complete best checkpoint without recursive nesting |

Hash identifiers are stable for the represented weights; renaming a file does
not change them. Not every logged epoch is retained as a separate file: best and
last are the two checkpoint artifacts. If exact historical intermediate weights
are needed later, that is a separately versioned retention choice.

## Inference and canonical CSV export

Direct inference reconstructs the model from the checkpoint:

```python
import torch
from model.checkpoint import load_model

model, checkpoint = load_model("results/task2_synthetic_v1/checkpoints/synthetic_smoke_v1/seed42/best.pt", device="cpu")
# x is a float32 torch.Tensor [B,1,116,116] from the accepted data adapter.
with torch.no_grad():
    logits = model(x)  # [B,2]: TD first, ASD second
```

The supplied sample CSV was generated with:

```bash
python -m model.train export --checkpoint results/task2_synthetic_v1/checkpoints/synthetic_smoke_v1/seed42/best.pt --splits train validation
```

Default destination:
`<prediction_dir>/<experiment_id>/predictions_seedXX.csv`.
`--output path/to/new.csv` overrides it. `--config` can provide relocated data
paths, but the loaded bundle must have the exact saved fingerprint. The model
architecture always comes from the checkpoint. Empty requested splits, unknown
split names, duplicate IDs, invalid labels, non-finite logits, and count mismatches
fail loudly. No rows are dropped based on confidence or correctness.

| CSV column | Meaning |
| --- | --- |
| `subject_id` | Exact participant ID from the loader; preserve as string in downstream readers |
| `split` | Canonical split name |
| `y_true` | Integer 0=TD, 1=ASD |
| `logit_td` | Raw model column 0 |
| `logit_asd` | Raw model column 1 |
| `seed` | Model/checkpoint seed |
| `checkpoint_id` | ID of the exact weights used |
| `site_id`, `age` | Optional recommended metadata, included by this adapter |

No probability column is authoritative; this exporter emits raw logits only.
Task 3/6 should recompute softmax/MSP, use `1 - MSP` for error and shift detection,
and fit temperature on calibration only. Positive error = incorrect; positive
shift = `shift_test`. Those evaluation algorithms remain owned by the other
tasks and are not duplicated here.

## Production handoff commands (after integration acceptance)

Copy/version `configs/cnn_v1.yaml`, point its data paths/release at Pair A's
accepted frozen dataset, and set a new experiment ID. The sample config below
assumes you saved that complete config as `configs/cnn_production_v1.yaml`.
No such real release/config is fabricated in this package.

```bash
python -m model.train train --config configs/cnn_production_v1.yaml --device cpu --seed 42 --stop-after-epochs 1
python -m model.train train --config configs/cnn_production_v1.yaml --device cuda --seed 42 --resume results/checkpoints/cnn_production_v1/seed42/last.pt
```

The resume path assumes `experiment_id: cnn_production_v1` and the default
checkpoint directory. Use the run's actual printed path if different. A CPU
pilot continued on GPU is supported but not promised bitwise identical. A CUDA
request fails clearly if no CUDA device/build is available; there is no silent
fallback. The CUDA smoke test is already present and executes automatically on
a CUDA-enabled host. GPU execution was not verified on this CPU-only host.

Freeze final allowed hyperparameters on train/validation before final test
analysis. Target five model seeds (for example 42-46); three minimum requires a
documented compute constraint. Keep the same frozen participant split across
seeds; changing `--seed` does not regenerate production splits. Record each seed's
run/config/commit in Pair C's production run manifest. Persist checkpoints outside
ephemeral Colab/Kaggle storage through configured output directories.

For each frozen production seed, export all required downstream splits:

```bash
python -m model.train export --checkpoint results/checkpoints/cnn_production_v1/seed42/best.pt --splits validation calibration id_test shift_test --device cuda
```

The CLI supports final-split export; it does not enforce the team's human
Checkpoint 3 freeze decision. Follow that project decision before examining
test predictions, metrics, or uncertainty results. No real final-split export
was performed during Task 2.

## Reproducibility and measured resources

Python, NumPy, and PyTorch are seeded. CUDA RNGs are seeded if available.
cuDNN benchmarking is disabled, deterministic mode is requested, and
`torch.use_deterministic_algorithms(True, warn_only=True)` exposes rather than
hides nondeterminism warnings. Train shuffling has a dedicated saved generator;
worker seeds are explicit. No persistent workers or stochastic augmentations
are used. `PYTHONHASHSEED` set inside Python affects future interpreters, not the
current one; this code does not depend on hash iteration order. If desired, set
it before launching a process for additional environment discipline.

Exact reproducibility across CPU/GPU types, PyTorch versions, worker counts, or
hardware is not promised. The tests establish the exact recorded CPU environment
only. Resume is at completed epoch boundaries; a mid-epoch crash restarts from
the previous atomic last checkpoint. Checkpoint/CSV updates are not a distributed
multi-process transaction; run each experiment/seed from only one writer.

The delivered 64+32 synthetic example used 2 CPU threads, batch size 32, and 12
epochs. Observed training-loop wall time was **10.77 seconds** and process peak
RSS **580.47 MiB** on this host. These are environment-specific observations,
not laptop/GPU guarantees. RSS includes Python/PyTorch, data, activations, caches,
and optimizer; it is not model-only memory. The raw float32 parameters occupy
65,736 bytes (64.20 KiB). Parameters + gradients + Adam first/second moments need
approximately 262,944 bytes (256.78 KiB), excluding activations/temporary buffers.
GPU peak allocation is null because CUDA was unavailable.

## Limitations and next owner responsibilities

- No accepted Task 4 release or live repository was supplied. Storage integration
  is specified and tested using reordered synthetic NPZ/manifest records, while
  real-data integration and existing-file merges remain Pair C/Pair A's checkpoint.
- There is no real-data model training, scientific performance estimate, split
  redesign, threshold fitting, temperature scaling, or OOD evaluation in Task 2.
- The arbitrary symmetric synthetic fixture proves wiring/optimization; it does
  not validate functional-connectivity biology, age/site shift, or generalization.
- No CUDA hardware was available. The GPU acceptance test is present and skipped
  with an explicit reason; run it on the intended GPU before production.
- The classifier is a computational neuroimaging prototype, not a diagnostic tool.
  Uncertainty is not a direct biomarker or a mechanistic neuroscience explanation.
- The optional MLP comparator, production multi-seed experiments, and final
  evaluation remain the responsibilities assigned in the shared specification.

## Verification references

The supplied project documents define the protocol. Implementation portability
was checked against primary PyTorch documentation (accessed 17 November 2026):

- [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

These references do not override the project's frozen architecture or interfaces.
