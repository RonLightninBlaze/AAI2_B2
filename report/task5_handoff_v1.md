# Task 5 experiment handoff: BrainNetCNN_small_v1

Updated 24 November 2026. This optional experiment belongs to **`experiment/brainnetcnn-task5`**, as clarified in decision 21. The main project model remains `ConnectivityCNN_v1`. The user requested the BrainNetCNN experiment specified in [the model comparison handoff](model_comparison_handoff_v1.md#proposed-brainnetcnn-experiment); decision 18 records its architecture version. The original Task 2 CNN and tests remain available.

## Scope and completion boundary

The Task 5 implementation covers release intake, a NONFINAL pilot, validation-only candidate selection, a frozen configuration and seed list, independent training, best/last checkpoints, interruption recovery, complete raw-logit exports, Task 3 ingestion, checksums, and training diagnostics. Real production completion still requires the accepted Task 4 ABIDE release. This checkout has no `data/` directory, cached real ROI time series, or accepted real connectivity archive. Historical audit aggregates do not supply those missing inputs.

The five-seed fabricated exercise is available in the Kaggle notebook's `synthetic` stage; it has not been completed as a retained experiment in this session. Its learning checks validate software; they cannot establish ASD performance, clinical generalization, architecture superiority, or meaningful OOD detection. No Task 6 temperature fitting, ECE, OOD scores or final-test accuracy is performed by the runner.

## Colab with Pair A’s Task 4 handoff

The [portable Colab notebook](../notebooks/run_brainnetcnn_colab.ipynb) reads the restricted release through the signed-in user's Google Drive. It contains model commit `a8d4f54` and the aggregate reference manifest from Pair A PR #1 at `a9560b3`. The [adapter](../scripts/brainnetcnn_colab.py) verifies all ten file hashes, stages the selected variant in runtime-local storage, and saves the plan, source fingerprints and training state in the user's separate Drive output folder. Start with the validation-only pilot. For production supply the team's dated decision for these release bytes, using the format documented in the notebook. Reconnect with the same paths and settings to resume. Regenerate the portable notebook with `python -m scripts.build_brainnetcnn_colab` when updating its adapter or pinned sources.

## Kaggle notebook

Use [notebooks/run_task5_kaggle.ipynb](../notebooks/run_task5_kaggle.ipynb) from the [experiment branch](https://github.com/RonLightninBlaze/AAI2_B2/tree/experiment/brainnetcnn-task5). The main computation belongs on Kaggle. Import that branch's notebook into Kaggle from GitHub (or upload the notebook file). Both notebooks default `REPO_REF` to `experiment/brainnetcnn-task5`; the Kaggle bootstrap checks out its Python modules, records the resolved commit and reuses that exact commit when restoring a run. A commit hash may replace the branch reference for a new pinned run. No Kaggle execution has been performed in this session.

The notebook's `production` stage denotes the experiment's complete run on accepted data. It does not change the project's main model or merge this branch into `main`.

Enable Internet for initial source/dependency access, select a GPU for training, and keep the notebook and participant-level inputs/outputs private. [Kaggle documentation](https://www.kaggle.com/docs/notebooks) describes notebook versioning and saved output reuse. The notebook preserves Kaggle's installed PyTorch/CUDA build, requires PyTorch >=2.6, and installs only the remaining [runtime dependencies](../requirements-kaggle.txt).

| Notebook setting | Behavior |
| --- | --- |
| `STAGE="prepare"` (default) | Verify the original Task 1 transfer and build/inspect a NONFINAL Task 4 release, with no training |
| `STAGE="pilot"` | Standalone two-epoch train/validation pilot and validation-only export |
| `STAGE="production"` | Require accepted real data, run full acceptance tests on Kaggle, tune on validation, freeze, train five seeds and verify exports |
| `STAGE="synthetic"` | Complete fabricated multi-seed workflow on Kaggle, marked NONFINAL |
| `TASK1_ARCHIVE`, `TASK1_ARCHIVE_SHA256` | Private attached ZIP made by the Colab helper, plus its expected hash; fill later |
| `RELEASE_INPUT` | Alternative: an already sealed Task 4 variant directory attached as private input |
| `ACCEPTANCE_RECORD` | External genuine keep/exclude sign-offs, used only while building a new accepted release |
| `RESUME_WORKSPACE` | Attached previous notebook-output directory containing the saved workspace |

All durable run state lives under `/kaggle/working/<WORKSPACE_NAME>`. The notebook also produces a ZIP and its SHA-256. This directory is temporary until the notebook version's outputs are saved: save outputs, confirm the files in the saved version, then download them or attach them as input to the next run. On resume keep `WORKSPACE_NAME` unchanged, restore the directory, and use the recorded Git commit so the frozen absolute paths and implementation digests match. A changed data release/configuration/implementation needs a new workspace. Do not assume a live runtime or GitHub notebook sync has backed up checkpoints.

The [Colab transfer notebook](../notebooks/export_task1_drive_to_kaggle.ipynb) reads the existing Drive audit and ROI files without rerunning Task 1. The user currently lacks access and will supply the location later. See [Task 4 readiness](task4_readiness_v1.md) for the repository evidence and unverified storage paths.

## Model and selection contract

`BrainNetCNN_small_v1` has **24,202** trainable parameters, compared with 16,434 for the preserved `ConnectivityCNN_v1`. The exact E2E/E2N/N2G design is implemented in [model/brainnetcnn.py](../model/brainnetcnn.py), with explicit dispatch in [model/registry.py](../model/registry.py). This is the project's small adaptation, not a reproduction of the published network. See the original [BrainNetCNN paper](https://www2.cs.sfu.ca/~hamarneh/ecopy/neuroimage2017.pdf) for the topology-based filter motivation.

Inputs remain signed, finite `float32 [B,1,116,116]` matrices in the accepted AAL order. Outputs remain raw `[B,2]` logits in `[TD,ASD]` order; there is no output softmax. Atlas-specific weights do not imply permutation invariance. Checkpoint schema version 1 remains compatible with old CNN checkpoints; `model_name` selects the architecture and checkpoint identifiers include that name.

The [predeclared tuning log](../experiments/tuning_log_v1.md) fixes two candidates and seed 42. Both use AdamW, unweighted cross-entropy, batch size 32, maximum 100 epochs, patience 10 and min_delta 0.0001. Choose the candidate with minimum reproduced best validation loss, with declaration order breaking exact ties. Then freshly initialize all five seeds: 42–46. A synthetic winner never substitutes for real-release tuning.

| Operation | Splits read | Changes weights or selection? |
| --- | --- | --- |
| Release integrity, IDs, label and structural checks | All five | Neither; no prediction metrics |
| Pilot and candidate optimization | train | Weights |
| Pilot/candidate validation and early stopping | validation | Checkpoint/candidate selection |
| Pilot export | validation only | Neither; NONFINAL |
| Production optimization and early stopping | train / validation respectively | Weights / checkpoint selection |
| Best-checkpoint reload validation | validation | Confirms selection; no new optimization |
| Frozen final inference | validation, calibration, id_test, shift_test | Neither; raw logits only |
| Task 3 schema ingestion | Exported IDs, splits, labels and logits | Neither; no metrics/calibration |

No data splitting, scaling, ROI reordering, anticorrelation removal, hard-participant filtering, or train+validation refit occurs in Task 5.

## Reproduce the NONFINAL exercise

Use the Kaggle notebook's `synthetic` stage. The CLI below is provided for execution inside the cloud checkout; do not run the main experiment on the local machine.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.task5_production fixture --output results/task5_brainnetcnn_nonfinal_v1
python -m experiments.task5_production run --config results/task5_brainnetcnn_nonfinal_v1/plan.yaml
python -m experiments.task5_production verify --config results/task5_brainnetcnn_nonfinal_v1/plan.yaml
```

The fixture command creates 96 invented participants: 32 train and 16 in each remaining split, balanced by diagnosis. It uses the existing deliberately learnable signed-block synthetic generator. Shift ages are metadata labels only; there is no designed OOD connectivity shift. Fixture creation refuses an existing directory; choose a new version for a new experiment.

Rerun `run` with the **unchanged** plan after interruption. It resumes unfinished epoch-boundary checkpoints, retains completed seeds, checks existing prediction bytes against fresh inference after an interrupted export, and records failures without hiding other seeds. A finalized package is verified read-only. Changes to plan, data or model/runner code require a new output directory. Checkpoints store optimizer and RNG state; hardware/version changes can still affect numerical reproducibility.

## Run after Task 4 is accepted

1. Build the paired release with [src/preprocessing.py](../src/preprocessing.py) from the actual audit and cached ROI files. Preserve the already approved silent-ROI keep/exclude policy and frozen A1 assignment. See [Task 4 readiness](task4_readiness_v1.md).
2. Supply the genuine dated team acceptance record to the producer and verify the selected variant's `release_manifest_v1.json`. Its hash identifies the artifact inventory, which includes the NPZ and split-manifest hashes. Production requires a real release marked ACCEPTED, complete provenance, and passing post-QC gates.
3. Copy [configs/brainnetcnn_production_v1.yaml](../configs/brainnetcnn_production_v1.yaml) to a new experiment plan; set `release_dir`, exact `release_sha256`, exact `manifest_sha256`, and a new `output_dir`. Keep the search, selection rule and planned seeds frozen before running. The supplied null hashes intentionally prevent accidental production training.

```bash
python -m src.release_validation data/processed/connectivity_release_v1/keep --require-accepted
python -m experiments.task5_production intake --config configs/brainnetcnn_production_v1.yaml
python -m experiments.task5_production run --config configs/brainnetcnn_production_v1.yaml
python -m experiments.task5_production verify --config configs/brainnetcnn_production_v1.yaml
```

The actual expected hash values come from the accepted release, not this document. The real release must rerun tuning; no fabricated or previously observed test result may determine the production setting. Repeat the entire process in a separately named package for an approved exclude-variant experiment. Never combine variants' checkpoints or fingerprints.

## Package inventory for Pair B

Paths are relative to the plan's output directory. They are grouped by experiment to avoid overwriting other models/releases; this maps the guide's logical inventory to the existing Task 2 checkpoint layout.

| Artifact | Contents |
| --- | --- |
| `predeclared_plan.json` | Full plan/base config, code/release digests and declaration timestamp |
| `intake_validation.json` | Exact per-split participant IDs, counts, release/manifest/NPZ hashes, matrix QC |
| `cpu_interface_validation.json` | One CPU batch passes the input/target/logit contract before optimization on the configured device |
| `pilot/validation_NONFINAL.csv` | Pilot validation-only export |
| `tuning_results.csv`, `frozen_selection.json` | Validation-only outcomes, chosen candidate and frozen seed list |
| `checkpoints/production/seedXX/best.pt` | Validation-selected schema-v1 checkpoint; immutable after seed completion |
| `checkpoints/production/seedXX/last.pt` | Last completed epoch, optimizer/RNG state, best snapshot and history |
| `checkpoints/production/seedXX/config_resolved.yaml`, `run_manifest.json` | Exact run configuration, source/environment, initialization hash, timing and memory |
| `logs/production_seedXX_epochs.csv` | Training/validation CE and balanced accuracy, LR, seed, accepted best epochs |
| `predictions/predictions_seedXX.csv` | Every requested participant exactly once, raw TD/ASD logits |
| `run_manifest_v1.csv`, `training_summary_v1.csv` | All attempted seeds/statuses and completed validation summaries |
| `figures/seedXX_learning_curve.png`, `overfitting_diagnostics_v1.md` | Loss/accuracy curves, selected epochs, validation seed spread and majority baseline |
| `seedXX_complete.json` | Frozen-selection hash, per-split coverage and per-seed artifact checksums |
| `seedXX_failure.json` when relevant | Failure evidence retained even after a later successful retry |
| `package_checksums.json` | Complete finalized checksum mapping and Task 3 ingestion result |

The prediction columns remain `subject_id, split, y_true, logit_td, logit_asd, seed, checkpoint_id` with optional `site_id, age`. Pair B receives the frozen split manifest/release identity, all completed prediction files and checksum inventory. `python -m evaluation.schema <predictions.csv>` ingests an individual export. The package verifier checks exact manifest coverage, labels, seeds, checkpoints and checksums without computing final metrics. This local automated ingestion is not a claim that another human pair has signed off.

Participant-level data, manifests and generated predictions remain in git-ignored `data/` or `results/`. Share real packages only through the team's approved private storage. Aggregate reports and fabricated fixtures can document software verification.

## Acceptance checks

Run the full suite in the Kaggle notebook, where it is mandatory before production. Local checks are limited to syntax, notebook structure, transfer/archive integrity and release schema/QC tests. A preliminary local training-suite run was interrupted during this session after showing a CLI-test failure; its final traceback/results were not retained across the runtime restart. It does not establish full-suite success, and the failure must be resolved if it recurs on Kaggle. No five-seed real or fabricated production package is claimed complete.

Retained lightweight validation: **24 tests passed in 4.81 seconds** in the branch preparation check: 13 release/schema/producer checks and 11 cloud-transfer/notebook checks. These checks do not import PyTorch or train a model. Changed Python files and notebook cells passed syntax parsing; both notebooks were checked for the experiment branch default and empty execution outputs. Full model/GPU/production acceptance and measured seed results remain for Kaggle.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
```

The original Task 2 tests are preserved. New tests cover explicit E2E weighted sums, parameter count, raw logits, learnability, gradients, exact checkpoint/resume equivalence, held-out mutation invariance, release corruption and alignment, production gating, multi-seed coverage, selected-checkpoint provenance, immutable exports, failed-seed retry, clean-process CLI ingestion, and checksum corruption. CUDA-only checks require GPU hardware. Real-audit checks require the absent participant-level audit table.

The production completion gate remains open until the accepted real release, real pilot, real candidate selection, five completed real seeds, complete real exports and receiving-pair acceptance are available. The implementation and NONFINAL evidence allow those remaining steps to run from a config without hidden notebook state.
