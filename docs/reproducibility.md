# Reproducing the project

Across its result branches, this repository contains the analysis code,
experiment definitions, notebooks, synthetic fixtures, and selected aggregate
outputs. The `main` branch does not contain the Task 6 runner; it is available
on `pair-b-task-6-nyu-site-shift`. The repository does not contain the
ABIDE-I participant-level inputs or private production releases. Reproducing a
scientific result therefore requires the same source release and the matching
manifests and predictions, or rebuilding them from ABIDE-I under the applicable
data-use terms.

## 1. Set up the environment

Use Python 3.12 as the recorded baseline (`report/tested_environment_v1.txt`).
Create an isolated environment, install a PyTorch wheel appropriate for the
machine, then install the project dependencies:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install "torch>=2.6,<3"
python -m pip install -r requirements.txt
```

For GPU runs, install the matching CUDA-enabled PyTorch build instead of the
generic example above. See [README_TASK2.md](../README_TASK2.md) for CPU/GPU
setup and model commands. The requirements file records supported version
ranges; the tested-environment record and experiment manifests provide the
resolved versions and run-specific provenance.

## 2. Obtain and prepare ABIDE-I

The source is ABIDE I with the PCP/C-PAC, filtered-no-global, AAL ROI time
series defined in `configs/data_source_v1.yaml`. The dataset audit uses the
Nilearn ABIDE fetch workflow. Follow the source dataset's access terms and keep
downloaded participant files in the ignored `data/` directory.

```bash
python -m src.audit_abide
python -m src.preprocessing
```

The first command audits metadata and ROI availability and writes the frozen
split design. The second builds the paired `keep` and `exclude` connectivity
releases. The default release is under
`data/processed/connectivity_release_v1/`; use a new versioned output directory
for a new build. Details and input overrides are in
[README_task1.md](../README_task1.md), [the dataset contract](../report/dataset_contract_v1.md),
[the data QC report](../report/data_qc_report_v1.md), and [the decision log](../report/decision_log_v1.md).

Participant-level matrices and split manifests stay in local or institutionally
approved storage. Do not add them to Git. A new release is not accepted merely
because preprocessing completed: the documented QC gates and external
acceptance record must also be satisfied.

## 3. Train the model

For a software-only example, train the synthetic fixture with a fresh run ID:

```bash
python -m model.train train \
  --config experiments/synthetic_smoke_v1.yaml \
  --device cpu \
  --run-id synthetic_smoke_local_v1
```

This checks the training interface; it is not scientific evidence. Real-data
training consumes an accepted Task 4 release. The `ConnectivityCNN_v1`
training and export workflow is documented in
[README_TASK2.md](../README_TASK2.md) and
[the model handoff](../report/model_handoff_v1.md). The BrainNetCNN age-shift
experiment is documented on `experiment/brainnetcnn-task5`; the NYU workflow
and its limits are described in the [site-shift procedure on its branch](https://github.com/RonLightninBlaze/AAI2_B2/blob/pair-b-task-6-nyu-site-shift/docs/site_shift_nyu_v1.md).

## 4. Regenerate Task 6 tables, reports, and figures

The Task 6 runner is currently available on
`pair-b-task-6-nyu-site-shift`, not on `main`. Switch to that branch before
running it. The runner reads the frozen split manifest, its Task 4 release
manifest, and the Task 5 run manifest with the prediction CSVs named by that
manifest. It checks hashes and provenance, then writes aggregate tables,
reports, and figures. The participant-level prediction files and manifests
must be supplied from the matching private run. Use fresh output locations or
pass `--overwrite` only when intentionally replacing an existing run.

```bash
python -m scripts.run_final_analysis \
  --manifest <split_manifest_v1.csv> \
  --release-manifest <release_manifest_v1.json> \
  --run-manifest <run_manifest_v1.csv> \
  --config configs/evaluation_v1.yaml \
  --out-dir results/task6_reproduction \
  --report-dir report/task6_reproduction \
  --run-manifest-out experiments/task6_reproduction_run_manifest.json
```

The final analysis entry point is `scripts/run_final_analysis.py`; aggregation
and plotting are implemented in `analysis/`. The command regenerates the
tables and figures from the supplied inputs. It does not recreate upstream
training or derive a new data release. See
[final analysis integration on the runner branch](https://github.com/RonLightninBlaze/AAI2_B2/blob/pair-b-task-6-nyu-site-shift/docs/final_analysis_integration_v1.md)
for manifest contracts, integrity checks, and output names.

Selected aggregate Task 6 artifacts are committed on the result branches. The
NYU branch additionally records its cohort restriction, sample counts, and
exploratory status in [the NYU interpretation report](https://github.com/RonLightninBlaze/AAI2_B2/blob/pair-b-task-6-nyu-site-shift/report/task6_brainnetcnn_nyu_site_shift_20261130/final_results_interpretation_v1.md).
To identify which branch contains each result set, see [the branch guide](branch_guide.md).

## 5. Repository map

| Path | Contents |
| --- | --- |
| `src/` | ABIDE audit, preprocessing, and release construction. |
| `model/` | ConnectivityCNN training and prediction export. |
| `evaluation/` | Frozen metric, calibration, uncertainty, and OOD evaluation code. |
| `analysis/` | Task 6 provenance validation, aggregation, reporting, and plots (runner branch). |
| `configs/` | Versioned split, preprocessing, model, and evaluation settings. |
| `experiments/` | Synthetic runs and model experiment configurations. |
| `notebooks/` | Colab/Kaggle workflows for data access and compute handoffs. |
| `tests/` | Contract and synthetic-fixture tests. |
| `report/`, `docs/` | Decisions, handoffs, scientific interpretation, and run instructions. |
| `results/` | Selected aggregate and synthetic results; local generated outputs are ignored. |

`data/`, model checkpoints, and local participant-level prediction inputs are
not repository inputs. The scientific note PDF is a separate deliverable and
remains ignored by the existing `*.pdf` rule. The generated `.quarto/` cache is
also ignored.
