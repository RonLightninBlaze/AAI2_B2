# AAI2_B2

AAI2_B2 studies how confidently a classifier trained on resting-state functional connectivity predicts autism spectrum disorder (ASD) versus typically developing (TD) controls in ABIDE I. The project uses time series from 116 AAL brain regions to build connectivity matrices. A convolutional neural network (CNN) predicts diagnosis, and the evaluation compares classification performance, error detection, distribution shift, and probability calibration.

## Project workflow

| Stage | Implementation and handoff |
| --- | --- |
| Dataset audit and split design | `src/audit_abide.py` audits metadata and ROI availability. The audit selected age shift A1, with participants under 12 in the shifted group and ages 12 through 25 in the in-distribution pool. [Audit setup](README_task1.md) · [Shift feasibility](report/shift_feasibility_v1.md) · [Split rules](configs/split_spec_v1.yaml) |
| Dataset preparation | `src/preprocessing.py` builds connectivity matrices, assigns age-based splits, and writes paired releases for the silent-ROI comparison. [Dataset preparation commands](#prepare-the-datasets) |
| Model training and export | `model/` contains the CNN, training, checkpointing, and raw-logit export. The production runs will use the frozen dataset release. [Model setup](README_TASK2.md) · [Data and checkpoint contracts](report/model_handoff_v1.md) |
| Evaluation and analysis | `evaluation/` contains classification, calibration, error and shift detection, and participant-level uncertainty estimates. `analysis/` wraps them into the final runner, which will use the production predictions when Task 4/5 inputs arrive. [Evaluation guide](report/evaluation_handoff_v1.md) · [Metric specification](report/metric_spec_v1.md) · [Final analysis integration](docs/final_analysis_integration_v1.md) |

The accepted release uses the A1 age shift. A separate exploratory NYU held-out-site extension, including its rebuild and retraining steps, is documented in [NYU site-shift procedure](docs/site_shift_nyu_v1.md).

`configs/` holds versioned settings, `experiments/` holds runnable experiment configurations, and `tests/` covers the audit, model, and evaluation. `report/` holds decisions and handoffs.

The current branch develops the exploratory NYU site-holdout workflow while retaining the accepted A1 age-split results. It also includes the optional `BrainNetCNN_small_v1` Task 5 implementation and its reproducible pilot, validation-only search, configuration freeze, five-seed training and checked raw-logit export. The project's main setup remains `ConnectivityCNN_v1`. See the [model comparison handoff](report/model_comparison_handoff_v1.md), [Task 5 experiment handoff](report/task5_handoff_v1.md), and [Task 4 readiness](report/task4_readiness_v1.md).

## Setup

Run the commands from the project root. The audit and evaluation share one Python environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training and model tests also require a CPU or GPU build of PyTorch. [Model setup](README_TASK2.md)

### Task 5: BrainNetCNN training

**For the new NYU held-out-site experiment, use [run_task5_task6_colab.ipynb](notebooks/run_task5_task6_colab.ipynb) in Colab.** Set `SOURCE_RELEASE_DIR` to the existing `connectivity_release_v1` folder in Drive, which contains `keep/`, `exclude/`, and `release_info_v1.json`. The notebook verifies its checksums and derives the site-specific Task 4 candidate from its precomputed connectivity matrices; the original AAL time series are not needed. This source release contains the A1 age-limited cohort (ages below 12 and 12 through 25), so the site analysis does not represent all-age ABIDE-I. The notebook trains Task 5 on a GPU and can run Task 6 from the resulting manifests and prediction CSVs in the same session. Since this GitHub repository is private, the notebook requests a hidden, read-only GitHub token at runtime and does not save it. Task 6 is CPU-bound and small-data; Colab mainly avoids moving files and is not guaranteed to make that stage faster. The notebook defaults to a NONFINAL pilot. Five-seed production requires the team's external Task 4 acceptance record for both derived release variants; the notebook does not create that approval. This NYU analysis remains exploratory because NYU participants appeared in the earlier age-split experiment.

**For the restricted Task 4 Drive release, open [run_brainnetcnn_colab.ipynb](notebooks/run_brainnetcnn_colab.ipynb) in Colab.** Use the Google account with Viewer access. Put a shortcut named `connectivity_release_v1` in My Drive, choose a GPU runtime, and run all cells. The notebook bundles the experiment code and verifies the ten files against the reviewed Pair A PR #1 inventory. Its default two-epoch pilot writes checkpoints and validation results to `My Drive/AAI2_BrainNetCNN/keep/pilot/run`. The production setting uses the existing five-seed runner after the team freezes the release. See the notebook’s last cell for the freeze record and resume settings.

For Kaggle, use [notebooks/run_task5_kaggle.ipynb](notebooks/run_task5_kaggle.ipynb) from the `experiment/brainnetcnn-task5` GitHub branch and select a GPU. Both the Kaggle notebook and Colab transfer helper default to that branch. The notebook records the resolved commit and supports preparation, a two-epoch pilot, five-seed production, and saved-output resume. Here, “production” means the experiment's complete run on accepted data; it does not promote BrainNetCNN to the main project model. The local machine is only for editing and lightweight checks.

The raw ROI cache and historical Task 1 audit were configured under `MyDrive/abide_data` and `MyDrive/AAI2_B2/data/processed/audit_table_v1.csv`. They are needed only for workflows that rebuild connectivity from raw scans. The NYU Colab workflow above uses the existing verified connectivity release instead. For the Kaggle transfer workflow, use [the Colab transfer helper](notebooks/export_task1_drive_to_kaggle.ipynb) to create a private, checksummed archive; the Kaggle notebook also accepts a sealed Task 4 release. [Storage evidence and transfer instructions](report/task4_readiness_v1.md)

The [production plan](configs/brainnetcnn_production_v1.yaml) predeclares two validation-only candidates and seeds 42–46. Fill its release hashes only after Task 4 acceptance. The runner refuses unchecked releases, protects completed checkpoints and exports, and validates all predictions through the Task 3 schema without computing final-test metrics.

The following commands are the notebook's underlying CLI, for the Kaggle runtime:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.task5_production intake --config configs/brainnetcnn_production_v1.yaml
python -m experiments.task5_production run --config configs/brainnetcnn_production_v1.yaml
python -m experiments.task5_production verify --config configs/brainnetcnn_production_v1.yaml
```

For a complete fabricated systems exercise before real data are available, select `STAGE="synthetic"` in the Kaggle notebook. Equivalent runtime commands are:

```bash
python -m experiments.task5_production fixture --output results/task5_brainnetcnn_nonfinal_v1
python -m experiments.task5_production run --config results/task5_brainnetcnn_nonfinal_v1/plan.yaml
```

Use a new fixture directory for a repeat. An unchanged `run` command resumes an interrupted package. The [handoff](report/task5_handoff_v1.md) maps all checkpoints, logs, learning curves, manifests and checksums for Pair B.

## Run the components

### Dataset audit

Run the audit contract tests with `python -m pytest -q tests/test_audit_contract.py`. [ABIDE I audit guide](README_task1.md)

Tests that read an audit table run when `data/processed/audit_table_v1.csv` is available. To try the audit with synthetic inputs, use a temporary output root so the checked-in audit outputs and split design are preserved.

```bash
audit_run=$(mktemp -d)
mkdir -p "$audit_run/configs"
cp configs/data_source_v1.yaml configs/shift_rules_v1.yaml "$audit_run/configs/"
python -m tests.make_synthetic_abide --out "$audit_run/synthetic_abide"
ABIDE_DATA_DIR="$audit_run/synthetic_abide" python -m src.audit_abide --root "$audit_run"
```

### Prepare the datasets

After auditing ABIDE I, build both datasets from the same audit table and cached ROI time series.

```bash
python -m src.preprocessing
```

The command uses `data/processed/audit_table_v1.csv`, the shift and split rules in `configs/`, and the ROI files in `ABIDE_DATA_DIR` or `data/raw/`. Use `--audit`, `--raw-dir`, and `--split-spec` for inputs outside those paths. It writes to `data/processed/connectivity_release_v1/` by default. Use a new directory name with `--output-dir` for each new release.

- `keep/` retains affected participants and fills the undefined correlation entries symmetrically with zero. The recorded flat ROI indices are one-based AAL column numbers.
- `exclude/` filters participants with any flat ROI across all splits by default. Use `--exclude-scope train` to filter just the training set and keep the same validation, calibration, and test sets for both runs.
- Both variants reuse one assignment generated by sorting participant IDs, shuffling within each diagnosis with the declared seed, and rounding split counts by largest remainder. Each variant includes its own saved matrices, split manifest, exclusions, and model config. The release metadata records the chosen exclusion scope, split counts, and hashes of the audit and split rules.

New builds also contain `release_manifest_v1.json`, input/source checksum inventories, and matrix/post-QC gate evidence. Builds are NONFINAL by default. An actual external `--acceptance-record` JSON with separate dated `keep` and `exclude` Pair A/B/C sign-offs can mark a new release accepted after all checks pass. Existing releases are immutable; use a new version for acceptance/rebuilds. [Readiness and remaining evidence](report/task4_readiness_v1.md)

Use the generated model configs to train from the saved datasets. Their release IDs and run IDs also identify the corresponding checkpoints.

```bash
python -m model.train train --config data/processed/connectivity_release_v1/keep/train.yaml
python -m model.train train --config data/processed/connectivity_release_v1/exclude/train.yaml
```

Export each run from its own checkpoint. For example, the keep run with the default seed uses the following command.

```bash
python -m model.train export \
  --checkpoint results/checkpoints/connectivity_release_v1_keep/seed42/best.pt \
  --splits calibration id_test shift_test
```

The model reads the saved dataset with the same loader for training, resume, and export. Evaluate each variant's prediction CSV on its own. For a direct comparison after excluding participants from all splits, use the held-out participants common to both runs. [Cohort and preprocessing decisions](report/decision_log_v1.md)

### Model and evaluation

Run the evaluation smoke check on the supplied synthetic predictions.

```bash
python -m scripts.task3_acceptance --resamples 100 --out-dir results/evaluation_smoke
```

With PyTorch and the model dependencies installed, run the model tests and a synthetic training job.

```bash
python -m pytest -q tests/task2
python -m model.train train --config experiments/synthetic_smoke_v1.yaml --device cpu --run-id synthetic_smoke_local_v1
```

## Data and prediction contracts

- The model takes `float32` connectivity matrices with shape `[N, 1, 116, 116]`. Its two logits are ordered TD, ASD, with labels `0` and `1` respectively.
- The manifest assigns each participant to one of `train`, `validation`, `calibration`, `id_test`, or `shift_test`. Validation is used for model selection. Fit temperature on the calibration split and reserve the two test sets for evaluation.
- Prediction CSVs include `subject_id`, `split`, `y_true`, `logit_td`, `logit_asd`, `seed`, and `checkpoint_id`. Error and shift detection use one minus maximum softmax probability.
- Keep participant-level inputs, split manifests, and production outputs local under `data/` and `results/`. The versioned results contain aggregate audit evidence and a synthetic model run.
