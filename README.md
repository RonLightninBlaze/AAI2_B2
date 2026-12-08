# AAI2_B2: OOD detection with ABIDE I

This project asks whether an autism spectrum disorder (ASD) versus typically developing (TD) classifier trained on resting-state functional connectivity remains reliable under distribution shift. Each participant is represented by an N×N connectivity matrix derived from time series in 116 AAL brain regions. The evaluation covers diagnosis classification, error detection, out-of-distribution (OOD) detection, and probability calibration.

## Findings at a glance

The primary `ConnectivityCNN_v1` model performed poorly at detecting the age-shifted group from confidence scores. BrainNetCNN produced stronger results in the age-shift comparison. The NYU held-out-site experiment is exploratory: NYU participants had appeared in the preceding age-split experiment, and confidence changed little between its ID and NYU groups. It does not establish generalization to a genuinely unseen site. The study guide and result reports give the fuller scientific interpretation.

## Result branches

| Result line | Branch | Scope |
| --- | --- | --- |
| Primary age-shift analysis | `main` | Accepted `ConnectivityCNN_v1` results. |
| BrainNetCNN age-shift comparison | `experiment/brainnetcnn-task5` | Separate model comparison and Task 6 results. |
| NYU held-out-site extension | `pair-b-task-6-nyu-site-shift` | Exploratory site-shift analysis. |
| Legacy run history | `archive/legacy-pair-b-task6` | Archived earlier real-data run; retain for provenance. |

Use [the branch guide](docs/branch_guide.md) to understand which files and results belong to each line. The NYU extension is not a replacement for the primary analysis.

## Environment setup

Use Python 3.12 as the recorded baseline. From the repository root, create a virtual environment and install PyTorch appropriate for the machine before the common requirements:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Install a CPU or CUDA PyTorch build as described in README_TASK2.md.
python -m pip install -r requirements.txt
```

See [README_TASK2.md](README_TASK2.md) for PyTorch installation details and [the tested environment record](report/tested_environment_v1.txt) for recorded versions. `requirements.txt` defines supported version ranges; run manifests record resolved software and run provenance.

## Rebuild the ABIDE I release

The configured source is ABIDE I PCP/C-PAC, filtered-no-global, AAL ROI time series (`configs/data_source_v1.yaml`). The audit downloads the selected ROI files on first use and writes an aggregate audit and frozen split design. The preprocessing command builds paired `keep` and `exclude` connectivity releases:

```bash
python -m src.audit_abide
python -m src.preprocessing
```

The default release is under `data/processed/connectivity_release_v1/`. Use a new versioned output directory for each rebuild. New releases are NONFINAL until their QC gates and external acceptance record are complete. See [README_task1.md](README_task1.md), [the dataset contract](report/dataset_contract_v1.md), [the data QC report](report/data_qc_report_v1.md), and [the decision log](report/decision_log_v1.md) for data access, input overrides, split rules, and acceptance details.

ABIDE participant-level data, connectivity matrices, split manifests, predictions, and checkpoints must stay in approved private storage. The repository does not include them as current project inputs. Check archived branch contents and applicable data-use terms before sharing the entire Git history.

## Train and evaluate

The baseline CNN trains from the generated configs after Task 4 release acceptance:

```bash
python -m model.train train --config data/processed/connectivity_release_v1/keep/train.yaml
python -m model.train train --config data/processed/connectivity_release_v1/exclude/train.yaml
```

The same runner exports predictions from each selected checkpoint. See the [model handoff](report/model_handoff_v1.md) for checkpoint paths, resume, export, and prediction contracts. BrainNetCNN training and the NYU rerun are on their respective branches; their notebooks, frozen configs, and result handoffs are linked from [the branch guide](docs/branch_guide.md).

The Task 6 runner is currently on `pair-b-task-6-nyu-site-shift`, not `main`. Switch to that branch to use it; it regenerates aggregate tables, reports, and figures from a matching split manifest, Task 4 release manifest, Task 5 run manifest, and the prediction files named by that manifest:

```bash
git switch pair-b-task-6-nyu-site-shift
python -m scripts.run_final_analysis \
  --manifest <split_manifest_v1.csv> \
  --release-manifest <release_manifest_v1.json> \
  --run-manifest <run_manifest_v1.csv> \
  --config configs/evaluation_v1.yaml \
  --out-dir results/task6_reproduction \
  --report-dir report/task6_reproduction \
  --run-manifest-out experiments/task6_reproduction_run_manifest.json
```

Use the exact manifests and predictions from the run being reproduced; Task 6 checks their recorded hashes and provenance. These participant-level inputs must be available locally and are not included on `main`. [The reproduction guide](docs/reproducibility.md) documents the full sequence and expected outputs; [final analysis integration on the runner branch](https://github.com/RonLightninBlaze/AAI2_B2/blob/pair-b-task-6-nyu-site-shift/docs/final_analysis_integration_v1.md) describes the input contracts and integrity checks.

For an offline software smoke check with synthetic predictions, run:

```bash
python -m scripts.task3_acceptance --resamples 100 --out-dir results/evaluation_smoke
```

This reduced-resample synthetic check is not a scientific result. Keep the frozen 2,000-resample setting for reported analyses.

## Key data and evaluation rules

- Matrix inputs are `float32` with shape `[N, 1, 116, 116]`.
- Labels and logits use `[TD, ASD]`: `y_true=0` is TD and `y_true=1` is ASD.
- The manifest assigns participants to `train`, `validation`, `calibration`, `id_test`, or `shift_test`. Use validation for model selection, calibration for temperature fitting, and keep both test splits for final evaluation.
- Error and shift detection use `1 - MSP` (maximum softmax probability); probabilities are recomputed from raw logits.

See [the metric specification](report/metric_spec_v1.md) and [the evaluation handoff](report/evaluation_handoff_v1.md) for definitions and statistical conventions.

## Repository map

| Path | Contents |
| --- | --- |
| `src/` | ABIDE audit, preprocessing, and release construction. |
| `model/` | ConnectivityCNN training and prediction export. |
| `evaluation/` | Frozen classification, calibration, uncertainty, and OOD metrics. |
| `analysis/` | Task 6 provenance validation, aggregation, reporting, and plots (runner branch). |
| `configs/` | Versioned data, split, model, and evaluation settings. |
| `experiments/` | Model experiment definitions and synthetic run configuration. |
| `notebooks/` | Colab and Kaggle workflows for data access and compute handoffs. |
| `tests/` | Contract checks and synthetic fixtures. |
| `report/`, `docs/` | Decisions, handoffs, scientific interpretation, and reproducibility instructions. |
| `results/` | Selected aggregate and synthetic results; newly generated outputs are ignored. |
