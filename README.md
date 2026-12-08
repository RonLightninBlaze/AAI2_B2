# AAI2_B2: OOD detection with ABIDE I

This project studies how well autism spectrum disorder (ASD) versus typically developing (TD) classifications generalize when resting-state functional connectivity shifts across age or acquisition site. Each participant is represented by a connectivity matrix built from time series in 116 AAL brain regions. The evaluation covers classification, uncertainty-based error and OOD detection, and probability calibration.

## What the experiments found

The primary `ConnectivityCNN_v1` model had weak OOD detection performance on the age-shift experiment. BrainNetCNN gave stronger results on that comparison, motivating a connectome-specific architecture. The later NYU held-out-site experiment is exploratory: NYU participants had appeared in the earlier age-split data, and model confidence changed little between its ID and NYU groups. It therefore does not establish a clean test on a genuinely unseen site. See the [result interpretation and branch guide](docs/branch_guide.md) for the scope of each result set.

## Quick start

Use Python 3.12 as the recorded baseline. Create an environment, install a PyTorch build suitable for your CPU/GPU, then install the project requirements:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
# Install a suitable PyTorch CPU/CUDA build as described in README_TASK2.md.
python -m pip install -r requirements.txt
```

For CUDA, install the matching PyTorch build instead of the generic example above. See [model setup](README_TASK2.md) for the CPU/GPU instructions and the [tested environment record](report/tested_environment_v1.txt).

For a local data audit and connectivity build, obtain ABIDE I according to its data-use terms, then run:

```bash
python -m src.audit_abide
python -m src.preprocessing
```

The complete data, training, and Task 6 reproduction workflow is in [Reproducing the project](docs/reproducibility.md). The audit and model handoffs are also available in [README_task1.md](README_task1.md), [README_TASK2.md](README_TASK2.md), and [Task 4 readiness](report/task4_readiness_v1.md).

## Results and branches

| Result line | Branch | Use |
| --- | --- | --- |
| Primary age-shift results | `main` | Accepted `ConnectivityCNN_v1` analysis. |
| BrainNetCNN age-shift comparison | `experiment/brainnetcnn-task5` | Architecture comparison and corresponding Task 6 outputs. |
| NYU held-out-site extension | `pair-b-task-6-nyu-site-shift` | Exploratory site-shift analysis and interpretation. |

These lines should be read as separate experiments. The NYU branch does not replace the primary result. [Branch guide](docs/branch_guide.md) records the remaining historical refs and cleanup recommendations.

## Project layout

| Path | Contents |
| --- | --- |
| `src/` | ABIDE metadata audit, preprocessing, and release construction. |
| `model/` | ConnectivityCNN training and prediction export. |
| `evaluation/` | Frozen metrics for classification, calibration, uncertainty, and OOD detection. |
| `analysis/` | Task 6 provenance checks, summaries, reports, and plots. |
| `configs/` | Versioned data, split, model, and evaluation settings. |
| `experiments/` | Model experiment definitions and synthetic run configuration. |
| `notebooks/` | Colab and Kaggle workflows for data access and compute handoffs. |
| `tests/` | Contract checks and synthetic fixtures. |
| `report/`, `docs/` | Decisions, handoffs, interpretations, and reproducibility instructions. |

## Data and generated files

ABIDE I is obtained through the configured Nilearn PCP/C-PAC, filtered-no-global, AAL workflow. Downloaded data and participant-level releases, manifests, predictions, and checkpoints stay in local or approved private storage; they are not checked into Git. The repository contains selected aggregate result artifacts and synthetic fixtures. New generated data and results are ignored by default.

PDFs are ignored by Git. Keep the scientific note PDF as a separate deliverable; this repository README covers the code and experiment provenance.
