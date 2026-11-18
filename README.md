# AAI2_B2

AAI2_B2 studies how confidently a classifier trained on resting-state functional connectivity predicts autism spectrum disorder (ASD) versus typically developing (TD) controls in ABIDE I. The project uses time series from 116 AAL brain regions to build connectivity matrices. A convolutional neural network (CNN) predicts diagnosis, and the evaluation compares classification performance, error detection, distribution shift, and probability calibration.

## Project workflow

| Stage | Implementation and handoff |
| --- | --- |
| Dataset audit and split design | `src/audit_abide.py` audits metadata and ROI availability. The audit selected age shift A1, with participants under 12 in the shifted group and ages 12 through 25 in the in-distribution pool. [Audit setup](README_task1.md) · [Shift feasibility](report/shift_feasibility_v1.md) · [Split rules](configs/split_spec_v1.yaml) |
| Dataset preparation | The production pipeline will build and validate connectivity matrices, freeze the participant split manifest, and record the handling of constant ROI time series. [Decision log](report/decision_log_v1.md) |
| Model training and export | `model/` contains the CNN, training, checkpointing, and raw-logit export. The production runs will use the frozen dataset release. [Model setup](README_TASK2.md) · [Data and checkpoint contracts](report/model_handoff_v1.md) |
| Evaluation and analysis | `evaluation/` contains classification, calibration, error and shift detection, and participant-level uncertainty estimates. The final analysis will use the production predictions. [Evaluation guide](report/evaluation_handoff_v1.md) · [Metric specification](report/metric_spec_v1.md) |

`configs/` holds versioned settings, `experiments/` holds runnable experiment configurations, and `tests/` covers the audit, model, and evaluation. `report/` holds decisions and handoffs.

## Run the components

### Dataset audit

The audit uses Python 3.13 and the dependencies in `uv.lock`. From the project root, use a dedicated environment for the audit.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-audit
uv sync
uv run pytest -q tests/test_audit_contract.py
```

Tests that read an audit table run when `data/processed/audit_table_v1.csv` is available. To try the audit with synthetic inputs, use a temporary output root so the checked-in audit outputs and split design are preserved.

```bash
audit_run=$(mktemp -d)
mkdir -p "$audit_run/configs"
cp configs/data_source_v1.yaml configs/shift_rules_v1.yaml "$audit_run/configs/"
uv run python -m tests.make_synthetic_abide --out "$audit_run/synthetic_abide"
ABIDE_DATA_DIR="$audit_run/synthetic_abide" uv run python -m src.audit_abide --root "$audit_run"
```

### Model and evaluation

Install the evaluation dependencies in a Python virtual environment. For training and model tests, also install the appropriate PyTorch build and the dependencies from `requirements-task2.txt`. CPU and GPU setup instructions are in the [model quick start](README_TASK2.md).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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
