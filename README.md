# AAI2_B2

This project studies out-of-distribution detection and model uncertainty in an ASD-vs-TD classifier trained on ABIDE I resting-state functional connectivity. The [shared handoff specification](AAI_B2_Project_Handoff_Specification.pdf) defines the interfaces and protocol for both project blocks.

## Block 1 handoffs

| Task | Pair | Handoff | Repository status |
| --- | --- | --- | --- |
| 1 | A | Dataset audit and experimental split design | Pending integration under `data_pipeline/` |
| 2 | B | CNN architecture and training prototype | Available in `model/` and [the Task 2 handoff](report/model_handoff_v1.md) |
| 3 | C | Evaluation protocol and metric prototypes | Available in `evaluation/` and [the Task 3 handoff](report/evaluation_handoff_v1.md) |

The group accepts the Block 1 handoffs at Checkpoint 1 before starting the production data pipeline, training, and final evaluation in Block 2.

## Task 2 model prototype

The [Task 2 quick start](README_TASK2.md) covers installation, CPU smoke tests, and sample outputs. The [model handoff](report/model_handoff_v1.md) documents the training and resume commands, checkpoint schema, and raw-logit export for Task 5.

`requirements.txt` installs the evaluation dependencies. Install the appropriate PyTorch build and `requirements-task2.txt` to enable the model tests as well. Run `python -m pytest -q` from the repository root to test the installed components, or `python -m pytest tests/task2 -q` for the model suite specifically.

## Task 3 evaluation prototype

Task 3 provides reusable evaluation modules, a synthetic logits fixture, the frozen metric configuration, and a clean-process acceptance procedure. See the [Task 3 execution guide](Task_3_Detailed_Execution_Guide.pdf) for its scope and deliverables.

### Quick start (from this directory)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.task3_acceptance --out-dir results/task3_acceptance_v1
```

The acceptance runner uses the Task 3 guide's default **2,000 bootstrap resamples per seed**, generates CSVs and figures, checks temperature invariance, and produces `results/task3_acceptance_v1/acceptance_summary.json` with file hashes and reproducibility metadata. To smoke-test faster without producing report-quality bootstrap intervals, add `--resamples 100` and select a distinct output directory.

**Read these first:** `report/metric_spec_v1.md` (formulas, directions, undefined cases), `report/evaluation_handoff_v1.md` (all API/CLI calls and receiving-pair checklist), and `report/task3_acceptance_v1.md` (what is and is not validated). The frozen configuration is `configs/evaluation_v1.yaml`.

### Modules

| File | Component |
|---|---|
| `evaluation/schema.py` | Prediction CSV contract / leakage checks |
| `evaluation/probabilities.py` | Stable two-logit softmax, MSP, `1-MSP` |
| `evaluation/classification.py` | Balanced accuracy, diagnostic ROC-AUC, macro F1, sensitivity, specificity, confusion matrix |
| `evaluation/detection.py` | Prediction-error and ID-vs-shift AUROC/AP; TD/ASD shift checks |
| `evaluation/selective.py` | Risk–coverage, discrete AURC |
| `evaluation/calibration.py` | NLL, binary Brier, five-bin confidence-quantile ECE, reliability |
| `evaluation/temperature.py` | Per-seed T fit on calibration only; before/after metrics, invariant |
| `evaluation/bootstrap.py` | Participant bootstrap CIs; independent seed summary |
| `evaluation/plots.py` | ROC/PR plots and MSP distributions |
| `scripts/task3_acceptance.py` | Synthetic end-to-end acceptance runner |

Canonical predictions require `subject_id,split,y_true,logit_td,logit_asd,seed,checkpoint_id`; `0=TD`, `1=ASD` and logits in that order. Error detection positive = incorrect, shift detection positive = `shift_test`; score = `1-MSP`. Fit temperature on `calibration`, **never on test sets**. No model selection, threshold tuning, or changed cohort based on held-out metrics.

### Clean handoff

Pair B independently runs the tests and acceptance runner from a new environment, records the tested git commit and dependency versions, and verifies that **real** exported predictions align with Pair A's frozen split manifest. The Task 3 synthetic checks do not establish validity of the ABIDE cohort, CNN accuracy, clinical significance, or real-data distribution-shift results. The team accepts the Block 1 handoff at integration Checkpoint 1; final scientific analysis is Task 6.
