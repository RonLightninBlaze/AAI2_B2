# AAI B2 — Evaluation handoff to Pair B (Task 6)

**From:** Pair C (Task 3, Block 1). **To:** Pair B (Task 6, Block 2).  
**Status:** Synthetic implementation verified; **real-data integration pending** the frozen Task 4 manifest and Task 5 logits.  
**Authoritative references:** Shared project specification v1.0; Task 3 execution guide v1.0; frozen `configs/evaluation_v1.yaml`; companion `report/metric_spec_v1.md`.

## 1. Exact project entry points

All commands must be issued **from the project repository root** in a Python environment with `requirements.txt` installed. Prefer a fresh environment for Checkpoint 1 acceptance:

```bash
python -m venv .venv
source .venv/bin/activate     # Linux/macOS; activate appropriately on other OS
python -m pip install -r requirements.txt
python -m pytest -q
python -m evaluation.schema tests/fixtures/synthetic_predictions_v1.csv
python -m scripts.task3_acceptance --out-dir results/task3_acceptance_v1
```

The last command uses **2,000 participant-bootstrap resamples per seed by default**, generates an audited JSON summary, CSVs and four proof-of-integration PNGs, and fails on structural/metric/invariance errors. For a fast exploratory smoke check: `python -m scripts.task3_acceptance --resamples 100 --out-dir results/acceptance_smoke`. Lowering resamples is for testing only, not for the final reported CI. The acceptance runner is **synthetic-fixture-specific** and must not be used to assert expected numerical results on real ABIDE participants.

Expected fixture acceptance: **72 prediction rows, 36 distinct synthetic subjects, two seeds (3,17)**, 12 participants per seed in each of `calibration`, `id_test`, `shift_test`; 10 defined binary MSP temperature-invariance checks. See `report/task3_acceptance_v1.md` for the acceptance record.

## 2. Required files and ownership

| File | Contents / owner |
|---|---|
| `evaluation/schema.py` | Prediction contract validation. |
| `evaluation/probabilities.py` | Stable softmax, probabilities, MSP, correctness, detection scores. |
| `evaluation/classification.py` | ASD-vs-TD classification metrics. |
| `evaluation/detection.py` | Error detection and shift detection, including TD/ASD subgroup checks. |
| `evaluation/selective.py` | Risk–coverage curve and discrete AURC. |
| `evaluation/calibration.py` | NLL, binary Brier, five-bin quantile ECE, reliability plot. |
| `evaluation/temperature.py` | Calibration-only temperature fit, pre/post test reports and binary ranking invariance. |
| `evaluation/bootstrap.py` | Participant CIs and separate seed mean/SD. |
| `evaluation/plots.py` | Error/OOD ROC–PR curves and MSP distributions. |
| `configs/evaluation_v1.yaml` | Frozen Task 3 metric and bootstrap conventions (do **not** overwrite). |
| `tests/fixtures/synthetic_predictions_v1.csv` | Synthetic fixture only; no participant neuroimaging data. |
| `tests/test_*.py` | Metric, leakage, invariance, synthetic and integration tests. |
| `report/metric_spec_v1.md` | Normative mathematical and implementation conventions. |
| `scripts/task3_acceptance.py` | Synthetic acceptance runner; does not train or tune a model. |

The Pair A source-of-truth manifest/data release and Pair C production CNN checkpoint/prediction exports are separate downstream inputs; **not included in this handoff**. Do not upload individual ABIDE participants' data to public repositories.

## 3. The prediction contract (Pair C to Pair B)

CSV header must include, **exactly**:

```csv
subject_id,split,y_true,logit_td,logit_asd,seed,checkpoint_id
```

- One record **per subject per final `(seed, checkpoint_id)` run** for each required split. Each subject belongs to **exactly one** split, across all runs. `subject_id` must match Task 4's frozen manifest, including leading zeros.
- Allowed splits: `train`, `validation`, `calibration`, `id_test`, `shift_test`. Task 6 requires **`calibration`, `id_test` and `shift_test` for every seed/checkpoint**.
- Labels: `y_true=0` means **TD**; `y_true=1` means **ASD**. Logit order `[logit_td, logit_asd]`, finite raw model scores — **not softmax probabilities**.
- For all final analyses, choose **one final checkpoint per independent training seed**; when multiple checkpoints are exported for one seed, select the validation-approved final checkpoint upstream before seed aggregation.
- Optional metadata: `site_id`, `age`, and other manifest fields. The evaluation does not infer/repair their meaning. Do not silently trust precomputed `msp`, `correct` or probability columns; all are recomputed from logits.

**External validation still required:** Align every row and split against Pair A's immutable manifest; require exactly the expected participant set for each seed; verify metadata joins; verify that Pair C's checkpoint truly emits `[TD, ASD]` logits and that checkpoints were selected using validation only. The schema validator cannot replace these cross-artifact checks. Exclude no participant based on confidence, correctness, or final metrics.

## 4. API and command recipes

The fixture can be replaced with the **path to the final real prediction CSV** in the commands below, after passing Section 3 checks. File outputs are examples, not frozen artifacts to overwrite silently.

**A. Validate all rows before evaluation**

```bash
python -m evaluation.schema tests/fixtures/synthetic_predictions_v1.csv
```

Python: `from evaluation.schema import read_and_validate_predictions, validate_predictions`.

**B. Classification (per seed, separately on ID and shifted tests)**

```bash
python -m evaluation.classification tests/fixtures/synthetic_predictions_v1.csv \
  --output results/classification_v1.csv
```

Python: `classification_report(df)` or `metrics_from_logits(y_true, logits)`. Diagnostic positive label **ASD**, score **`p_asd`**; confusion matrix `[[TN,FP],[FN,TP]]`.

**C. Error detection (ID primary; shifted secondary)**

```bash
python -m evaluation.detection tests/fixtures/synthetic_predictions_v1.csv \
  --analysis error --output results/error_detection_v1.csv
```

Python: `error_detection_report(df)`; positive **incorrect**, score **`1-MSP`**. Undefined when all predictions are correct or all wrong.

**D. Shift/OOD detection plus TD and ASD subgroup checks**

```bash
python -m evaluation.detection tests/fixtures/synthetic_predictions_v1.csv \
  --analysis shift --output results/shift_detection_v1.csv
```

Python: `shift_detection_report(df)`; `shift_test=positive`, `id_test=negative`, score `1-MSP`. Keep TD/ASD comparisons; do not replace the shifted population based on observed scores.

**E. Risk–coverage and plot**

```bash
python -m evaluation.selective tests/fixtures/synthetic_predictions_v1.csv \
  --output results/risk_summary_v1.csv \
  --curve-output results/risk_curves_v1.csv \
  --plot-output results/risk_coverage_v1.png
```

Python: `risk_coverage_rows(df)`, `risk_coverage_report(df)`, `plot_risk_coverage(curves, path)`.

**F. Unscaled calibration metrics and reliability diagram**

```bash
python -m evaluation.calibration tests/fixtures/synthetic_predictions_v1.csv \
  --output results/calibration_unscaled_v1.csv
python -m evaluation.calibration tests/fixtures/synthetic_predictions_v1.csv \
  --seed 3 --split id_test \
  --bins-output results/reliability_bins_seed03_v1.csv \
  --plot-output results/reliability_seed03_v1.png
```

Python: `calibration_report(df)`, `reliability_report(df)`, `plot_reliability_diagram(bins,path)`. NLL, **binary** Brier and 5-bin **confidence-quantile** ECE; report actual number of nonempty bins.

**G. Fit `T` on calibration only; evaluate test populations**

```bash
python -m evaluation.temperature tests/fixtures/synthetic_predictions_v1.csv \
  --output results/temperature_calibration_v1.csv \
  --fits-output results/temperature_fits_v1.csv \
  --invariance-output results/temperature_invariance_v1.csv
```

Python: `fit_temperatures(df)`, `temperature_calibration_report(df)`, `temperature_invariance_report(df)`. The invariance report **must** show matching pre/post MSP detection AUROC/AP, barring explained numerical tie effects. Never refit `T` using `id_test`/`shift_test`.

**H. Participant CI and separate seed mean/SD**

```bash
python -m evaluation.bootstrap tests/fixtures/synthetic_predictions_v1.csv \
  --analysis classification --metric balanced_accuracy --split id_test \
  --resamples 2000 \
  --output results/participant_bootstrap_v1.csv \
  --summary-output results/seed_summary_v1.csv
```

Python: `bootstrap_report(df, ...)` then `seed_summary(per_seed_df)`. For OOD AUROC use `--analysis shift --metric shift_auroc` (do not supply `--split`), optionally `--group ASD` or `--group TD`. For test NLL after T scaling: `--analysis calibration --metric calibrated_nll --split shift_test`. CIs are within **one fixed seed** and resample **participants**, not predictions pooled over seeds.

**I. Detection ROC/PR and confidence distributions**

```bash
python -m evaluation.plots tests/fixtures/synthetic_predictions_v1.csv \
  --seed 3 --analysis both --out-dir results/figures_seed03
python -m evaluation.plots tests/fixtures/synthetic_predictions_v1.csv \
  --seed 3 --analysis shift --group TD --out-dir results/figures_seed03
python -m evaluation.plots tests/fixtures/synthetic_predictions_v1.csv \
  --seed 3 --analysis shift --group ASD --out-dir results/figures_seed03
```

Python: `detection_curve_data(df, ...)`, `confidence_distribution_data(df, ...)`, `plot_detection_curve(curves,summary,path,kind="roc"|"pr")`, `plot_confidence_distribution(rows,path)`.

## 5. What to expect, and what not to assume

Verified **synthetic** checkpoint results (not real ABIDE classification):

| Metric | Seed 3 | Seed 17 |
|---|---:|---:|
| ID diagnostic balanced accuracy | 0.833333 | 0.833333 |
| ID error-detection AUROC | 0.550000 | 0.550000 |
| Overall ID-vs-shift OOD AUROC | 0.930556 | 0.930556 |
| Calibration-fitted T | approx. 5.246614 | approx. 5.199819 |

A full fixture acceptance pass also checks **10** defined before/after temperature invariances. These values are expectations **only** for the provided synthetic fixture. Do not use them as targets for real training or model selection.

Valid metric `NaN`s must be accompanied by the module's `undefined_reason`; see `metric_spec_v1.md` for precise cases. Test performance may deteriorate after calibration on ID or shifted data. Do not optimize or suppress unfavorable results.

## 6. Checkpoint 1 receiving-pair acceptance

Pair B should independently:

1. Unpack the repository and install dependencies in a clean environment.
2. Run `python -m pytest -q`; **zero failures** are required.
3. Run `python -m scripts.task3_acceptance` and inspect JSON/CSVs/PNGs for pass status and correct signs.
4. Verify `configs/evaluation_v1.yaml` and `report/metric_spec_v1.md` are frozen and agree with the shared specification.
5. Confirm the package runs **without** ABIDE matrices or a trained CNN, and requires no undocumented notebook variables.
6. Document the receiving pair's name, run date, Python/dependency versions, git commit, and observed status in the team's versioned integration record.

The Task 3 deliverable is **handoff-ready after this clean-process check**, but only the whole team can accept Checkpoint 1. Do not present synthetic acceptance as real scientific results.

## 7. Block 2 transition and safeguards

At Checkpoint 2, Pair A publishes a real-data pilot and Pair C demonstrates CNN inference. Pair B joins the frozen manifest to exported prediction rows and runs this pipeline on pilot predictions. At Checkpoint 3, freeze data release, model configuration, seeds and checkpoint IDs **before** inspecting final test scores. At Checkpoint 4, audit sample counts, figures, limitations, repeatability, and interpretation. Store aggregate figures and reports under `results/`; keep restricted participant-level ABIDE data out of public version control.

**Required Task 6 inputs not yet supplied:** Pair A's accepted `shift_design`, frozen manifest/data-release IDs and checksums; Pair C's per-seed final prediction files, checkpoint mapping, model-config IDs and training logs. These are dependencies, not gaps to fill with invented participants. The model is not a medical diagnostic system; uncertainty is not a neurological biomarker.
