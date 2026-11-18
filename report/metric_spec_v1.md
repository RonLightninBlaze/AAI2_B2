# AAI B2 — Task 3 frozen metric specification (v1)

**Owner:** Pair C, Block 1. **Receiving team:** Pair B, Task 6.  
**Authority:** `AAI_B2_Project_Handoff_Specification` v1.0 (28 October 2026) and `Task_3_Detailed_Execution_Guide` v1.0 (31 October 2026). This document records their conventions and the implemented edge-case policies. If a discrepancy is discovered, escalate it and version a change; do not silently reinterpret final results.

## 1. Inputs, units, and allowed uses

The evaluation input is **one row per participant per final model run**, with a run identified by `(seed, checkpoint_id)`. Required CSV columns (spelling is normative):

| Column | Representation | Meaning |
|---|---|---|
| `subject_id` | Nonempty string | Stable participant identifier. Do not discard leading zeros. |
| `split` | One of `train`, `validation`, `calibration`, `id_test`, `shift_test` | Participant's immutable assignment. |
| `y_true` | Integer `0` or `1` | `0=TD`; `1=ASD`. |
| `logit_td` | Finite numeric | Raw TD logit. |
| `logit_asd` | Finite numeric | Raw ASD logit. |
| `seed` | Integer | Training random seed. |
| `checkpoint_id` | Nonempty string | Exact inference checkpoint. |

`site_id` and `age` may be joined from the **frozen manifest** by `subject_id`. Never silently impute missing metadata. Optional precomputed probability, MSP, or correctness columns are **not authoritative**. `evaluation/schema.py` validates all rows before filtering and prohibits duplicate participants **within one run**, cross-split participant overlap, and inconsistent diagnosis labels across seeds. A subject appearing once per *different* model seed is expected.

**Critical external prerequisite:** schema validation cannot prove that the producing CNN truly wrote logits in `[TD, ASD]` order, that its checkpoints were trained independently, that the manifest is complete, or that the shift population was chosen before seeing model performance. Pair B must verify these upstream conditions using Task 2/4/5 artifacts.

| Split | Permitted role |
|---|---|
| `train` | Fit model weights and learned preprocessing only. |
| `validation` | Early stopping and approved model/hyperparameter selection. |
| `calibration` | Fit the scalar temperature after the classifier is fixed; **never evaluate it as a held-out test**. |
| `id_test` | Held-out ID evaluation; no tuning or fitting. |
| `shift_test` | Held-out shifted-population evaluation; no tuning or fitting. |

The real-data shift is either metadata-approved age shift or fallback held-out-site shift (Pair A decides). Both populations retain TD and ASD as the same known diagnostic classes; OOD status is **not** a third diagnosis.

## 2. Core probability and score definitions

For logits `z = [z_TD, z_ASD]`, reconstruct probabilities with stable subtract-max softmax (or equivalent):

`p_TD, p_ASD = softmax(z)`; `y_pred = argmax(z)`; `MSP = max(p_TD, p_ASD)`; `correct = (y_pred == y_true)`; `error_label = 1 - correct`; `error_score = shift_score = 1 - MSP`.

For exact logit ties, `argmax` selects TD (`0`). For two finite logits, `0.5 <= MSP <= 1`. MSP is model confidence, **not a calibrated probability of correctness**; `1-MSP` is a ranking score, **not** directly an error probability.

## 3. Diagnostic classification — `evaluation/classification.py`

**Cohorts:** `id_test` and `shift_test` evaluated **separately** for each `(seed, checkpoint_id)`. ASD is the diagnostic positive class (`y_true=1`). Decision rule is raw-logit argmax; no tuned ASD threshold.

Confusion matrix rows = actual `[TD, ASD]`, columns = predicted `[TD, ASD]`: `[[TN, FP], [FN, TP]]`.

| Metric | Frozen formula / score | Undefined conditions |
|---|---|---|
| Sensitivity | `TP/(TP+FN)` | No ASD reference participants. |
| Specificity | `TN/(TN+FP)` | No TD reference participants. |
| Balanced accuracy | `(sensitivity+specificity)/2` | Either true class absent (conservative code policy). |
| Macro F1 | Unweighted mean of TD-class F1 and ASD-class F1; per-class zero-division scored zero when both classes exist | Either true class absent (conservative code policy). |
| Diagnostic ROC-AUC | `roc_auc_score(y_true, p_ASD)`, positive **ASD** | Either true class absent. |
| Confusion matrix | Counts, fixed class order | Valid for any nonempty group. |

ROC-AUC describes class **ranking**; it may equal 1 even with an argmax misclassification. `undefined_reason` records missing classes rather than silently emitting 0.5.

## 4. Prediction-error detection — `evaluation/detection.py`

**Primary population:** within `id_test`. **Secondary:** within `shift_test` **separately**. Label `1 = incorrect prediction`, `0 = correct prediction`. **Positive score:** `1-MSP` (larger means more error-like). Report `error_auroc = roc_auc_score(error_label, 1-MSP)`, `error_aupr = average_precision_score(error_label, 1-MSP)`, total/error counts, error rate, and correct/incorrect MSP summaries.

AUPR is **scikit-learn average precision (AP)**, which is not generally identical to trapezoidal PR area. If **no predictions are wrong** or **all are wrong**, AUROC/AP are `NaN`, with an explicit reason; error rate remains defined. Error-detection AUROC=0.5 describes non-discriminative ranking, not calibrated confidence.

## 5. Shift/OOD detection — `evaluation/detection.py`

Combine **only `id_test` and `shift_test`** within one run. OOD positive label `1 = shift_test`, negative `0 = id_test`; score **`1-MSP`**. Report `shift_auroc`, `shift_aupr` (AP), counts and ID/shift MSP summaries. Recompute three comparisons per run: `overall`, `TD` (`y_true=0` in both populations), `ASD` (`y_true=1` in both).

If one side is absent for a given subgroup, report `NaN` and reason, not a fabricated AUROC. A high overall value does not prove detection of a biological shift; differences in diagnosis composition, site, age, motion, sampling, and calibration can confound interpretation.

## 6. Selective classification — `evaluation/selective.py`

Within one run and one test split, sort participants by **descending raw MSP**. Equal-MSP ties are resolved deterministically by `subject_id` in the report path. At every `k=1,...,N`:

`coverage(k)=k/N`; `risk(k)=(# misclassifications among top k)/k`.

The curve **starts at `1/N`**, because risk at `k=0` is undefined. At full coverage, risk equals ordinary classification error rate. `aurc_discrete = (1/N) * sum_{k=1..N} risk(k)`; this **right-endpoint discrete** AURC is secondary, not interchangeable with unspecified trapezoidal AURC implementations. Lower risk/AURC is preferable. The curve need not be monotone.

## 7. Probability calibration — `evaluation/calibration.py`

Evaluate `id_test` and `shift_test` separately, before and after temperature scaling. The implementation supports evaluating the calibration split for development diagnostics, but it must not be reported as a held-out test.

| Metric | Frozen definition | Interpretation |
|---|---|---|
| NLL | `mean[-log p(y_true | x)]`, evaluated with stable log-sum-exp | Lower is better; strongly penalizes confident errors. |
| Binary Brier | `mean[(p_ASD - y_true)^2]` | Lower is better. **Do not use summed two-class multiclass Brier** (factor of 2). |
| Confidence ECE | `sum_b (n_b/N) * abs(accuracy_b - mean_MSP_b)` | Lower confidence/accuracy mismatch is better; bin-sensitive. |
| Reliability data | Per-bin mean **MSP**, empirical correctness, count and fraction | Plot `x=mean MSP`, `y=empirical accuracy` and identity line. |

**ECE bin policy:** request five equal-frequency confidence bins, using participant-count quantile boundaries. Identical confidence values are **never split between bins**; quantile cut locations move to the closest boundary between distinct confidence values. This can collapse bins; report `ece_bins_actual` alongside the requested 5. The implementation reports `ece_strategy="quantile_confidence"`. Never change binning after looking at final results.

ECE and reliability curves are descriptive, potentially unstable on small datasets. NLL and binary Brier must remain prominent.

## 8. Temperature scaling — `evaluation/temperature.py`

For each fixed `(seed, checkpoint_id)`, fit **one `T>0`**, using the **calibration split only**, to minimize mean NLL of `softmax(z/T)`. CNN weights remain unchanged. Production uses `scipy.optimize.minimize_scalar(method="bounded")` in `log(T)`, with implemented bounds `-6 <= log(T) <= 6`. Save the optimizer status, fitted T, calibration sample count, pre/post calibration NLL, and fit warnings. Boundary-limited or unidentifiable fits require an explicit warning, not an unsupported claim of optimal calibration.

Apply that model's **same fitted T** unchanged to both test populations. Report unscaled/scaled NLL, Brier, ECE, and reliability data **separately on each test split**, without tuning on these sets. Do not claim calibration must improve on test sets; it only optimizes the calibration objective.

**Binary invariant:** For finite logits and any fixed `T>0`, `MSP_T = sigmoid(abs(z_TD-z_ASD)/T)` and predicted class do not change their rankings. Therefore error/OOD MSP AUROC and AP must remain unchanged **within the same run and cohort**, except artificial numerical ties/saturation. The implementation checks AUROC/AP within tolerance `1e-12` and raises on discrepancies. Temperature scaling should not be presented as improving MSP rank-based OOD AUROC.

## 9. Cross-participant uncertainty and multi-seed summary — `evaluation/bootstrap.py`

Compute each primary metric **per seed/checkpoint first**. For 95% participant-bootstrap percentile confidence intervals, resample participant records with replacement **within one run**. Default `2,000` iterations, fixed bootstrap RNG seed `3102026`; `1,000` is the documented minimum if computation is limited. Recompute the statistic from resampled raw logits. No ROI/time-window/matrix-cell bootstrap, and never treat repeated participant predictions across seeds as additional independent participants.

Default strata: diagnostic class for classification/calibration; correct/error label for error-detection AUROC/AP; `(split, y_true)` for shift detection; unstratified for selective classification. These intervals condition on the observed stratum composition and the **fixed fitted model**. The implementation omits the interval if the original metric is undefined or if fewer than 95% of resamples have a defined metric; it records a reason.

For *calibrated* calibration metrics, fit temperature **once** on original calibration predictions, then **hold T fixed** during test-subject resampling. Bootstrap intervals do **not** include temperature-estimation uncertainty, training-seed variability, or site/age selection uncertainty.

Summarize point estimates across independently trained seeds as `mean` and **sample SD (`ddof=1`)**, never as a CI created by pooling participant rows. Require the same evaluated participant cohort for comparisons across seeds. For a single seed, sample SD is `NaN`. Production targets five independent seeds, with three as the minimum unless constrained and documented.

## 10. Figure conventions — `evaluation/plots.py` and other modules

- Error ROC/PR: positive = **incorrect**; score = **`1-MSP`**; ID primary, shifted secondary.
- OOD ROC/PR: positive = **`shift_test`**; score = **`1-MSP`**; overall plus TD/ASD subgroup analyses.
- Confidence histograms: depict **raw MSP (T=1)**, labeled by correct/incorrect or ID/shift. Never label `1-MSP` as raw confidence.
- Risk–coverage: `x=coverage`, `y=retained error rate`.
- Reliability: `x=mean MSP`, `y=empirical accuracy`, identity line and per-bin sample counts.
- Every final plot must state split/group, seed aggregation or model run, positive label when applicable, and score convention. The prototype plots one run at a time, not pooled seeds.

## 11. Failure/NA conventions and scientific limitations

A missing required column, invalid split/diagnosis, non-finite logit, duplicate participant within one run, or cross-split leakage causes a **hard error** at the schema boundary. Missing required evaluation splits are errors. Metrics that are mathematically undefined on an **otherwise valid** subset yield `NaN` with `undefined_reason` (where supported), never a fabricated zero or chance score. Undefined ROC/PR plots are skipped rather than drawn using arbitrary points. Temperature optimizer failures raise or are explicitly flagged.

These statistics quantify **classifier behavior**, not an ASD diagnostic device, clinical certainty, pathology, or a causal neural mechanism. The final report must document cohort size, diagnosis imbalance, imaging-site differences, age, preprocessing, motion and domain confounds, and model uncertainty limitations.

## 12. Version/change control

The immutable reference is `configs/evaluation_v1.yaml` plus this file. Changes to split definitions, score signs, model output class order, ECE binning, Brier convention, AURC convention, calibration fitting, schema, or resampling policy require a new version and explicit acceptance by all pairs. **Do not quietly update the frozen v1 files** after Task 6 starts.
