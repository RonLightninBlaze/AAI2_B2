# Task 3 — Step 3: classification metrics, definitions and invariants

This is a teaching note, not production data. Shared specification v1.0 and Task 3 guide v1.0 are authoritative.

## Fixed conventions

- Ground-truth classes: TD=0, ASD=1; model logits: `[logit_td, logit_asd]`.
- Hard prediction: `argmax(logits)`; tied logits select TD.
- Confusion matrix rows = true [TD, ASD], columns = predicted [TD, ASD]: `[[TN, FP], [FN, TP]]`.
- Diagnostic ROC-AUC: positive label ASD=1, **score p_asd**. It is not measured from MSP or 1−MSP.
- Report each metric on `id_test` and `shift_test` **separately**, for each `(seed, checkpoint_id)`.

## Classification formulas

- ASD sensitivity / true-positive rate: `TP/(TP+FN)`.
- TD specificity / true-negative rate: `TN/(TN+FP)`.
- Balanced accuracy: `(sensitivity + specificity)/2`.
- Per-class F1: `2TP/(2TP+FP+FN)` with the selected class treated as positive.
- Macro F1: average of F1(TD) and F1(ASD) without class-frequency weighting.
- ROC-AUC: discrimination between ASD-labeled versus TD-labeled individuals using their predicted ASD probabilities, independent of a fixed decision threshold.

## Hand-check example

True labels: `[0,0,0,1,1,1]`, ASD probabilities: `[.1,.2,.3,.9,.8,.4]`.
Class predictions at argmax: `[0,0,0,1,1,0]`.
Therefore: TN=3, FP=0, FN=1, TP=2; sensitivity=2/3, specificity=1, balanced accuracy=5/6, macro F1=(6/7+4/5)/2≈0.82857. Despite the one false negative, ROC-AUC=1 because **every** ASD probability is above **every** TD probability. This is valid and demonstrates why rank-based and threshold-based metrics differ.

## Edge cases and integrity

- A split with only TD or only ASD has undefined ROC-AUC. Report NA with a reason, **not** 0.5.
- In this implementation, balanced accuracy and two-class macro F1 are also reported as NA on single-reference-class groups to avoid implying a complete two-class evaluation. Sensitivity is NA if no ASD samples exist, specificity is NA if no TD samples exist. Confusion counts remain valid.
- A single set of predictions might accidentally be repeated with different seed IDs. This module cannot prove independent training; Task 5 run manifests must establish that. It can prevent pooling different seed/checkpoint rows.
- Per-class counts support interpreting class imbalance, but none of these outputs is a clinical diagnosis or biomarker.
- Real data and metadata are not needed to run these tests. The fixture is synthetic, and its outputs are not scientific findings.

## Commands

From project root:

```bash
python -m pytest -q
python -m evaluation.classification tests/fixtures/synthetic_predictions_v1.csv
python -m evaluation.classification tests/fixtures/synthetic_predictions_v1.csv --seed 3 --split id_test
python -m evaluation.classification tests/fixtures/synthetic_predictions_v1.csv --output results/classification_synthetic_v1.csv
```
