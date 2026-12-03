# Task 6 run record — exclude release

**Status:** PASS. Task 6 completed on the signed exclude release on 30 November 2026.

## Sign-off correction

The supplied acceptance had a typo in both its `variant` and record text. At the user's instruction, it was renamed from `configs/Block2_keep_acceptance.json` to `configs/Block2_exclude_acceptance.json` and those two values were corrected to `exclude`. The Pair A manifest hash, date, and three pair names were preserved. The referenced source Task 4 manifest hash is `2525c8818e55ad7a3ea74d23e8633be04e15d14ec4a9e1ea4167f3c41e899594`.

## Input reconciliation

- The five CNN prediction exports (seeds 23, 37, 41, 42, 53) each contain 725 participants and match the exclude cohort's IDs and labels.
- Reconstructing the age-split manifest from the checked source metadata and Task 5 split values produces SHA-256 `056c17b37b2eba2134e0b95bd0e3b5e52f9e28da2f14c6f2a8a9784b31ee9f40`, exactly the source Task 4 exclude manifest hash.
- The fetched prediction exports used generic checkpoint aliases. The Task 6 package copies map them to each seed's recorded best checkpoint ID; source exports and checkpoints remain unchanged.
- Evaluation covered 347 participants per run: 51 calibration, 77 ID test, and 219 shift test. All five seeds have complete coverage.

## Verification and run

- Evaluation tests: **270 passed**.
- Task 3 synthetic acceptance preflight: **PASS**, 72 synthetic prediction rows, two seeds, 10 temperature-invariance checks, and 2,000 bootstrap resamples.
- Task 6: **PASS**, five runs, 347 evaluation participants per run, 2,000 participant-bootstrap resamples, 87 figures, no skipped figures, and no protocol flags.
- Temperature rank invariance passed all 25 recorded checks.

The shift evaluated here is the frozen A1 age split from the source release. It is not the separate NYU held-out-site experiment.

## Main results

Mean ± sample SD across five seeds:

| Measure | ID test | Shift test |
|---|---:|---:|
| Balanced accuracy | 0.500 ± 0.001 | 0.490 ± 0.023 |
| Diagnostic ROC-AUC | 0.528 ± 0.012 | 0.488 ± 0.008 |
| Error-detection AUROC | 0.531 ± 0.007 | 0.505 ± 0.045 |
| Error-detection average precision | 0.465 ± 0.006 | 0.485 ± 0.076 |

Overall shift-detection ROC-AUC was 0.578 ± 0.009 and average precision was 0.791 ± 0.013; shift prevalence in the ID/shift comparison was 0.740. Temperature scaling improved calibration-set fit but worsened mean test NLL, Brier score, and ECE on both ID and shift tests. See the generated tables for full values and participant bootstrap intervals.

## Outputs

- Aggregate interpretation: `report/task6_cnn_v1_exclude_20261130/final_results_interpretation_v1.md`
- Aggregate Task 6 tables and figures: `results/task6_cnn_v1_exclude_20261130/`
- Participant-level predictions, checkpoints, and manifests remain in the local Task 6 input bundle; they are not included in this repository.
- Task 3 synthetic preflight outputs remain in the local results directory.
