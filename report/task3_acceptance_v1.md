# Task 3 — Checkpoint 1 synthetic acceptance record (v1)

**Scope:** Pair C's evaluation implementation against `tests/fixtures/synthetic_predictions_v1.csv`, **not** against ABIDE I.  
**Specification:** Shared v1.0; Task 3 guide v1.0; `configs/evaluation_v1.yaml`.  
**Current status:** Local prototype acceptance tested. On 18 November 2026 the team confirmed Pair B's receiving check and Checkpoint 1 approval. [Block 1 checkpoint](block1_checkpoint_v1.md)

## Evidence produced by `python -m scripts.task3_acceptance`

- Frozen config agrees with `class_order=[TD, ASD]`; diagnostic positive ASD; error positive incorrect; shifted positive `shift_test`; score `1-MSP`; `calibration`-only fitting; five-bin confidence-quantile ECE; 2,000 participant resamples with seed `3102026`.
- Synthetic fixture validates as 72 prediction rows, 36 unique synthetic participants and two model seeds; per seed: 12 calibration, 12 ID test and 12 shifted test participants.
- Required metric reports have correct run/group counts: four each for classification, error detection, risk–coverage, uncalibrated calibration and calibrated comparison; six shift-detection subgroup results; two fitted temperatures; ten defined MSP ranking-invariance comparisons.
- Synthetic ID balanced accuracy = 5/6 for both seeds; ID error AUROC = 0.55; overall shift AUROC = 67/72. All are **sanity-check targets only**, not empirical neuroimaging results.
- Full-coverage risk equals the ordinary error rate. Calibration NLL is non-increasing under fitted temperature on the calibration split. Binary MSP AUROC/AP is invariant before/after positive T scaling within numerical tolerance.
- Participant-bootstrap percentile intervals and an independent per-seed mean/sample-SD summary are emitted without pseudo-replication.
- Four figure examples are emitted from one synthetic seed: OOD ROC, raw-MSP confidence distribution, ID risk–coverage, and reliability diagram.

## Reproducibility procedure

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.task3_acceptance --out-dir results/task3_acceptance_v1
```

The runner writes `acceptance_summary.json` containing SHA-256 fingerprints for the **fixture** and **frozen YAML config**, Python/dependency versions, git commit if the repository is under Git, recorded sample counts, checks, and names of generated figures. It also writes per-run summary CSVs and bootstrap outputs. Use these fingerprints to verify that the receiver tested the same inputs; Pair B should additionally record its signoff and the group’s versioned integration decision.

## Acceptance boundaries

This test does **not** establish:

- Whether the final ABIDE cohort and split design are scientifically defensible, leakage-free, or adequately powered. Pair A owns these facts.
- Whether CNN logits are semantically ordered `[TD, ASD]` at the producing model boundary; this must be checked against Task 2/5 model code.
- Whether one and only one final validation-selected checkpoint per training seed was used, or whether the seeds represent truly independent training runs.
- Whether final test scores improve on chance, whether T improves held-out NLL, or whether MSP meaningfully detects real population shift.
- Whether an ASD/TD model is appropriate for diagnosis, or whether uncertainty quantifies a clinical biomarker. Such claims are explicitly out of scope.

## Completion and handoff criteria

- [x] All required modules and tests are implemented against a synthetic prediction contract.
- [x] Required primary metric definitions, score directions, ECE/Brier conventions and bootstrap rules are documented.
- [x] Clean-process acceptance runner is supplied and produces reproducible synthetic outputs.
- [x] Synthetic temperature-scaling ranking invariance has an explicit automated check.
- [x] **Pair B** verifies that it can evaluate the fixture, as confirmed at Checkpoint 1.
- [x] **Whole team** approves the Block 1 handoffs at Checkpoint 1.
- [ ] For Task 6, reconcile final predictions and all metadata to Pair A's **frozen** participant manifest.

No real participant observations are included in the distributed Task 3 fixture. Preserve upstream ownership of data, model, and shift decisions. Any post-freeze change requires a new versioned interface decision and approval from the group.
