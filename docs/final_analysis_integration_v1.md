# Final analysis integration (v1)

This note wraps the development of the final uncertainty, OOD, and calibration analysis runner. It records the current implementation, what is still missing from upstream tasks, and the exact steps to run when the real artifacts arrive.

The implementation is code-only and reproducibility-focused. It does not contain real ABIDE results, and synthetic outputs are never scientific findings.

## What was built

The earlier task-numbered runner was replaced by a role-based `analysis/` layer. The frozen Task 3 package in `evaluation/` was not changed; `analysis/` consumes it through its documented API.

| File | Responsibility |
| --- | --- |
| `analysis/contracts.py` | Frozen protocol checks and shared constants. |
| `analysis/common.py` | Path, hash, run-ID, and frame-writing helpers. |
| `analysis/provenance.py` | Loads configs/manifests/predictions and reconciles provenance. |
| `analysis/summaries.py` | Per-seed metrics, seed summaries, calibration summary, bootstrap tables. |
| `analysis/figures.py` | Figure data tables and reliability/risk/curve/confidence figures. |
| `analysis/reporting.py` | Markdown notes, interpretation report, and evaluation run manifest. |
| `analysis/final_results.py` | End-to-end orchestration. |
| `scripts/run_final_analysis.py` | Command-line entry point. |

The CLI is:

```bash
python -m scripts.run_final_analysis
```

Inputs are explicit: `--manifest` is the frozen split manifest, `--release-manifest` is the accepted Task 4 per-release `release_manifest_v1.json`, `--run-manifest` accepts either the normalized JSON contract or Task 5's `run_manifest_v1.csv`, and `--config` defaults to `configs/evaluation_v1.yaml`. For Task 5 CSV manifests, the adapter maps each completed row to a seed/checkpoint and verifies the recorded release, split, checkpoint, and prediction hashes. It resolves prediction paths from a `prediction_file` column when present, otherwise from `predictions/predictions_seed{seed}.csv` beside the manifest. If the Task 5 frozen-selection sidecars accompany the CSV, their hashes and seed summaries are checked and their selection rule is recorded. The Task 5 release hash must match the supplied Task 4 release manifest, and both manifests must record the same split-manifest hash. When using `--predictions`, supply one hashed file per seed in run-manifest order. Outputs default to `results/`, `report/`, and `experiments/evaluation_run_manifest_v1.json`.

## Integrity rules

The runner rejects unusable inputs instead of silently repairing them:

- duplicate seeds or checkpoint IDs in the prediction manifest;
- prediction runs that do not match the manifest;
- split or label disagreement after joining on `subject_id`;
- prediction participants missing from the manifest;
- incomplete participant coverage for any seed/checkpoint;
- missing/mismatched Task 4 release-manifest, split-manifest, or prediction-file hashes;
- a production run without explicit `production` scope and an accepted ABIDE release with Pair A/B/C sign-off;
- fewer independent seeds than `--min-seeds` (default 3).

Missing metadata that cannot disprove the protocol is retained as a protocol flag rather than hidden:

- missing Task 5 checkpoint-selection splits;
- selection on calibration, `id_test`, or `shift_test`;
- missing Task 5 model-config identifier;
- missing Task 5 checkpoint hashes.

The evaluation manifest status is `PASS` or `PASS_WITH_PROTOCOL_FLAGS`, and the report includes a scope warning when the prediction manifest is labelled synthetic.

## Outputs

The runner writes tables under `results/` including `metrics_per_seed_v1.csv`, `metrics_summary.csv`, `calibration_summary.csv`, `ood_subgroup_v1.csv`, `participant_bootstrap_v1.csv`, `bootstrap_summary_v1.csv`, `temperature_fits_v1.csv`, and `temperature_invariance_v1.csv`. It also writes per-analysis per-seed tables, risk-coverage curves, `figure_data_v1/`, and `figures/`.

Reports are written to `report/analysis_notes_v1.md` and `report/final_results_interpretation_v1.md`. The provenance fingerprint is written to `experiments/evaluation_run_manifest_v1.json`.

Existing expected outputs are not overwritten unless `--overwrite` is supplied. For a real production run, leave `--resamples` and `--allow-reduced-resamples` alone; the frozen config value (2000) and seed (3102026) are used.

## Missing upstream inputs

The Task 5 BrainNetCNN package is available in the supplied `AAI2_BrainNetCNN/keep/production/run/` folder. It contains the five production-seed prediction CSVs, `run_manifest_v1.csv`, checkpoints, logs, and frozen-selection records; Task 6 now adapts that CSV manifest directly. The Task 4 split and release manifests can remain on private Google Drive and be passed by mounted path. Task 6 consumes those small manifests and the prediction CSVs; it does not load the full connectivity dataset.

| Source | Input needed at run time | Why it is needed |
| --- | --- | --- |
| Pair A / Task 4 | Accepted per-release `release_manifest_v1.json` and the exact frozen split-manifest CSV, accessible from Drive. | Provenance join, accepted-release and hash verification, and confirmation that the shifted population was fixed before model performance was inspected. |
| Pair C / Task 5 | The supplied production prediction CSVs and `run_manifest_v1.csv`. | Metric computation one seed/checkpoint at a time; the adapter verifies per-file hashes and run mapping. |
| Pair C / Task 5 | Frozen-selection records and training logs from the supplied package. | Confirm that validation, rather than calibration or test metrics, selected checkpoints and hyperparameters. |

Task 3 is already available: `evaluation/`, `configs/evaluation_v1.yaml`, `report/metric_spec_v1.md`, `report/evaluation_handoff_v1.md`, and the synthetic test suite are integrated and passing. Task 1 and Task 2 feed the above indirectly through the accepted shift definition and the `[TD, ASD]` logit interface.

## Integration procedure when ready

1. Mount or otherwise make the private Task 4 split and release manifests available. Keep participant-level data and manifests outside public version control.
2. Confirm that the Task 4 manifest matches the accepted design and that the supplied Task 5 CSV manifest points to the final checkpoint for each independent seed.
3. Run the full test suite from the project environment:

   ```bash
   python -m pytest -q
   ```

4. Run the final analysis with the real paths:

   ```bash
   python -m scripts.run_final_analysis \
     --manifest <task4_frozen_split_manifest.csv> \
     --release-manifest <task4_release_manifest_v1.json> \
     --run-manifest <AAI2_BrainNetCNN/keep/production/run/run_manifest_v1.csv> \
     --config configs/evaluation_v1.yaml \
     --out-dir results \
     --report-dir report \
     --run-manifest-out experiments/evaluation_run_manifest_v1.json
   ```

5. Inspect `experiments/evaluation_run_manifest_v1.json` before accepting results:
   - scope must not be synthetic;
   - input and output hashes must match the intended release;
   - participant counts and run counts must match the handoff;
   - every protocol flag must be reviewed by the team;
   - undefined metrics must remain `NA` with reasons, not be replaced by chance-level values.

6. Review `report/analysis_notes_v1.md`, `report/final_results_interpretation_v1.md`, the per-seed tables, and all figures. Have all pairs audit sample counts, metric definitions, limitations, and reproducibility at the final checkpoint.

If validation fails, correct the upstream artifacts or fix the implementation with a regression test and changelog. Do not change the frozen config, metric definitions, shift definition, class order, seed set, or participant rows to improve the numbers.

## Development verification already completed

- Full suite: `281 passed, 11 skipped`.
- Synthetic CLI smoke: `PASS_WITH_PROTOCOL_FLAGS`, 2 runs, 36 evaluation participants/run, 36 figures, 0 skipped figures.
- All 20 generated CSVs matched the pre-migration baseline byte-for-byte.
- `compileall`, `git diff --check`, and stale task-numbered reference checks passed.
- The existing Task 1 mock fixture in `tests/fixtures/synthetic_split_manifest_v1.csv` was preserved; final-analysis synthetic fixtures use distinct names.
