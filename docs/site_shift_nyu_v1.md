# NYU held-out-site extension

This is a separate exploratory Task 4/5/6 run. It does not replace the accepted A1 age-shift release or its Task 6 results. The new split holds out every eligible NYU participant as `shift_test`; all eligible participants from other sites form the ID pool, which is then split by diagnosis into train, validation, calibration, and `id_test` using the frozen seed and fractions.

The current age-split BrainNetCNN run has already been inspected. Its keep release placed 54 NYU participants (21 ASD, 33 TD) in training, and another 36 NYU participants in validation, calibration, and ID test. Retraining with NYU excluded prevents direct overlap in the new run, but this design is post-hoc and exploratory; it is not an untouched confirmatory external-site test.

The configuration is [shift_rules_site_nyu_v1.yaml](../configs/shift_rules_site_nyu_v1.yaml). The accepted [shift_rules_v1.yaml](../configs/shift_rules_v1.yaml) and [split_spec_v1.yaml](../configs/split_spec_v1.yaml) remain unchanged.

## Source release and cohort limits

Use the existing `connectivity_release_v1` folder containing `keep/`, `exclude/`, and `release_info_v1.json`. The Colab workflow verifies all 40 files against the reviewed Pair A PR #1 inventory, then reassigns the already computed matrices to the NYU site split. It does not need the original AAL time series or rerun preprocessing.

This verified release is the A1 cohort: it contains participants below 12 and ages 12 through 25, and excludes the 119 eligible participants older than 25. The derived site run therefore describes an NYU holdout within this restricted source cohort, not all-age ABIDE-I. NYU's age composition may also differ from the ID pool and should be reported as a confound. The test set is one held-out site, so results describe NYU-site generalization rather than generalization to every new site.

The current local derivation contains 752 keep participants: train 358, validation 90, calibration 60, ID test 89, and NYU shift test 155. It passes the configured post-QC gates for both keep and exclude variants. It remains NONFINAL: checksum verification and gate passage do not create team acceptance, and the site choice is post-hoc because NYU was present in the prior age-split experiment.

## Derive the site split

Run from the repository root, setting the source and output paths to private storage:

```powershell
python -m src.site_release `
  --source-release "<path-to-connectivity_release_v1>" `
  --split-spec configs/split_spec_site_nyu_v1.yaml `
  --shift-rules configs/shift_rules_site_nyu_v1.yaml `
  --output-dir data/processed/connectivity_release_site_nyu_v1
```

The command writes paired `keep/` and `exclude/` variants with the same participant split; it carries forward the source connectivity and QC evidence. Outputs contain participant-level data and must remain in private storage. Use a fresh output directory for each derivation.

## Task 5 and Task 6

Train and export a new BrainNetCNN production run against the `keep/` NPZ and site-shift split manifest. The existing Task 5 prediction CSVs were generated from the age-shift release and must not be reused; their split and release hashes will not match.

The end-to-end [Colab notebook](../notebooks/run_task5_task6_colab.ipynb) mounts Drive, verifies the existing connectivity release, derives the NYU split, trains Task 5 on a GPU, and runs Task 6 from the generated CSVs and manifests. Its default is a short NONFINAL pilot. Production requires an external acceptance JSON with separate keep/exclude Pair A/B/C sign-offs; the notebook verifies that record and does not synthesize approval. Outputs stay under the private Drive run folder. Use a fresh `RUN_TAG` for each new release/run because outputs are immutable.

Task 6 can run in that same Colab session, but it does not use the GPU and only reads the compact release manifest, split manifest, and Task 5 prediction CSVs. Colab keeps the handoff together; it may not be faster than local CPU analysis.

After site-split Task 4 sign-off and Task 5 production export, run Task 6 with the new split manifest, its accepted Task 4 `release_manifest_v1.json`, and the new Task 5 `run_manifest_v1.csv`:

```powershell
python -m scripts.run_final_analysis `
  --manifest <site-shift-split_manifest_v1.csv> `
  --release-manifest <site-shift-release_manifest_v1.json> `
  --run-manifest <site-shift-run_manifest_v1.csv> `
  --config configs/evaluation_v1.yaml `
  --out-dir results/task6_brainnetcnn_site_nyu_v1 `
  --report-dir report/task6_brainnetcnn_site_nyu_v1 `
  --run-manifest-out experiments/task6_brainnetcnn_site_nyu_v1_run_manifest.json
```

The existing Task 6 evaluator consumes the frozen split manifest, so no metric changes are needed for this design.
