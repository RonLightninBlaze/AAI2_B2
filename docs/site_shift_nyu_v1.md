# NYU held-out-site extension

This is a separate exploratory Task 4/5/6 run. It does not replace the accepted A1 age-shift release or its Task 6 results. The new split holds out every eligible NYU participant as `shift_test`; all eligible participants from other sites form the ID pool, which is then split by diagnosis into train, validation, calibration, and `id_test` using the frozen seed and fractions.

The current age-split BrainNetCNN run has already been inspected. Its keep release placed 54 NYU participants (21 ASD, 33 TD) in training, and another 36 NYU participants in validation, calibration, and ID test. Retraining with NYU excluded prevents direct overlap in the new run, but this design is post-hoc and exploratory; it is not an untouched confirmatory external-site test.

The configuration is [shift_rules_site_nyu_v1.yaml](../configs/shift_rules_site_nyu_v1.yaml). The accepted [shift_rules_v1.yaml](../configs/shift_rules_v1.yaml) and [split_spec_v1.yaml](../configs/split_spec_v1.yaml) remain unchanged.

## Required source data

The current age-based Task 4 release contains only participants younger than 12 or ages 12 through 25. It excludes 119 eligible participants older than 25, so its connectivity NPZ cannot be relabeled into the all-age site split. Re-run the audit and preprocessing from the original AAL ROI time series, including those older participants. Keep the data on private storage; participant-level files are not committed.

The current metadata summary lists NYU as 172 participants (98 TD, 74 ASD) before the silent-ROI exclusion. The fresh audit must confirm the selected site and counts. The test set is one held-out site, so its result should be described as NYU-site generalization, not generalization to every new site. Age composition also differs by site and should be reported as a confound.

## Build the audit and Task 4 release

Set `ABIDE_DATA_DIR` to the local or mounted Drive directory containing the fetched/preprocessed ABIDE-I PCP ROI data. Then run from the repository root:

```powershell
$env:ABIDE_DATA_DIR = "<path-to-ABIDE-I-PCP-data>"
$siteRoot = "data/task4_site_nyu_v1"

python -m src.audit_abide `
  --root . `
  --shift-rules configs/shift_rules_site_nyu_v1.yaml `
  --output-root $siteRoot

python -m src.preprocessing `
  --audit "$siteRoot/data/processed/audit_table_v1.csv" `
  --raw-dir $env:ABIDE_DATA_DIR `
  --split-spec "$siteRoot/configs/split_spec_v1.yaml" `
  --shift-rules configs/shift_rules_site_nyu_v1.yaml `
  --output-dir data/processed/connectivity_release_site_nyu_v1 `
  --exclude-scope all
```

Review the generated audit memo and site ranking before sealing the new Task 4 release. The release contains paired `keep/` and `exclude/` variants. Use `keep/` for the same BrainNetCNN silent-ROI policy as the existing production experiment.

## Task 5 and Task 6

Train and export a new BrainNetCNN production run against the `keep/` NPZ and site-shift split manifest. The existing Task 5 prediction CSVs were generated from the age-shift release and must not be reused; their split and release hashes will not match.

The end-to-end [Colab notebook](../notebooks/run_task5_task6_colab.ipynb) mounts the Drive folder containing `ABIDE_pcp/`, rebuilds the NYU audit and candidate release, trains Task 5 on a GPU, and runs Task 6 from the generated CSVs and manifests. Its default is a short NONFINAL pilot. For production, first run through the audit cell and review the cohort report; then provide the external acceptance JSON with separate keep/exclude Pair A/B/C sign-offs, change the stage to production, and continue from Task 4 release creation. The notebook verifies that accepted release and does not synthesize the sign-off. Outputs stay under the private Drive run folder. Use a fresh `RUN_TAG` for each new release/run because outputs are immutable.

Task 6 can run in that same Colab session, but it does not use the GPU and only reads the compact release manifest, split manifest, and Task 5 prediction CSVs. Colab keeps the handoff together; it may not be faster than local CPU analysis.

After Task 4 sign-off and Task 5 export, run Task 6 with the new split manifest, its accepted Task 4 `release_manifest_v1.json`, and the new Task 5 `run_manifest_v1.csv`:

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
