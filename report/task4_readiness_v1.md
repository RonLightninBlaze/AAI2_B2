# Task 4 readiness for Task 5

Checked 24 November 2026 against the Task 4 detailed execution guide and accepted Block 1 contracts.

The repository already implements the A1 age split, participant-wise Pearson/Fisher-z connectivity, deterministic diagnosis-stratified split assignment, and paired silent-ROI keep/exclude releases. Existing approved choices remain: keep undefined incident correlations as zero in the keep variant, exclude affected participants in the declared exclusion scope for the exclude variant, preserve signed matrices and AAL order, and use clipping epsilon `1e-7` from the existing implementation. The guide's `1e-6` is an example, not permission to silently replace that choice.

The added [preprocessing config](../configs/preprocess_config_v1.yaml), [release intake](../src/release_validation.py), and producer provenance make the Task 5 dependency explicit. Release validation checks file SHA-256 values, NPZ/manifest identity joins, label alignment, five-way exclusivity, finite symmetric float32 matrices with zero diagonal, required metadata, split class counts, and frozen age/site/sample-count gates. It records participant IDs by split for private intake evidence. Accepted releases require a genuine dated decision record identifying Pair A/B/C sign-off; file hashing itself does not establish scientific acceptance.

The producer writes per-variant integrity manifests and QC/provenance evidence. Existing releases are not retroactively modified. Use new release directories for rebuilds and after any post-freeze QC change, and retrain every downstream seed on a changed release. The shared assignment across keep/exclude variants follows the earlier approved decision; it is not regenerated per model seed.

No real Task 4 processing was possible in this checkout: `data/processed/audit_table_v1.csv`, the real ROI cache, and the accepted connectivity release are absent, and `ABIDE_DATA_DIR` is unset. Historical aggregate audit tables and report counts cannot replace participant-level inputs. Therefore there is no newly measured real-cohort QC, genuine real-data pilot, final release hash, or new team acceptance in this work. Synthetic tests are explicitly separate from these production obligations.

## Where Task 1 stored the data

The [Task 1 Colab notebook](../notebooks/run_task1_colab.ipynb) mounts Drive at `/content/drive`, sets `REPO='/content/drive/MyDrive/AAI2_B2'`, and sets `ABIDE_DATA_DIR='/content/drive/MyDrive/abide_data'`. [README_task1.md](../README_task1.md) explicitly says the Colab data go to Google Drive. The saved [audit run metadata](../results/audit_run_info_v1.json) records `data_dir_source: ABIDE_DATA_DIR` for the 8 November 2026 audit (871 returned/eligible), but does not record the resolved directory. These are configuration and historical-run evidence, not proof the files remain at those paths today.

| Item | Documented Colab/Drive location |
| --- | --- |
| Cached ROI root | `/content/drive/MyDrive/abide_data` |
| ROI files | `abide_data/ABIDE_pcp/cpac/filt_noglobal/<FILE_ID>_rois_aal.1D`, relative paths recorded in the audit |
| Participant audit | `/content/drive/MyDrive/AAI2_B2/data/processed/audit_table_v1.csv` |
| Accepted source/split/shift configs | `/content/drive/MyDrive/AAI2_B2/configs/` |
| Possible future Task 4 release | `AAI2_B2/data/processed/connectivity_release_v1/{keep,exclude}`; existence unverified |

Google Drive searches for `abide_data`, `AAI2_B2`, `ABIDE`, and `audit_table_v1` did not locate the data folders or audit in the currently connected account. No folder ID/link was invented. The user confirmed access is currently unavailable and requested leaving the location for later substitution.

When access returns, open [export_task1_drive_to_kaggle.ipynb](../notebooks/export_task1_drive_to_kaggle.ipynb) in Colab and set the actual paths. It writes a private `task1_inputs_v1.zip` with the original audit, eligible participants' ROI files in their original relative paths, frozen configs, and a checksum manifest. It neither reruns the audit nor changes Drive sharing. Attach that archive privately in Kaggle, then set `TASK1_ARCHIVE` and its SHA-256 in [run_task5_kaggle.ipynb](../notebooks/run_task5_kaggle.ipynb). Kaggle does not use Colab's `drive.mount` path directly. An already accepted release can instead be attached through `RELEASE_INPUT`.

To finish Task 4, restore the accepted audit and approved ROI cache, build and independently validate the release, reconcile included/excluded counts and post-QC gates against Task 1, and attach actual team acceptance. The [Task 5 handoff](task5_handoff_v1.md) explains how to consume its hashes without resplitting or changing preprocessing.
