# Dataset contract v1

This contract describes the current producer and its interface with training and evaluation. It is ready for review at Checkpoint 1. The production release will have its own identifier and frozen manifest.

| Field | Format |
| --- | --- |
| Input | ABIDE I PCP C-PAC AAL ROI time series, band-pass filtered without global signal regression |
| `connectivity.npz` | Arrays `X`, `y`, and `subject_id` |
| `X` | Finite `float32 [N, 1, 116, 116]`. Each matrix is symmetric with a zero diagonal. |
| `y` | Integer vector of length `N`, with `0` for TD and `1` for ASD |
| `subject_id` | String vector of length `N` in array order. IDs are unique and match the CSV manifest exactly. |
| `split_manifest_v1.csv` | One row per included participant with `subject_id`, `site_id`, `age`, `diagnosis`, and `split` |
| Model logits | Two raw scores per participant in TD, ASD order |

The writer computes Pearson correlation within each participant and clips it to `[-1 + 1e-7, 1 - 1e-7]` before Fisher's z-transform. It fills undefined entries involving constant ROIs with zero in the keep dataset and records the affected one-based ROI indices. The exclude dataset applies the same transform to the retained participants. The current pipeline applies these transforms per participant. [Data source](../configs/data_source_v1.yaml) · [Release builder](../src/preprocessing.py)

Each variant stores its matrices, manifest, exclusions, and `train.yaml` under its own release directory. The model joins rows by participant ID and uses the manifest's order. Use the saved release for training, resume, and export so the checkpoint fingerprint can verify the data. [Model data adapter](model_handoff_v1.md#data-adapter-v1) · [Split specification](split_manifest_spec_v1.md)

## Risk register

| Risk | How to track it |
| --- | --- |
| Small calibration and test groups | Report participant counts by split and diagnosis with uncertainty intervals. |
| Class imbalance | Check class counts after QC and use balanced accuracy and per-class results. |
| Missing data or constant ROI time series | Record explicit exclusion reasons and affected ROIs. Review counts for both QC variants. |
| Age and site confounding | Report site composition and interpret age-shift results in light of the documented overlap. |
| Data access or download problems | Keep the source and fetch arguments versioned and retain the local ROI cache for reruns. |

See the audit's counts, rationale, and limitations in the [shift feasibility memo](shift_feasibility_v1.md).
