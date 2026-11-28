# Task 4 - Connectivity release, QC and handover (Pair A)

Builds the frozen data release for Pairs B and C, checks it, and documents it.
The builder (`src/preprocessing.py`) already exists; Task 4 adds the checks, the QC report and the manifest.

## Run it (Colab, from the repo root)

```bash
# 0. the Task 1 audit table must already be at data/processed/audit_table_v1.csv (copy it, do not re-run the audit)
export ABIDE_DATA_DIR=/content/drive/MyDrive/abide_data
python -m src.preprocessing --exclude-scope all          # 1. build keep/ and exclude/ (scope = group decision)
python -m src.release_qc report                          # 2. 40 checks; candidate in results/qc_candidates/<release>_<time>/,
                                                         #    published as reference only if all pass and none exists yet
python -m pytest tests/test_data_release.py -v           # 3. tests on the real release
python -m src.release_qc verify                          # 4. anyone, any time: are the files unchanged?
```

`report` never overwrites an existing reference (`results/release_manifest_v1.json`, `report/data_qc_report_v1.md`) and never
publishes after a failed check. To replace a reference on purpose: `--replace-reference` (keeps sections 10-11, empties the sign-off,
archives the old files in the candidate folder). `verify` fails unless the manifest lists exactly the 10 release files, records all
checks as passed, the folder holds exactly those files and every hash matches.

Scratch runs that never touch the repo (new local temp folder, release not copied, first error stops):
`python -m scripts.task4_scratch practice --repo "$PWD"` and `python -m scripts.task4_scratch rerun --repo "$PWD"`.

Slow reproducibility check (rebuilds everything in a temporary folder): `RUN_REBUILD_CHECK=1 python -m pytest tests/test_data_release.py -v`.

## Files added in Task 4

| File | What it is |
| --- | --- |
| `src/release_qc.py` | Reads the release (never changes it): checks, QC report, manifest, `verify` |
| `tests/test_data_release.py` | Tests on the real release; skipped until it exists |
| `tests/test_release_qc_safety.py` | Synthetic tests: reference protection, strict `verify`, safe scratch runs |
| `scripts/task4_scratch.py` | Practice and independent rerun in a fresh local temp folder (used by the notebook) |
| `configs/preprocess_config_v1.yaml` | All preprocessing choices in one place; a test checks it matches the code and the release |
| `report/data_qc_report_v1.md` | **Generated**; sections 10-12 are written by hand |
| `results/release_manifest_v1.json` | **Generated**; SHA-256 of every release file, software versions, git commit |

`data/processed/connectivity_release_v1/` holds participant-level data: git-ignored, shared only via the team Google Drive.
