# Task 1 - Dataset audit and split design (Pair A)

Metadata-only audit of ABIDE I (PCP, C-PAC, filt_noglobal, AAL) and the predeclared shift decision.
No connectivity matrices and no model training happen here (those are Task 4 and Task 5).

## Run on a laptop

Activate the shared Python environment before running the audit. The first run downloads the selected ROI time series into `data/raw/`. Running the audit at the project root writes the aggregate results, split specification, and draft feasibility memo there. [Project setup](README.md#environment-setup)

```bash
python -m src.audit_abide
python -m pytest tests/test_audit_contract.py -v
```

## Run in Colab

Open `notebooks/run_task1_colab.ipynb` and run the cells top to bottom (data goes to Google Drive).

## Practice offline

Run the synthetic audit in a temporary output directory to keep the invented results separate from the ABIDE I audit. [ABIDE I audit and preparation commands](README.md#rebuild-the-abide-i-release)

## Files

| File | What it is |
| --- | --- |
| `configs/data_source_v1.yaml` | Frozen data source, fetch arguments, label mapping |
| `configs/shift_rules_v1.yaml` | Predeclared age-shift candidates, gate, site-fallback rule, split fractions |
| `configs/split_spec_v1.yaml` | **Generated** by the audit: the chosen shift and split rules |
| `src/audit_abide.py` | The audit (fetch -> audit table -> tables -> shift decision -> outputs) |
| `results/*.csv`, `results/*.png` | Aggregate counts only (safe to commit) |
| `results/audit_run_info_v1.json` | Package versions, fetch arguments, counts |
| `report/shift_feasibility_v1.md` | **Generated** decision memo; the last two sections are written by hand |
| `report/decision_log_v1.md` | Every protocol choice and its approval |
| [Dataset contract](report/dataset_contract_v1.md) | Matrix format, class order, preprocessing, and risk register |
| [Split manifest specification](report/split_manifest_spec_v1.md) | Manifest schema and split allocation rules |
| [Mock metadata](tests/fixtures/synthetic_split_manifest_v1.csv) | Invented participant records covering all five splits |
| `tests/test_audit_contract.py` | Unit tests + checks on the real output (Task 1 guide, section 6) |
| `tests/make_synthetic_abide.py` | Fake ABIDE folder for offline practice |
| `data/processed/audit_table_v1.csv` | One row per participant - **git-ignored, never commit or share publicly** |
