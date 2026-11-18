# Task 1 - Dataset audit and split design (Pair A)

Metadata-only audit of ABIDE I (PCP, C-PAC, filt_noglobal, AAL) and the predeclared shift decision.
No connectivity matrices and no model training happen here (those are Task 4 and Task 5).

## Run on a laptop (team uv environment)

```bash
uv sync
uv run python -m src.audit_abide      # downloads ~1,000 small files into data/raw/ the first time
uv run pytest tests/ -v               # contract tests
```

## Run in Colab

Open `notebooks/run_task1_colab.ipynb` and run the cells top to bottom (data goes to Google Drive).

## Practice offline (fake data, invented numbers)

```bash
uv run python -m tests.make_synthetic_abide --out synthetic_abide
ABIDE_DATA_DIR=synthetic_abide uv run python -m src.audit_abide
uv run pytest tests/ -v
```

Afterwards delete `results/*` (keep `.gitkeep`), `report/shift_feasibility_v1.md`, `configs/split_spec_v1.yaml`,
`data/processed/audit_table_v1.csv` and `synthetic_abide/` - never report fake numbers.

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
| `tests/test_audit_contract.py` | Unit tests + checks on the real output (Task 1 guide, section 6) |
| `tests/make_synthetic_abide.py` | Fake ABIDE folder for offline practice |
| `data/processed/audit_table_v1.csv` | One row per participant - **git-ignored, never commit or share publicly** |
