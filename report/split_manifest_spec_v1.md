# Split manifest specification v1

The working A1 design assigns eligible participants younger than 12 to `shift_test`. Ages 12 through 25, inclusive, form the in-distribution pool. The Task 1 audit defines eligibility and records exclusions. The feasibility memo explains the design and its site confounding. [Split rules](../configs/split_spec_v1.yaml) · [Shift feasibility memo](shift_feasibility_v1.md)

## File format

`split_manifest_v1.csv` contains one row per included participant.

| Column | Format |
| --- | --- |
| `subject_id` | Unique, nonempty string matching the NPZ ID. Preserve leading zeros. |
| `site_id` | Site identifier from the audit |
| `age` | Age at scan in years as finite, nonnegative numeric text |
| `diagnosis` | `TD` or `ASD`, corresponding to `y=0` or `y=1` |
| `split` | `train`, `validation`, `calibration`, `id_test`, or `shift_test` |

The age and site values come from the audit. See the [mock metadata fixture](../tests/fixtures/synthetic_split_manifest_v1.csv) for an example spanning all five splits.

## Assignment

1. Validate Task 1 eligibility, age groups, and unique participant IDs.
2. Sort eligible in-distribution participants by ID. Permute IDs within each diagnosis with the declared seed `20261031`, processing TD then ASD.
3. Allocate each class in the order train, validation, calibration, ID test at 60%, 15%, 10%, and 15%. Start with the floor of each target count. Give remaining participants to splits with the largest fractional remainders and use the same split order to break ties.
4. Reuse this assignment for both releases. The exclude variant removes qualifying IDs after assignment. It can apply across the full dataset or to training only. All retained participants keep their original split.
5. Write an exclusions CSV and the release metadata alongside the versioned manifest and arrays. Use a new release ID to publish a revised dataset.

Training uses `train`, model selection uses `validation`, and temperature fitting uses `calibration`. The ID and shifted test sets are reserved for evaluation. [Dataset contract](dataset_contract_v1.md) · [Evaluation handoff](evaluation_handoff_v1.md)
