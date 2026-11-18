# Block 1 checkpoint

The project team confirmed completion of Checkpoint 1 on 18 November 2026. Pair A's A1 age-shift design was accepted. Pair C verified that it could train Pair B's synthetic CNN example. Pair B verified that it could evaluate Pair C's synthetic prediction fixture.

| Handoff | Artifacts |
| --- | --- |
| Pair A cohort and split design | [Shift feasibility memo](shift_feasibility_v1.md) · [Dataset contract](dataset_contract_v1.md) · [Split manifest specification](split_manifest_spec_v1.md) · [Mock metadata](../tests/fixtures/synthetic_split_manifest_v1.csv) |
| Pair B model prototype | [CNN and training handoff](model_handoff_v1.md) · [Synthetic training configuration](../experiments/synthetic_smoke_v1.yaml) |
| Pair C evaluation prototype | [Evaluation handoff](evaluation_handoff_v1.md) · [Synthetic prediction fixture](../tests/fixtures/synthetic_predictions_v1.csv) |

The local integration check also built both silent-ROI variants using synthetic ROI time series. Each variant trained, resumed, and exported with matching dataset fingerprints. The evaluation accepted the exported participant IDs, splits, and labels in both runs.
