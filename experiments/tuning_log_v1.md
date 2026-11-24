# Task 5 validation-only tuning declaration

Declared 24 November 2026, before the new Task 5 pilot or tuning runs. The user's request authorizes the previously specified `BrainNetCNN_small_v1` as an optional experiment on `experiment/brainnetcnn-task5`; it does not select the architecture from synthetic or test scores. The main project setup remains `ConnectivityCNN_v1`.

The architecture has 24,202 parameters: 1→8 row/column E2E branches, 8→8 E2N, 8→16 N2G, and a 16→2 classifier. Kernels span the 116 ROIs, with stride one, no padding, biases enabled, LeakyReLU(0.1), and classifier dropout. Keep signed inputs and the frozen AAL ordering.

| Candidate | AdamW learning rate | Weight decay | Dropout |
| --- | ---: | ---: | ---: |
| baseline | 0.001 | 0.0001 | 0.30 |
| regularized | 0.0003 | 0.001 | 0.40 |

Both candidates use tuning seed 42, batch size 32, unweighted cross-entropy, at most 100 epochs, and validation-loss early stopping with patience 10 and min_delta 0.0001. Checkpoint improvement means loss strictly below the previous accepted best minus min_delta. Select the candidate with minimum reproduced best-checkpoint validation loss; exact candidate ties choose declaration order. No automatic third candidate or architecture search is allowed by this plan.

After selection, train fresh independent seeds **42, 43, 44, 45, 46** with identical participant assignments and the selected configuration. Deliver every seed; never select a favorable seed. An earlier one- or two-epoch pilot is NONFINAL and exports validation rows only. Model optimization reads train; selection reads validation; final inference reads validation, calibration, id_test and shift_test only after the selection and seed list are frozen. No temperature fitting or final-test metrics run in Task 5.

The production template is [configs/brainnetcnn_production_v1.yaml](../configs/brainnetcnn_production_v1.yaml). It deliberately has no release hashes until the accepted Task 4 release exists. The fixture command writes a separate NONFINAL plan with the same search and training policy. A fixture's winner is a systems check and must not be carried over as the empirically selected real-data configuration.

Each execution writes `predeclared_plan.json` before optimization, `tuning_results.csv` containing validation results, and `frozen_selection.json` before final-seed exports. These include declaration/code/release hashes and timestamps. Completed outputs and per-seed checksums are immutable; changed data, settings, or implementation require a new package directory. Retries under the unchanged plan recover interrupted epoch-boundary runs.
